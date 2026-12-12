"""Export a trained model for serving, and compare optimized versions.

Usage:
    python -m food101.export --model models/efficientnetv2b0/best.keras --out models/serving \\
        [--data-dir data --eval-images 2000]

Writes to --out:
    model.keras            the Keras model (used by the app, and needed for Grad-CAM)
    class_names.json
    saved_model/           TensorFlow SavedModel, the standard format for TF Serving etc.
    model_fp32.tflite      TensorFlow Lite, full precision
    model_fp16.tflite      weights stored as 16-bit floats (about half the size)
    model_int8.tflite      weights quantized to 8-bit integers (about a quarter of the size)
    export_report.json     size, speed and (with --data-dir) accuracy of each version

Why quantize? Smaller weights mean a smaller download, less memory and often
faster predictions on CPUs, which is what a cheap cloud server has. The cost is
a small loss of precision, which the report measures.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from food101 import data

TFLITE_VARIANTS = ("fp32", "fp16", "int8")


def strip_augmentation(model: keras.Model) -> keras.Model:
    """Return the same network without its data-augmentation layer.

    Augmentation only acts during training (it's a no-op at prediction time), but
    its random ops can't be converted to TensorFlow Lite. Our models are simple
    chains of layers, so we rebuild the chain without it. The weights are shared,
    not copied.
    """
    if "augmentation" not in [layer.name for layer in model.layers]:
        return model
    inputs = keras.Input(model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[1:]:
        if layer.name != "augmentation":
            x = layer(x, training=False)
    return keras.Model(inputs, x, name=model.name)


def to_float32(model: keras.Model) -> keras.Model:
    """Return the same network computing in 32-bit floats everywhere.

    On a GPU we train in mixed precision (16-bit math, 32-bit weights) for speed.
    Keras saves that setting with the model, but CPUs gain nothing from it and
    TensorFlow Lite can't convert 16-bit ops. The weights were 32-bit all along,
    so only the calculation type changes.
    """

    def fix(value):
        if isinstance(value, dict):
            return {k: fix(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(fix(v) for v in value)
        return "float32" if value == "mixed_float16" else value

    config = model.get_config()
    fixed = fix(config)
    if fixed == config:
        return model
    converted = model.__class__.from_config(fixed)
    converted.set_weights(model.get_weights())
    return converted


def convert_tflite(saved_model_dir: Path, variant: str) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    if variant == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif variant == "int8":
        # Dynamic-range quantization: weights become int8; activations stay float.
        # No calibration data needed.
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif variant != "fp32":
        raise ValueError(f"Unknown TFLite variant {variant!r}")
    return converter.convert()


class TFLiteModel:
    """Minimal wrapper so a .tflite file can be called like a Keras model."""

    def __init__(self, path: str | Path, num_threads: int | None = None):
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.image_size = int(self.input["shape"][1])

    def __call__(self, images: np.ndarray) -> np.ndarray:
        images = np.asarray(images, dtype=np.float32)
        outputs = []
        for image in images:  # the converted model has a fixed batch size of 1
            self.interpreter.set_tensor(self.input["index"], image[None])
            self.interpreter.invoke()
            outputs.append(self.interpreter.get_tensor(self.output["index"])[0])
        return np.stack(outputs)


def _latency_ms(fn, image: np.ndarray, runs: int = 20) -> float:
    fn(image[None])  # warm-up
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(image[None])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def export(
    model_path: str | Path,
    out_dir: str | Path,
    data_dir: str | Path | None = None,
    eval_images: int = 1000,
    variants: tuple[str, ...] = TFLITE_VARIANTS,
) -> dict:
    model_path, out = Path(model_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = to_float32(strip_augmentation(keras.models.load_model(model_path, compile=False)))
    image_size = int(model.input_shape[1])
    class_names = json.loads(model_path.with_name("class_names.json").read_text())

    model.save(out / "model.keras")
    (out / "class_names.json").write_text(json.dumps(class_names, indent=2))
    saved_model = out / "saved_model"
    if saved_model.exists():
        shutil.rmtree(saved_model)
    model.export(str(saved_model), verbose=False)

    candidates = {"keras": lambda x: model(x, training=False).numpy()}
    sizes = {"keras": (out / "model.keras").stat().st_size / 1e6}
    for variant in variants:
        path = out / f"model_{variant}.tflite"
        path.write_bytes(convert_tflite(saved_model, variant))
        sizes[variant] = path.stat().st_size / 1e6
        candidates[variant] = TFLiteModel(path)

    # Evaluation images: real test images if available, else random pixels (speed only).
    if data_dir:
        root = data.find_dataset_root(data_dir)
        split = data.read_split(root, "test", data.read_class_names(root), classes=class_names)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(split), size=min(eval_images, len(split)), replace=False)
        subset = data.Split([split.paths[i] for i in idx], [split.labels[i] for i in idx])
        batches = list(data.make_dataset(subset, image_size, batch_size=32))
        images = np.concatenate([x.numpy() for x, _ in batches])
        labels = np.concatenate([y.numpy() for _, y in batches])
    else:
        images = np.random.default_rng(0).uniform(0, 255, (8, image_size, image_size, 3))
        images, labels = images.astype("float32"), None

    reference = candidates["keras"](images).argmax(axis=1)
    report = {}
    for name, fn in candidates.items():
        preds = fn(images).argmax(axis=1)
        entry = {
            "size_mb": round(sizes[name], 2),
            "latency_ms": round(_latency_ms(fn, images[0]), 2),
            "agreement_with_keras": float((preds == reference).mean()),
        }
        if labels is not None:
            entry["accuracy"] = float((preds == labels).mean())
        report[name] = entry
    report["_meta"] = {"images": int(len(images)), "image_size": image_size}
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export a model for serving")
    parser.add_argument("--model", required=True, help="Path to best.keras")
    parser.add_argument("--out", default="models/serving")
    parser.add_argument("--data-dir", help="Dataset folder, to measure accuracy of each version")
    parser.add_argument("--eval-images", type=int, default=1000)
    args = parser.parse_args(argv)
    export(args.model, args.out, args.data_dir, args.eval_images)


if __name__ == "__main__":
    main()
