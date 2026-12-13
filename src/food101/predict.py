"""Predict the dish in a photo. Shared by the web app, the API and the command line.

Usage:
    python -m food101.predict --model-dir models/serving photo.jpg
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


@dataclass
class Prediction:
    label: str
    probability: float

    @property
    def display_name(self) -> str:
        return self.label.replace("_", " ").title()


def load_rgb(source) -> np.ndarray:
    """Accept a path, raw bytes, a PIL image or an array, and return an RGB uint8 array.

    `exif_transpose` applies the rotation phones store in photo metadata, so a
    portrait photo isn't fed to the model sideways.
    """
    if isinstance(source, np.ndarray):
        image = Image.fromarray(source.astype("uint8"))
    elif isinstance(source, Image.Image):
        image = source
    elif isinstance(source, bytes | bytearray):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    return np.asarray(image.convert("RGB"))


def trim_black_bars(image: np.ndarray, threshold: int = 16, min_keep: float = 0.2) -> np.ndarray:
    """Cut black bars off the edges, as in phone screenshots of a photo.

    Photos are squeezed into a square for the model, so bars waste most of that
    square and distort the food. If almost nothing would be left (a very dark
    photo), the image is returned unchanged.
    """
    bright = image.max(axis=2) > threshold
    rows = np.flatnonzero(bright.mean(axis=1) > 0.05)
    cols = np.flatnonzero(bright.mean(axis=0) > 0.05)
    if len(rows) < min_keep * image.shape[0] or len(cols) < min_keep * image.shape[1]:
        return image
    return image[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


class Predictor:
    """Loads the exported model once and answers predictions quickly.

    `backend="keras"` uses model.keras (needed for Grad-CAM explanations).
    `backend="tflite"` uses model_<variant>.tflite, which is smaller and often faster.
    """

    def __init__(
        self,
        model_dir: str | Path,
        backend: str = "keras",
        tflite_variant: str = "fp16",
        uncertain_below: float = 0.30,
    ):
        model_dir = Path(model_dir)
        self.class_names: list[str] = json.loads((model_dir / "class_names.json").read_text())
        self.backend = backend
        self.uncertain_below = uncertain_below
        self.keras_model = None
        # One prediction at a time keeps memory use flat when several people use the app.
        self._lock = threading.Lock()
        if backend == "keras":
            import keras

            self.keras_model = keras.models.load_model(model_dir / "model.keras", compile=False)
            self.image_size = int(self.keras_model.input_shape[1])
            # Compiling the forward pass into a graph makes it faster than eager mode.
            shape = (1, self.image_size, self.image_size, 3)
            graph = tf.function(
                lambda x: self.keras_model(x, training=False),
                input_signature=[tf.TensorSpec(shape, tf.float32)],
            )
            self._run = lambda x: graph(x).numpy()
            self._run(np.zeros(shape, dtype="float32"))  # compile now, not on the first request
        elif backend == "tflite":
            from food101.export import TFLiteModel

            tflite = TFLiteModel(model_dir / f"model_{tflite_variant}.tflite")
            self.image_size = tflite.image_size
            self._run = tflite
        else:
            raise ValueError("backend must be 'keras' or 'tflite'")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Trim black bars, then resize exactly like the training pipeline
        (antialiased bilinear, 0-255 floats)."""
        image = trim_black_bars(image)
        resized = tf.image.resize(image, (self.image_size, self.image_size), antialias=True)
        return resized.numpy().astype("float32")

    def predict(self, source, top_k: int = 5) -> dict:
        start = time.perf_counter()
        image = self.preprocess(load_rgb(source))
        with self._lock:
            probs = np.asarray(self._run(image[None]), dtype="float32")[0]
        top = np.argsort(probs)[::-1][:top_k]
        predictions = [Prediction(self.class_names[i], float(probs[i])) for i in top]
        return {
            "predictions": predictions,
            "uncertain": predictions[0].probability < self.uncertain_below,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    def explain(self, source) -> tuple[np.ndarray, Prediction]:
        """Grad-CAM overlay for the top prediction (Keras backend only)."""
        if self.keras_model is None:
            raise RuntimeError("Explanations need the Keras backend")
        from food101.gradcam import gradcam, overlay

        image = self.preprocess(load_rgb(source))
        with self._lock:
            heatmap, index, probs = gradcam(self.keras_model, image)
        return overlay(image, heatmap), Prediction(self.class_names[index], float(probs[index]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict the dish in a photo")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model-dir", default="models/serving")
    parser.add_argument("--backend", default="keras", choices=["keras", "tflite"])
    args = parser.parse_args(argv)
    predictor = Predictor(args.model_dir, args.backend)
    for path in args.images:
        result = predictor.predict(path)
        print(f"\n{path}  ({result['latency_ms']:.0f} ms)")
        for p in result["predictions"]:
            print(f"  {p.probability:6.1%}  {p.display_name}")
        if result["uncertain"]:
            print("  (low confidence: this may not be one of the 101 foods)")


if __name__ == "__main__":
    main()
