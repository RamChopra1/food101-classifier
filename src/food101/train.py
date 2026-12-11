"""Train a model and log everything to MLflow.

Usage:
    python -m food101.train --config configs/efficientnetv2b0.yaml
    python -m food101.train --config configs/baseline.yaml --set epochs=2 batch_size=16

Training a transfer model has two phases:
    1. Feature extraction: the pretrained backbone is frozen; only the new head learns.
    2. Fine-tuning: the top of the backbone is unfrozen and trained with a much
       smaller learning rate, so the pretrained features adapt to food without
       being destroyed.

Every run logs to MLflow: the config, per-epoch metrics, training curves,
model size and speed, and the trained model itself. By default MLflow writes
to a local SQLite database (mlflow.db, with files in ./mlruns); set
MLFLOW_TRACKING_URI to log to a server instead.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import keras
import matplotlib
import mlflow
import numpy as np
import tensorflow as tf
import yaml

from food101 import data, models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class TrainConfig:
    run_name: str = "run"
    experiment: str = "food101"
    model: str = "efficientnetv2b0"  # "baseline" or a key of models.BACKBONES
    data_dir: str = "data"
    output_dir: str = "models"
    image_size: int = 224
    batch_size: int = 64
    val_fraction: float = 0.1
    classes: list[str] | None = None  # train on a subset of classes (quick experiments)
    # Phase 1
    epochs: int = 5
    learning_rate: float = 1e-3
    # Phase 2 (ignored for the baseline)
    fine_tune_epochs: int = 5
    fine_tune_learning_rate: float = 1e-4
    fine_tune_fraction: float = 0.3
    # Regularization
    dropout: float = 0.3
    label_smoothing: float = 0.1
    weight_decay: float = 1e-4
    augment: bool = True
    early_stopping_patience: int = 3
    # Speed and reproducibility
    mixed_precision: bool = True  # only used when a GPU is present
    cache: bool = True  # keep decoded images in RAM after epoch 1 (~11 GB for full data)
    steps_per_epoch: int | None = None  # cap batches per epoch (for smoke tests)
    weights: str | None = "imagenet"
    seed: int = 42
    tags: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
        values = yaml.safe_load(Path(path).read_text()) or {}
        for item in overrides or []:
            key, _, raw = item.partition("=")
            values[key] = yaml.safe_load(raw)
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)


class MLflowLogger(keras.callbacks.Callback):
    """Log every metric at the end of each epoch.

    `epoch_offset` continues the step count in phase 2, so both phases form one
    continuous curve in the MLflow UI.
    """

    def __init__(self, epoch_offset: int = 0):
        super().__init__()
        self.epoch_offset = epoch_offset

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        lr = self.model.optimizer.learning_rate
        logs["learning_rate"] = float(lr.numpy() if hasattr(lr, "numpy") else lr)
        mlflow.log_metrics({k: float(v) for k, v in logs.items()}, step=self.epoch_offset + epoch)


def make_optimizer(lr: float, steps: int, weight_decay: float) -> keras.optimizers.Optimizer:
    """AdamW with a short linear warmup, then cosine decay to zero.

    Warmup avoids big, destabilizing updates at the start. Cosine decay takes
    smaller steps as the model gets close to a good solution.
    """
    warmup = max(1, steps // 10)
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr / 10,
        decay_steps=max(1, steps - warmup),
        warmup_target=lr,
        warmup_steps=warmup,
    )
    return keras.optimizers.AdamW(learning_rate=schedule, weight_decay=weight_decay)


def one_hot(ds, num_classes: int):
    """Turn integer labels (e.g. 7) into one-hot vectors ([0, ..., 1, ..., 0]).

    Label smoothing then softens these targets slightly (e.g. 0.9 for the true
    class, the rest spread over the others), which stops the model from becoming
    over-confident on noisy training labels.
    """
    return ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), num_parallel_calls=tf.data.AUTOTUNE)


def compile_model(model, cfg: TrainConfig, lr: float, steps: int) -> None:
    model.compile(
        optimizer=make_optimizer(lr, steps, cfg.weight_decay),
        # Labels are one-hot (see `one_hot`), because label smoothing on integer
        # labels is missing from older Keras releases such as Kaggle's.
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_accuracy"),
        ],
    )


def plot_history(history: dict[str, list[float]], phase2_start: int | None, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"], strict=True):
        ax.plot(history[metric], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        if phase2_start is not None:
            ax.axvline(phase2_start - 0.5, color="gray", ls="--", label="fine-tuning starts")
        ax.set(xlabel="Epoch", title=metric.capitalize())
        ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def measure_latency(model: keras.Model, image_size: int, runs: int = 20) -> float:
    """Median milliseconds to classify one image, the number that matters for the app."""
    x = np.random.default_rng(0).uniform(0, 255, (1, image_size, image_size, 3)).astype("float32")
    # tf.function compiles the forward pass into a graph, like a serving system would.
    forward = tf.function(lambda batch: model(batch, training=False))
    forward(x)  # warm-up (traces the graph once)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        forward(x).numpy()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def train(cfg: TrainConfig) -> dict:
    """Train one model end to end. Returns the final validation metrics."""
    keras.utils.set_random_seed(cfg.seed)
    gpu = bool(tf.config.list_physical_devices("GPU"))
    if cfg.mixed_precision and gpu:
        # float16 math is about 2x faster on modern GPUs; weights stay float32.
        keras.mixed_precision.set_global_policy("mixed_float16")

    ds = data.load_food101(
        cfg.data_dir,
        cfg.image_size,
        cfg.batch_size,
        cfg.val_fraction,
        cfg.classes,
        cfg.seed,
        cfg.cache,
    )
    train_ds, val_ds = ds["train"], ds["val"]
    if cfg.steps_per_epoch:
        train_ds = train_ds.take(cfg.steps_per_epoch)
        val_ds = val_ds.take(cfg.steps_per_epoch)
    class_names = ds["class_names"]
    train_ds = one_hot(train_ds, len(class_names))
    val_ds = one_hot(val_ds, len(class_names))
    steps = cfg.steps_per_epoch or len(ds["splits"]["train"]) // cfg.batch_size

    augmentation = data.build_augmentation(cfg.seed) if cfg.augment else None
    model, base = models.build_model(
        cfg.model, len(class_names), cfg.image_size, augmentation, cfg.dropout, cfg.weights
    )

    out_dir = Path(cfg.output_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.keras"

    def callbacks(offset: int):
        return [
            MLflowLogger(offset),
            keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
            ),
        ]

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=cfg.run_name) as run:
        mlflow.set_tags({"model_family": cfg.model, "gpu": gpu, **cfg.tags})
        params = {k: v for k, v in asdict(cfg).items() if k not in ("tags", "classes")}
        params["num_classes"] = len(class_names)
        params["train_images"] = len(ds["splits"]["train"])
        mlflow.log_params(params)

        # Phase 1: train the head (or the whole baseline CNN).
        compile_model(model, cfg, cfg.learning_rate, steps * cfg.epochs)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks(0))
        history = {k: list(v) for k, v in h1.history.items()}
        phase2_start = None

        # Phase 2: fine-tune the top of the pretrained backbone.
        if base is not None and cfg.fine_tune_epochs > 0:
            phase2_start = len(history["loss"])
            n = models.unfreeze_top(base, cfg.fine_tune_fraction)
            mlflow.log_param("fine_tune_trainable_layers", n)
            compile_model(model, cfg, cfg.fine_tune_learning_rate, steps * cfg.fine_tune_epochs)
            h2 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=cfg.fine_tune_epochs,
                callbacks=callbacks(phase2_start),
            )
            for k, v in h2.history.items():
                history[k].extend(v)

        # Re-save the best checkpoint without optimizer state. The optimizer's
        # moment estimates are only needed to resume training, and they make the
        # file about 3x larger than the weights alone.
        model = keras.models.load_model(best_path, compile=False)
        model.save(best_path)
        compile_model(model, cfg, cfg.learning_rate, steps=1)

        # Final numbers on the validation set (the test set is saved for evaluate.py).
        val_loss, val_acc, val_top5 = model.evaluate(val_ds, verbose=0)
        results = {
            "best_val_loss": float(val_loss),
            "best_val_accuracy": float(val_acc),
            "best_val_top5_accuracy": float(val_top5),
            "params_millions": model.count_params() / 1e6,
            "model_size_mb": best_path.stat().st_size / 1e6,
            "latency_ms": measure_latency(model, cfg.image_size),
        }
        mlflow.log_metrics(results)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            plot_history(history, phase2_start, tmp / "training_curves.png")
            (tmp / "class_names.json").write_text(json.dumps(class_names, indent=2))
            (tmp / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
            for name in ("training_curves.png", "class_names.json", "config.yaml"):
                mlflow.log_artifact(str(tmp / name))
            (out_dir / "class_names.json").write_text(json.dumps(class_names, indent=2))
        mlflow.log_artifact(str(best_path), artifact_path="model_file")
        if os.environ.get("FOOD101_LOG_MLFLOW_MODEL", "1") == "1":
            mlflow.keras.log_model(model, name="model")

        results["run_id"] = run.info.run_id
        print(json.dumps(results, indent=2))
        return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--set", nargs="*", default=[], help="Overrides, e.g. epochs=2")
    args = parser.parse_args(argv)
    train(TrainConfig.from_yaml(args.config, args.set))


if __name__ == "__main__":
    main()
