"""Evaluate a trained model on the held-out test set.

Usage:
    python -m food101.evaluate --model models/efficientnetv2b0/best.keras \\
        --data-dir data --out results/efficientnetv2b0 [--run-id <mlflow run id>]

Produces (in --out, and in the MLflow run if --run-id is given):
    metrics.json              accuracy, top-5, macro precision/recall/F1, calibration error
    per_class.csv             precision, recall, F1 for every class
    confusion_matrix.png      101 x 101 normalized confusion matrix
    per_class_f1.png          best and worst classes
    confused_pairs.png        the class pairs the model mixes up most
    calibration.png           is the model's confidence trustworthy?
    mistakes.png              the most confident wrong predictions
    gradcam.png               where the model looks, for a sample of test images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from food101 import data
from food101.gradcam import gradcam, overlay

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402


def pretty(name: str) -> str:
    return name.replace("_", " ")


def predict(model: keras.Model, ds) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, true labels) for a whole dataset."""
    probs, labels = [], []
    for x, y in ds:
        probs.append(model(x, training=False).numpy().astype("float32"))
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def expected_calibration_error(probs, labels, bins: int = 15):
    """Average gap between confidence and accuracy, weighted by how many predictions fall in
    each confidence bin. 0 means perfectly calibrated. Returns (ece, per-bin table)."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            acc, avg_conf = correct[mask].mean(), conf[mask].mean()
            ece += mask.mean() * abs(acc - avg_conf)
            rows.append((lo, hi, avg_conf, acc, int(mask.sum())))
    table = pd.DataFrame(rows, columns=["lo", "hi", "confidence", "accuracy", "count"])
    return float(ece), table


def compute_metrics(probs, labels, class_names) -> tuple[dict, pd.DataFrame]:
    preds = probs.argmax(axis=1)
    top5 = np.argsort(probs, axis=1)[:, -5:]
    p, r, f, support = precision_recall_fscore_support(
        labels, preds, labels=range(len(class_names)), average=None, zero_division=0
    )
    per_class = pd.DataFrame(
        {"class": class_names, "precision": p, "recall": r, "f1": f, "support": support}
    )
    ece, _ = expected_calibration_error(probs, labels)
    metrics = {
        "test_accuracy": float((preds == labels).mean()),
        "test_top5_accuracy": float((top5 == labels[:, None]).any(axis=1).mean()),
        "test_macro_precision": float(p.mean()),
        "test_macro_recall": float(r.mean()),
        "test_macro_f1": float(f.mean()),
        "test_ece": ece,
        "test_images": int(len(labels)),
    }
    return metrics, per_class


def plot_confusion_matrix(labels, preds, class_names, path: Path) -> np.ndarray:
    cm = confusion_matrix(labels, preds, labels=range(len(class_names)), normalize="true")
    n = len(class_names)
    size = max(6, n * 0.22)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    sns.heatmap(cm, cmap="Blues", vmin=0, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.6})
    ax.set_xticks(np.arange(n) + 0.5, [pretty(c) for c in class_names], rotation=90, fontsize=6)
    ax.set_yticks(np.arange(n) + 0.5, [pretty(c) for c in class_names], rotation=0, fontsize=6)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (each row sums to 1)")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm


def plot_per_class_f1(per_class: pd.DataFrame, path: Path, k: int = 15) -> None:
    ranked = per_class.sort_values("f1")
    k = min(k, len(ranked) // 2) or 1
    fig, axes = plt.subplots(1, 2, figsize=(13, max(3, k * 0.32)))
    for ax, part, title, color in [
        (axes[0], ranked.head(k), f"Hardest {k} classes", "#d1495b"),
        (axes[1], ranked.tail(k), f"Easiest {k} classes", "#2e86ab"),
    ]:
        ax.barh([pretty(c) for c in part["class"]], part["f1"], color=color)
        ax.set(xlim=(0, 1), xlabel="F1 score", title=title)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def confused_pairs(cm: np.ndarray, class_names, k: int = 15) -> pd.DataFrame:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    rows = [
        (class_names[i], class_names[j], off[i, j])
        for i, j in zip(*np.unravel_index(flat, off.shape), strict=True)
        if off[i, j] > 0
    ]
    return pd.DataFrame(rows, columns=["true", "predicted", "rate"])


def plot_confused_pairs(pairs: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, max(3, len(pairs) * 0.35)))
    pairs_iter = zip(pairs.true, pairs.predicted, strict=True)
    labels = [f"{pretty(t)} → {pretty(p)}" for t, p in pairs_iter]
    ax.barh(labels[::-1], pairs.rate[::-1] * 100, color="#edae49")
    ax.set(xlabel="% of the true class predicted as the other", title="Most confused pairs")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_calibration(probs, labels, path: Path) -> None:
    ece, table = expected_calibration_error(probs, labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
    ax.plot(table.confidence, table.accuracy, "o-", label="model")
    ax.set(
        xlabel="Confidence",
        ylabel="Accuracy",
        title=f"Calibration (ECE = {ece:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _load_display_image(path: str, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size)))


def plot_mistakes(probs, labels, paths, class_names, image_size, path: Path, n: int = 12) -> None:
    preds = probs.argmax(axis=1)
    wrong = np.flatnonzero(preds != labels)
    if len(wrong) == 0:
        return
    worst = wrong[np.argsort(probs[wrong, preds[wrong]])[::-1][:n]]
    cols = 4
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst, strict=False):
        ax.imshow(_load_display_image(paths[i], image_size))
        ax.set_title(
            f"true: {pretty(class_names[labels[i]])}\n"
            f"pred: {pretty(class_names[preds[i]])} ({probs[i, preds[i]]:.0%})",
            fontsize=8,
        )
    fig.suptitle("Most confident mistakes")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_gradcam_grid(model, paths, labels, class_names, image_size, path: Path, n=8, seed=0):
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    fig, axes = plt.subplots(2, len(picks), figsize=(len(picks) * 2.4, 5.8), squeeze=False)
    for col, i in enumerate(picks):
        image = _load_display_image(paths[i], image_size)
        heatmap, pred, probs = gradcam(model, image)
        axes[0, col].imshow(image)
        axes[0, col].set_title(pretty(class_names[labels[i]]), fontsize=8)
        axes[1, col].imshow(overlay(image, heatmap))
        ok = "✓" if pred == labels[i] else "✗"
        axes[1, col].set_title(f"{ok} {pretty(class_names[pred])} ({probs[pred]:.0%})", fontsize=8)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle("Grad-CAM: where the model looks (top: true label, bottom: prediction)")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(
    model_path: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    batch_size: int = 64,
    run_id: str | None = None,
    class_names_path: str | Path | None = None,
) -> dict:
    """Evaluate on the official test set, write charts and tables, optionally log to MLflow."""
    model_path, out = Path(model_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path, compile=False)
    image_size = int(model.input_shape[1])
    class_names = json.loads(
        Path(class_names_path or model_path.with_name("class_names.json")).read_text()
    )

    root = data.find_dataset_root(data_dir)
    test = data.read_split(root, "test", data.read_class_names(root), classes=class_names)
    ds = data.make_dataset(test, image_size, batch_size)
    probs, labels = predict(model, ds)

    metrics, per_class = compute_metrics(probs, labels, class_names)
    preds = probs.argmax(axis=1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    per_class.round(4).to_csv(out / "per_class.csv", index=False)

    cm = plot_confusion_matrix(labels, preds, class_names, out / "confusion_matrix.png")
    plot_per_class_f1(per_class, out / "per_class_f1.png")
    pairs = confused_pairs(cm, class_names)
    pairs.round(4).to_csv(out / "confused_pairs.csv", index=False)
    plot_confused_pairs(pairs, out / "confused_pairs.png")
    plot_calibration(probs, labels, out / "calibration.png")
    plot_mistakes(probs, labels, test.paths, class_names, image_size, out / "mistakes.png")
    plot_gradcam_grid(model, test.paths, labels, class_names, image_size, out / "gradcam.png")

    if run_id:
        import mlflow

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "test_images"})
            mlflow.log_artifacts(str(out), artifact_path="evaluation")

    print(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test set")
    parser.add_argument("--model", required=True, help="Path to a .keras model file")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", required=True, help="Folder for charts and tables")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--run-id", help="MLflow run to attach the results to")
    args = parser.parse_args(argv)
    evaluate(args.model, args.data_dir, args.out, args.batch_size, args.run_id)


if __name__ == "__main__":
    main()
