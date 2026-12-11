import json

import numpy as np
import pytest
from conftest import CLASSES, TEST_PER_CLASS

from food101 import evaluate, models
from food101.gradcam import gradcam, overlay


@pytest.fixture(params=["baseline", "mobilenetv3large"])
def model(request):
    m, _ = models.build_model(request.param, len(CLASSES), image_size=64, weights=None)
    return m


def test_gradcam_heatmap_is_normalized(model):
    image = np.random.default_rng(0).uniform(0, 255, (64, 64, 3)).astype("float32")
    heatmap, cls, probs = gradcam(model, image)
    assert heatmap.ndim == 2
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    assert 0 <= cls < len(CLASSES)
    assert probs.shape == (len(CLASSES),)
    assert overlay(image, heatmap).shape == (64, 64, 3)


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    ece, _ = evaluate.expected_calibration_error(probs, np.array([0, 1]))
    assert ece == pytest.approx(0.0)


def test_metrics_on_perfect_predictions():
    labels = np.array([0, 1, 2, 2])
    probs = np.eye(3)[labels]
    metrics, per_class = evaluate.compute_metrics(probs, labels, CLASSES)
    assert metrics["test_accuracy"] == 1.0
    assert metrics["test_macro_f1"] == 1.0
    assert list(per_class["class"]) == CLASSES


def test_evaluate_writes_all_outputs(fake_food101, tmp_path, model):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model.save(model_dir / "best.keras")
    (model_dir / "class_names.json").write_text(json.dumps(CLASSES))

    out = tmp_path / "eval"
    metrics = evaluate.evaluate(model_dir / "best.keras", fake_food101, out, batch_size=4)

    assert metrics["test_images"] == len(CLASSES) * TEST_PER_CLASS
    assert 0.0 <= metrics["test_accuracy"] <= 1.0
    for name in [
        "metrics.json",
        "per_class.csv",
        "confusion_matrix.png",
        "per_class_f1.png",
        "confused_pairs.png",
        "calibration.png",
        "gradcam.png",
    ]:
        assert (out / name).exists(), name
