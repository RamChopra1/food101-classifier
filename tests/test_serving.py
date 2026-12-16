"""Export, prediction and the web API, using a tiny untrained model."""

import io
import json

import numpy as np
import pytest
from conftest import CLASSES
from fastapi.testclient import TestClient
from PIL import Image

from food101 import data, export, models
from food101.predict import Predictor, load_rgb


@pytest.fixture(scope="module")
def serving_dir(tmp_path_factory, request):
    # Build the fake dataset once for this module.
    fake = request.getfixturevalue("fake_food101_module")
    base = tmp_path_factory.mktemp("serving")
    # Trained models include the augmentation layer, which TFLite can't convert,
    # so the test model has it too.
    model, _ = models.build_model(
        "mobilenetv3large",
        len(CLASSES),
        image_size=64,
        augmentation=data.build_augmentation(),
        weights=None,
    )
    model.save(base / "best.keras")
    (base / "class_names.json").write_text(json.dumps(CLASSES))
    report = export.export(base / "best.keras", base / "out", data_dir=fake, eval_images=8)
    return base / "out", report


def jpeg_bytes(size=(120, 90)) -> bytes:
    pixels = np.random.default_rng(1).integers(0, 255, (*size[::-1], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG")
    return buf.getvalue()


def test_export_writes_every_format(serving_dir):
    out, report = serving_dir
    import keras

    exported = keras.models.load_model(out / "model.keras", compile=False)
    assert "augmentation" not in [layer.name for layer in exported.layers]
    for name in ["model.keras", "class_names.json", "saved_model", "export_report.json"]:
        assert (out / name).exists(), name
    for variant in export.TFLITE_VARIANTS:
        assert (out / f"model_{variant}.tflite").exists()
        assert "accuracy" in report[variant]
    assert report["fp32"]["agreement_with_keras"] == 1.0
    assert report["int8"]["size_mb"] < report["fp32"]["size_mb"]


@pytest.mark.parametrize("backend", ["keras", "tflite"])
def test_predictor_returns_ranked_probabilities(serving_dir, backend):
    out, _ = serving_dir
    predictor = Predictor(out, backend=backend)
    result = predictor.predict(jpeg_bytes())
    probs = [p.probability for p in result["predictions"]]
    assert len(probs) == len(CLASSES)
    assert probs == sorted(probs, reverse=True)
    assert {p.label for p in result["predictions"]} == set(CLASSES)


def test_keras_and_tflite_agree(serving_dir):
    out, _ = serving_dir
    image = jpeg_bytes()
    k = Predictor(out, backend="keras").predict(image)["predictions"]
    t = Predictor(out, backend="tflite", tflite_variant="fp32").predict(image)["predictions"]
    assert k[0].label == t[0].label
    assert k[0].probability == pytest.approx(t[0].probability, abs=1e-3)


def test_explain_returns_overlay(serving_dir):
    out, _ = serving_dir
    overlay_img, pred = Predictor(out).explain(jpeg_bytes())
    assert overlay_img.shape == (64, 64, 3)
    assert pred.label in CLASSES


def test_load_rgb_handles_grayscale_png():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((10, 12), dtype=np.uint8)).save(buf, format="PNG")
    assert load_rgb(buf.getvalue()).shape == (10, 12, 3)


@pytest.fixture
def client(serving_dir, monkeypatch):
    out, _ = serving_dir
    monkeypatch.setenv("MODEL_DIR", str(out))
    from app import main

    main.get_predictor.cache_clear()
    yield TestClient(main.app)
    main.get_predictor.cache_clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["num_classes"] == len(CLASSES)


def test_predict_endpoint(client):
    r = client.post("/predict", files={"file": ("food.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == len(CLASSES)
    assert isinstance(body["uncertain"], bool)


def test_predict_rejects_non_images(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_web_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "gradio" in r.text.lower()


def test_web_ui_classify_returns_label_heatmap_and_note(client):
    from app import main

    image = np.random.default_rng(2).integers(0, 255, (80, 100, 3), dtype=np.uint8)
    label, heatmap, note = main.classify(image)
    assert len(label) == len(CLASSES)
    assert heatmap.shape == (64, 64, 3)
    assert "ms" in note
    assert main.classify(None) == (None, None, main.NO_PHOTO)


def test_to_float32_keeps_weights_and_predictions():
    """GPU training saves models in mixed precision; serving needs plain float32."""
    import keras

    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        mixed, _ = models.build_model("mobilenetv3large", len(CLASSES), image_size=64, weights=None)
    finally:
        keras.mixed_precision.set_global_policy("float32")
    converted = export.to_float32(mixed)

    def compute_dtypes(model):
        found = {model.compute_dtype}
        for layer in getattr(model, "layers", []):
            found |= compute_dtypes(layer)
        return found

    assert "float16" in compute_dtypes(mixed)
    assert compute_dtypes(converted) == {"float32"}
    image = np.random.default_rng(0).uniform(0, 255, (1, 64, 64, 3)).astype("float32")
    np.testing.assert_allclose(converted(image), mixed(image), atol=0.01)


def test_trim_black_bars():
    from food101.predict import trim_black_bars

    photo = np.full((60, 80, 3), 120, dtype="uint8")
    screenshot = np.zeros((200, 100, 3), dtype="uint8")
    screenshot[70:130, 10:90] = photo
    np.testing.assert_array_equal(trim_black_bars(screenshot), photo)
    np.testing.assert_array_equal(trim_black_bars(photo), photo)
    night = np.zeros((50, 50, 3), dtype="uint8")
    assert trim_black_bars(night).shape == night.shape


def test_dish_list_has_101_unique_names():
    from food101.dishes import DISHES

    assert len(DISHES) == len(set(DISHES)) == 101


def test_predictions_are_monitored(client, monkeypatch, capsys):
    from food101 import monitor

    monkeypatch.setattr(monitor, "_recent", monitor.deque(maxlen=10))
    monkeypatch.setitem(monitor._cache, "frame", None)
    assert client.get("/monitoring/summary").json()["predictions"] == 0

    for _ in range(2):
        client.post("/predict", files={"file": ("food.jpg", jpeg_bytes(), "image/jpeg")})
    logged = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if "prediction" in line
    ]
    assert len(logged) == 2 and logged[0]["source"] == "api"
    assert set(logged[0]) == {"event", "source", "dish", "confidence", "uncertain", "latency_ms"}

    monkeypatch.setitem(monitor._cache, "frame", None)  # skip the one-minute cache
    summary = client.get("/monitoring/summary").json()
    assert summary["predictions"] == 2
    assert 0 <= summary["mean_confidence"] <= 1
    assert "reference" in summary
