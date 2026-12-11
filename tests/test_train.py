"""End-to-end smoke tests: a couple of training steps on the fake dataset."""

import mlflow
import pytest

from food101.train import TrainConfig, train


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow stores run files under ./mlruns
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    return uri


@pytest.mark.parametrize("model", ["baseline", "mobilenetv3large"])
def test_training_logs_to_mlflow(fake_food101, tmp_path, tracking, model):
    cfg = TrainConfig(
        run_name=f"test_{model}",
        experiment="tests",
        model=model,
        data_dir=str(fake_food101),
        output_dir=str(tmp_path / "models"),
        image_size=64,
        batch_size=4,
        val_fraction=0.2,
        epochs=1,
        fine_tune_epochs=1,
        steps_per_epoch=2,
        weights=None,  # no ImageNet download in tests
    )
    results = train(cfg)

    assert 0.0 <= results["best_val_accuracy"] <= 1.0
    assert (tmp_path / "models" / f"test_{model}" / "best.keras").exists()

    run = mlflow.get_run(results["run_id"])
    assert run.data.params["model"] == model
    assert "val_accuracy" in run.data.metrics
    assert "latency_ms" in run.data.metrics
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(results["run_id"])}
    assert {"training_curves.png", "class_names.json", "config.yaml"} <= artifacts


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model: baseline\nepochs: 3\n")
    cfg = TrainConfig.from_yaml(path, ["epochs=1", "batch_size=8"])
    assert (cfg.model, cfg.epochs, cfg.batch_size) == ("baseline", 1, 8)
    with pytest.raises(ValueError):
        TrainConfig.from_yaml(path, ["not_a_setting=1"])
