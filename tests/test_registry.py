"""Simulates the Kaggle -> laptop flow: train, copy the MLflow files elsewhere,
fix paths, promote the best run to "champion", and export it for serving."""

import shutil
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from food101 import registry
from food101.train import TrainConfig, train


@pytest.fixture
def copied_tracking(fake_food101, tmp_path, monkeypatch):
    kaggle = tmp_path / "kaggle_working"
    kaggle.mkdir()
    monkeypatch.chdir(kaggle)
    uri = f"sqlite:///{kaggle / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    for model in ["baseline", "mobilenetv3large"]:
        train(
            TrainConfig(
                run_name=model,
                model=model,
                data_dir=str(fake_food101),
                output_dir=str(kaggle / "models"),
                image_size=64,
                batch_size=4,
                val_fraction=0.2,
                epochs=1,
                fine_tune_epochs=0,
                steps_per_epoch=2,
                weights=None,
                cache=False,
            )
        )

    # "Download" to another machine, then delete the original so old paths break.
    laptop = tmp_path / "laptop"
    laptop.mkdir()
    shutil.copy(kaggle / "mlflow.db", laptop / "mlflow.db")
    shutil.copytree(kaggle / "mlruns", laptop / "mlruns")
    shutil.rmtree(kaggle)
    monkeypatch.chdir(laptop)

    changed = registry.relocate(laptop / "mlflow.db", old=str(kaggle), new=str(laptop))
    assert changed > 0
    uri = f"sqlite:///{laptop / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    return laptop


def test_promote_registers_best_run_as_champion(copied_tracking):
    best = registry.best_run()
    info = registry.promote()
    assert info["run_id"] == best.info.run_id
    version = MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, registry.ALIAS)
    assert version.run_id == best.info.run_id

    # Promoting again creates version 2 and moves the alias.
    assert registry.promote(run_id=best.info.run_id)["version"] == "2"


def test_export_champion_writes_serving_files(copied_tracking, fake_food101):
    registry.promote()
    out = copied_tracking / "serving"
    report = registry.export_champion(out, data_dir=str(fake_food101), eval_images=6)
    for name in ["model.keras", "class_names.json", "model_fp16.tflite", "champion.json"]:
        assert (out / name).exists(), name
    assert "accuracy" in report["keras"]


def test_best_run_compares_every_run_on_validation_accuracy(tmp_path, monkeypatch):
    """A test score on a weaker model must not beat a stronger, not-yet-tested one."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("food101", artifact_location=str(tmp_path / "artifacts"))
    mlflow.set_experiment("food101")
    with mlflow.start_run(run_name="small"):
        mlflow.log_metrics({"best_val_accuracy": 0.74, "test_accuracy": 0.79})
    with mlflow.start_run(run_name="large"):
        mlflow.log_metric("best_val_accuracy", 0.78)
    assert registry.best_run().info.run_name == "large"


def test_config_run_names_match_file_names():
    """The training notebook finds each run and its model folder by config name."""
    configs = list((Path(__file__).parent.parent / "configs").glob("*.yaml"))
    assert configs
    for path in configs:
        assert TrainConfig.from_yaml(path).run_name == path.stem
