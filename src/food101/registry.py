"""Pick the best model, register it in the MLflow Model Registry, and prepare it for serving.

Typical flow after a Kaggle run (download `mlflow_runs.zip` from the notebook's Output tab):

    unzip mlflow_runs.zip -d ~/Desktop/project1
    python -m food101.registry relocate                    # fix Kaggle paths (once)
    python -m food101.registry promote                     # register the best run as "champion"
    python -m food101.registry export --out models/serving # champion -> files the app loads
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # browse runs and the registry

The Model Registry is where a team keeps track of which trained model is the
current production one. Each registration gets a version number, and the alias
"champion" points at the version the app should serve, so promoting a better
model later is a single command.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

MODEL_NAME = "food101-classifier"
ALIAS = "champion"
DEFAULT_DB = "mlflow.db"


def relocate(
    db_path: str | Path = DEFAULT_DB, old: str = "/kaggle/working", new: str | None = None
):
    """Rewrite absolute artifact paths stored in an MLflow SQLite database.

    MLflow saves artifact locations as absolute paths, e.g.
    /kaggle/working/mlruns/1/<run>/artifacts. After copying the database to
    another machine, those paths must point at the local copy of `mlruns/`.
    Returns the number of values changed.
    """
    db_path = Path(db_path).resolve()
    new = str(Path(new).resolve()) if new else str(db_path.parent)
    changed = 0
    with sqlite3.connect(db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            for _, column, col_type, *_ in conn.execute(f'PRAGMA table_info("{table}")'):
                if "CHAR" not in col_type.upper() and "TEXT" not in col_type.upper():
                    continue
                cur = conn.execute(
                    f'UPDATE "{table}" SET "{column}" = REPLACE("{column}", ?, ?) '
                    f'WHERE "{column}" LIKE ?',
                    (old, new, f"%{old}%"),
                )
                changed += cur.rowcount
    return changed


SELECTION_METRIC = "best_val_accuracy"


def _score(run) -> float | None:
    """Validation accuracy, the one score every finished run has.

    All runs must be compared on the same metric: a model that was scored on the
    test set can't be ranked against one that only has a validation score. Choosing
    on validation data also keeps the test score an honest final estimate.
    """
    return run.data.metrics.get(SELECTION_METRIC)


def best_run(experiment: str = "food101"):
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise ValueError(f"No MLflow experiment named {experiment!r}")
    runs = client.search_runs([exp.experiment_id], filter_string="attributes.status = 'FINISHED'")
    runs = [r for r in runs if _score(r) is not None]
    if not runs:
        raise ValueError(f"No finished runs with the {SELECTION_METRIC} metric")
    return max(runs, key=_score)


def promote(experiment: str = "food101", run_id: str | None = None) -> dict:
    """Register a run's model (the best one by default) and point the "champion" alias at it."""
    client = MlflowClient()
    run = client.get_run(run_id) if run_id else best_run(experiment)
    score, metric = _score(run), SELECTION_METRIC
    if score is None:
        raise ValueError(f"Run {run.info.run_id} has no {metric} metric")
    version = mlflow.register_model(
        f"runs:/{run.info.run_id}/model",
        MODEL_NAME,
        tags={"selected_by": metric, "score": f"{score:.4f}"},
    )
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    client.update_model_version(
        MODEL_NAME,
        version.version,
        description=(
            f"{run.data.params.get('model', '?')} ({run.info.run_name}): {metric} = {score:.4f}"
        ),
    )
    info = {
        "model_name": MODEL_NAME,
        "version": str(version.version),
        "alias": ALIAS,
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        metric: score,
    }
    print(json.dumps(info, indent=2))
    return info


def export_champion(out_dir: str | Path, data_dir: str | None = None, eval_images: int = 1000):
    """Download the champion's checkpoint and export it for the app (see food101.export)."""
    from food101.export import export

    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    with tempfile.TemporaryDirectory() as tmp:
        files = Path(
            mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="model_file")
        )
        best = files / "best.keras"
        mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path="class_names.json", dst_path=str(files)
        )
        local = Path(tmp) / "best.keras"
        local.write_bytes(best.read_bytes())
        (Path(tmp) / "class_names.json").write_text((files / "class_names.json").read_text())
        report = export(local, out_dir, data_dir, eval_images)
    (Path(out_dir) / "champion.json").write_text(
        json.dumps(
            {"model_name": MODEL_NAME, "version": str(version.version), "run_id": version.run_id}
        )
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MLflow Model Registry helpers")
    parser.add_argument("--db", default=DEFAULT_DB, help="MLflow SQLite database")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("relocate", help="Fix absolute paths after copying the database")
    r.add_argument("--old", default="/kaggle/working")
    r.add_argument("--new", help="Folder that now holds mlruns/ (default: the database's folder)")
    p = sub.add_parser("promote", help="Register the best (or a given) run as champion")
    p.add_argument("--experiment", default="food101")
    p.add_argument("--run-id")
    e = sub.add_parser("export", help="Export the champion model for serving")
    e.add_argument("--out", default="models/serving")
    e.add_argument("--data-dir")
    e.add_argument("--eval-images", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.command == "relocate":
        print(f"Updated {relocate(args.db, args.old, args.new)} stored paths")
        return
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{Path(args.db).resolve()}")
    if args.command == "promote":
        promote(args.experiment, args.run_id)
    else:
        export_champion(args.out, args.data_dir, args.eval_images)


if __name__ == "__main__":
    main()
