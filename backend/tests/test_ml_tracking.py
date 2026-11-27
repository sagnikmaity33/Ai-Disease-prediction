import json
from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.ml.tracking import MLflowTracker, local_tracking_path


def test_file_tracking_writes_local_run_record(tmp_path: Path):
    settings = Settings(mlflow_tracking_uri=str(tmp_path / "mlruns"))
    tracker = MLflowTracker(settings, use_mlflow=False)

    run = tracker.start_run("phase3_baselines", "logreg")
    tracker.log_params(run, {"model_type": "logistic_regression", "seed": 42})
    tracker.log_metrics(run, {"accuracy": 0.81, "roc_auc": 0.9, "unused": None})
    destination = tracker.finish_run(run)

    assert destination is not None
    assert destination.exists()
    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["experiment_name"] == "phase3_baselines"
    assert record["run_name"] == "logreg"
    assert record["params"]["model_type"] == "logistic_regression"
    assert record["metrics"] == {"accuracy": 0.81, "roc_auc": 0.9}
    assert record["status"] == "finished"


def test_tracking_rejects_remote_uri():
    settings = Settings(mlflow_tracking_uri="https://tracking.example.test")
    with pytest.raises(ValueError, match="remote tracking URIs"):
        MLflowTracker(settings, use_mlflow=False)


def test_file_uri_points_to_local_directory(tmp_path: Path):
    resolved = local_tracking_path((tmp_path / "mlruns").as_uri())
    assert resolved == (tmp_path / "mlruns").resolve()


def test_local_sqlite_uri_points_to_local_database(tmp_path: Path):
    resolved = local_tracking_path(f"sqlite:///{tmp_path / 'mlflow.db'}")
    assert resolved == (tmp_path / "mlflow.db").resolve()


def test_remote_sqlite_uri_is_rejected():
    with pytest.raises(ValueError, match="remote sqlite tracking URIs"):
        local_tracking_path("sqlite://db.example.test/mlflow.db")
