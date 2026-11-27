"""Local-only experiment tracking built around ``settings.mlflow_tracking_uri``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from backend.app.config import Settings, get_settings
from backend.app.ml.metrics import flatten_metrics
from backend.app.schemas.model import Metrics
from backend.app.utils.ids import new_id
from backend.app.utils.timestamps import utc_now

_TRACKING_RUNS_DIR = "fedmed_runs"
_REMOTE_SCHEMES = {"http", "https", "databricks", "postgresql", "mysql"}


@dataclass
class TrackingRun:
    """Handle for one local tracking run."""

    run_id: str
    experiment_name: str
    run_name: str | None
    started_at: datetime
    tracking_uri: str
    backend: Literal["mlflow", "file"]
    finished_at: datetime | None = None
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    native_run: Any = field(default=None, repr=False)


def local_tracking_path(tracking_uri: str) -> Path:
    """Resolve a local tracking URI and reject anything that could use the network."""
    parsed = urlparse(tracking_uri)
    if parsed.scheme in _REMOTE_SCHEMES:
        raise ValueError(f"remote tracking URIs are not allowed: {tracking_uri}")
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"remote file tracking URIs are not allowed: {tracking_uri}")
        path = Path(unquote(parsed.path))
    elif parsed.scheme == "sqlite":
        if parsed.netloc:
            raise ValueError(f"remote sqlite tracking URIs are not allowed: {tracking_uri}")
        raw_path = unquote(parsed.path)
        path = Path(raw_path[1:] if raw_path.startswith("/") else raw_path)
    elif parsed.scheme == "":
        path = Path(tracking_uri)
    else:
        raise ValueError(f"unsupported tracking URI: {tracking_uri}")
    return path.expanduser().resolve()


class MLflowTracker:
    """Log runs to local MLflow when available, or to local JSON files otherwise.

    Remote tracking servers are never contacted; non-local URIs are rejected before
    MLflow is configured or imported.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        use_mlflow: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tracking_uri = self.settings.mlflow_tracking_uri
        self.local_path = local_tracking_path(self.tracking_uri)
        self.use_mlflow = self._mlflow_available() if use_mlflow is None else use_mlflow
        if self.use_mlflow and not self._mlflow_available():
            raise ValueError("MLflow was requested but is not installed")

    @staticmethod
    def _mlflow_module() -> Any | None:
        try:
            import mlflow  # noqa: PLC0415
        except ImportError:
            return None
        return mlflow

    @classmethod
    def _mlflow_available(cls) -> bool:
        return cls._mlflow_module() is not None

    def start_run(self, experiment_name: str, run_name: str | None = None) -> TrackingRun:
        run = TrackingRun(
            run_id=new_id("run"),
            experiment_name=experiment_name,
            run_name=run_name,
            started_at=utc_now(),
            tracking_uri=self.tracking_uri,
            backend="mlflow" if self.use_mlflow else "file",
        )
        if not self.use_mlflow:
            return run

        mlflow = self._mlflow_module()
        if mlflow is None:
            raise ValueError("MLflow was requested but is not installed")
        if self.tracking_uri.lower().startswith("sqlite:"):
            mlflow.set_tracking_uri(f"sqlite:///{self.local_path}")
        else:
            mlflow.set_tracking_uri(self.local_path.as_uri())
        mlflow.set_experiment(experiment_name)
        native_run = mlflow.start_run(run_name=run_name)
        run.run_id = native_run.info.run_id
        run.native_run = native_run
        return run

    def log_params(self, run: TrackingRun, params: Mapping[str, Any]) -> None:
        serialized = {str(key): str(value) for key, value in params.items()}
        run.params.update(serialized)
        if run.native_run is not None:
            mlflow = self._mlflow_module()
            if mlflow is not None:
                mlflow.log_params(serialized)

    def log_metrics(
        self,
        run: TrackingRun,
        metrics: Metrics | Mapping[str, float | int | None],
    ) -> None:
        values = flatten_metrics(metrics) if isinstance(metrics, Metrics) else metrics
        clean: dict[str, float] = {}
        for key, value in values.items():
            if value is None:
                continue
            number = float(value)
            if number != number:
                continue
            clean[str(key)] = number
        run.metrics.update(clean)
        if run.native_run is not None:
            mlflow = self._mlflow_module()
            if mlflow is not None:
                mlflow.log_metrics(clean)

    def log_artifact(self, run: TrackingRun, path: str | Path) -> None:
        artifact = str(Path(path).resolve())
        run.artifacts.append(artifact)
        if run.native_run is not None:
            mlflow = self._mlflow_module()
            if mlflow is not None:
                mlflow.log_artifact(artifact)

    def finish_run(self, run: TrackingRun) -> Path | None:
        run.finished_at = utc_now()
        if run.native_run is not None:
            mlflow = self._mlflow_module()
            if mlflow is not None:
                mlflow.end_run()
            return None

        record = {
            "run_id": run.run_id,
            "experiment_name": run.experiment_name,
            "run_name": run.run_name,
            "tracking_uri": run.tracking_uri,
            "started_at": run.started_at.isoformat(),
            "finished_at": run.finished_at.isoformat(),
            "status": "finished",
            "params": run.params,
            "metrics": run.metrics,
            "artifacts": run.artifacts,
        }
        run_directory = self.local_path / _TRACKING_RUNS_DIR
        run_directory.mkdir(parents=True, exist_ok=True)
        destination = run_directory / f"{run.run_id}.json"
        destination.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        return destination
