"""Centralized modeling, evaluation, explanation and tracking helpers."""

from backend.app.ml.baselines import (
    MODEL_REGISTRY,
    BaselineModel,
    LogisticRegressionBaseline,
    MLPBaseline,
    RandomForestBaseline,
    build_baseline,
    model_from_state,
    train_baseline,
)
from backend.app.ml.explainability import explain_model
from backend.app.ml.metrics import (
    compute_confusion_matrix,
    compute_metrics,
    evaluate_model,
    flatten_metrics,
    metrics_from_mapping,
)
from backend.app.ml.persistence import (
    load_model,
    load_model_metadata,
    persist_model,
    resolve_artifacts_dir,
)
from backend.app.ml.tracking import MLflowTracker, TrackingRun, local_tracking_path

__all__ = [
    "MODEL_REGISTRY",
    "MLPBaseline",
    "MLflowTracker",
    "RandomForestBaseline",
    "TrackingRun",
    "BaselineModel",
    "LogisticRegressionBaseline",
    "build_baseline",
    "compute_confusion_matrix",
    "compute_metrics",
    "evaluate_model",
    "explain_model",
    "flatten_metrics",
    "load_model",
    "load_model_metadata",
    "local_tracking_path",
    "metrics_from_mapping",
    "model_from_state",
    "persist_model",
    "resolve_artifacts_dir",
    "train_baseline",
]
