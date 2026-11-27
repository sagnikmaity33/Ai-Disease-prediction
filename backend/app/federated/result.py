"""Serializable result contract for one federated experiment."""

from __future__ import annotations

from typing import Any, Literal

from backend.app.schemas.common import StrictModel
from backend.app.schemas.model import ModelEvaluation
from backend.app.schemas.training import RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import PartitionStrategy


class FederatedExperimentResult(StrictModel):
    """Deterministic, agent-safe summary of a FedAvg run (no patient rows)."""

    experiment_name: str
    configuration: TrainingConfiguration
    backend: Literal["flower", "stdlib"]
    partition_strategy: PartitionStrategy
    rounds: list[RoundMetrics]
    final_parameters: list[float]
    model_state: dict[str, Any]
    feature_names: list[str]
    client_samples: dict[str, int]
    global_evaluation: ModelEvaluation
    tracking_run_id: str
    tracking_path: str | None
    artifact_path: str
    flower_version: str | None = None
    fallback_reason: str | None = None
