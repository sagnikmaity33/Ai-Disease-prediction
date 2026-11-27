"""Contracts for reproducible Phase 9 research experiments."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from backend.app.research.datasets import DatasetKind
from backend.app.schemas.common import StrictModel
from backend.app.schemas.model import Metrics
from backend.app.schemas.training import ClientMetrics, RoundMetrics
from backend.app.utils.enums import PartitionStrategy

ExperimentId = Literal["E1", "E2", "E3", "E4", "E5", "E6"]
BackendRequest = Literal["stdlib", "flower", "auto"]


class ResearchExperimentConfig(StrictModel):
    dataset_kind: DatasetKind = "synthetic"
    pima_csv: str | None = None
    row_count: int = Field(default=600, ge=30)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1)
    experiments: list[ExperimentId] = Field(
        default_factory=lambda: ["E1", "E2", "E3", "E4", "E5", "E6"],
        min_length=1,
    )
    rounds: int = Field(default=2, ge=1)
    local_epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=0.01, gt=0.0)
    hidden_dims: list[int] = Field(default_factory=lambda: [16], min_length=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    centralized_epochs: int = Field(default=30, ge=1)
    n_estimators: int = Field(default=10, ge=1)
    max_depth: int = Field(default=5, ge=1)
    backend: BackendRequest = "stdlib"
    use_mlflow: bool = True
    output_dir: str = "./research_results"


class ExperimentResult(StrictModel):
    id: str
    experiment_id: ExperimentId
    name: str
    dataset: dict[str, Any]
    seed: int
    partition_strategy: PartitionStrategy
    model: str
    execution_mode: str
    backend_requested: BackendRequest
    backend_used: str | None = None
    flower_version: str | None = None
    fallback_reason: str | None = None
    training_config: dict[str, Any]
    metrics: Metrics
    client_metrics: list[ClientMetrics] = Field(default_factory=list)
    client_holdout_metrics: dict[str, Metrics] = Field(default_factory=dict)
    round_history: list[RoundMetrics] = Field(default_factory=list)
    artifact_path: str | None = None
    tracking_run_id: str | None = None
    tracking_path: str | None = None
    limitations: list[str] = Field(default_factory=list)
    created_at: datetime


class ResearchRunResult(StrictModel):
    config: dict[str, Any]
    results: list[ExperimentResult]
    summary: dict[str, Any]
    comparison: dict[str, Any]
    created_at: datetime


__all__ = [
    "BackendRequest",
    "ExperimentId",
    "ExperimentResult",
    "ResearchExperimentConfig",
    "ResearchRunResult",
]
