from datetime import datetime

from backend.app.schemas.common import StrictModel
from backend.app.schemas.model import Metrics, ModelEvaluation
from backend.app.schemas.training import ClientMetrics, RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import ExperimentStatus, PartitionStrategy


class ExperimentCreate(StrictModel):
    name: str
    dataset_id: str
    description: str = ""
    partition_strategy: PartitionStrategy = PartitionStrategy.IID
    configuration: TrainingConfiguration


class Experiment(StrictModel):
    id: str
    name: str
    dataset_id: str
    description: str
    status: ExperimentStatus
    partition_strategy: PartitionStrategy
    configuration: TrainingConfiguration
    global_metrics: Metrics | None = None
    client_metrics: list[ClientMetrics]
    round_history: list[RoundMetrics]
    mlflow_run_id: str | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class ExperimentMetrics(StrictModel):
    experiment_id: str
    global_metrics: Metrics | None
    client_metrics: list[ClientMetrics]
    round_history: list[RoundMetrics]
    comparisons: list[ModelEvaluation]
