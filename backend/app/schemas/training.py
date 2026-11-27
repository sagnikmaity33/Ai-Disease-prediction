from datetime import datetime

from pydantic import Field

from backend.app.schemas.common import StrictModel
from backend.app.schemas.model import Metrics
from backend.app.utils.enums import ClientId, PartitionStrategy, TrainingStatus


class TrainingConfiguration(StrictModel):
    num_clients: int = Field(default=3, ge=1, le=10)
    rounds: int = Field(default=5, ge=1, le=1000)
    local_epochs: int = Field(default=2, ge=1, le=100)
    batch_size: int = Field(default=32, ge=1, le=4096)
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    seed: int = 42
    partition_strategy: PartitionStrategy = PartitionStrategy.IID
    hidden_dims: list[int] = Field(default_factory=lambda: [64, 32])
    dropout: float = Field(default=0.1, ge=0, le=1)


class ClientMetrics(StrictModel):
    client_id: ClientId
    samples: int
    loss: float
    metrics: Metrics
    round_number: int | None = None


class RoundMetrics(StrictModel):
    round_number: int
    global_loss: float | None
    global_metrics: Metrics | None
    client_metrics: list[ClientMetrics]
    aggregated_parameters_hash: str | None = None


class TrainingStatusResponse(StrictModel):
    training_id: str
    status: TrainingStatus
    progress: float = Field(ge=0, le=1)
    current_round: int
    total_rounds: int
    message: str
    updated_at: datetime


class TrainingStartRequest(StrictModel):
    dataset_id: str
    configuration: TrainingConfiguration = Field(default_factory=TrainingConfiguration)
    experiment_name: str
