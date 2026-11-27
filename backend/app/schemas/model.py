from datetime import datetime
from typing import Any

from pydantic import Field

from backend.app.schemas.common import StrictModel
from backend.app.utils.enums import ModelRole, ModelType


class ConfusionMatrix(StrictModel):
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


class Metrics(StrictModel):
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    specificity: float | None = None
    brier_score: float | None = None
    confusion_matrix: ConfusionMatrix | None = None
    support: int = 0
    undefined_reason: str | None = None


class ModelMetadata(StrictModel):
    id: str
    name: str
    version: str
    model_type: ModelType
    role: ModelRole
    parameters: dict[str, Any]
    artifact_path: str
    created_at: datetime


class ModelEvaluation(StrictModel):
    id: str
    model_id: str
    model_version: str
    role: ModelRole
    population: str
    metrics: Metrics
    created_at: datetime


class ExplanationContribution(StrictModel):
    feature: str
    value: float
    contribution: float


class ModelExplanation(StrictModel):
    model_id: str
    method: str
    global_importance: list[ExplanationContribution]
    local_contributions: list[ExplanationContribution] = Field(default_factory=list)
    causal_claim: bool = False
    limitations: list[str]
