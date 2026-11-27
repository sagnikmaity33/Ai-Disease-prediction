from datetime import datetime
from typing import Literal

from pydantic import Field

from backend.app.schemas.common import StrictModel
from backend.app.schemas.model import ExplanationContribution


class PredictionRequest(StrictModel):
    features: dict[str, float] = Field(min_length=1)
    model_version: str | None = None
    include_agent_report: bool = False


class PredictionExplanation(StrictModel):
    method: str
    contributions: list[ExplanationContribution]
    limitations: list[str]


class PredictionResponse(StrictModel):
    prediction_id: str
    model_version: str
    risk_probability: float = Field(ge=0, le=1)
    predicted_class: int
    predicted_label: str
    explanation: PredictionExplanation | None
    limitations: list[str]
    decision_support_report: dict[str, object] | None = None
    experimental: Literal[True] = True


class PredictionRecord(StrictModel):
    id: str
    model_id: str
    model_version: str
    input_hash: str
    risk_probability: float
    predicted_class: int
    created_at: datetime
