from datetime import datetime
from typing import Literal

from backend.app.schemas.common import StrictModel


class DriftIndicator(StrictModel):
    feature: str
    psi: float
    threshold: float
    drifted: bool
    reference_window: str
    current_window: str


class RetrainingRecommendation(StrictModel):
    reason: str
    priority: str
    suggested_action: str
    automatic: Literal[False] = False


class MonitoringReport(StrictModel):
    generated_at: datetime
    experiment_ids: list[str]
    performance_history: list[dict[str, object]]
    client_performance: list[dict[str, object]]
    drift: list[DriftIndicator]
    recommendations: list[RetrainingRecommendation]
    limitations: list[str]
