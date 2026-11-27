from datetime import datetime

from pydantic import Field

from backend.app.schemas.common import Finding, StrictModel
from backend.app.schemas.report import AgentReport, DecisionSupportReport, ReviewerResult
from backend.app.utils.enums import WorkflowStatus


class AgentAnalysisRequest(StrictModel):
    experiment_id: str
    include_research: bool = True
    max_retries: int = Field(default=1, ge=0, le=3)


class WorkflowStateSchema(StrictModel):
    experiment_id: str
    workflow_status: WorkflowStatus
    retry_count: int
    errors: list[str]
    dataset_quality_report: dict[str, object] | None = None
    experiment_results: dict[str, object] | None = None
    client_metrics: list[dict[str, object]]
    research_results: dict[str, object] | None = None
    risk_report: dict[str, object] | None = None
    analyst_report: AgentReport | None = None
    decision_support_report: DecisionSupportReport | None = None
    reviewer_result: ReviewerResult | None = None
    findings: list[Finding]


class AgentAnalysisResponse(StrictModel):
    workflow_id: str
    experiment_id: str
    status: WorkflowStatus
    decision_support_report: DecisionSupportReport | None
    reviewer_result: ReviewerResult | None
    errors: list[str]
    created_at: datetime
