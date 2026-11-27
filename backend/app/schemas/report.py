from datetime import datetime
from typing import Literal

from backend.app.schemas.common import Finding, StrictModel
from backend.app.utils.enums import ReportType, ReviewDecision, Severity


class EvidenceRef(StrictModel):
    source_id: str
    title: str
    snippet: str
    location: str | None = None


class RiskReport(StrictModel):
    summary: str
    severity: Severity
    metric_summary: dict[str, float]
    findings: list[Finding]
    warnings: list[str]
    limitations: list[str]


class ResearchSource(StrictModel):
    id: str
    title: str
    path: str
    content_hash: str
    summary: str
    tags: list[str]


class ResearchResult(StrictModel):
    query: str
    sources: list[ResearchSource]
    summary: str
    evidence_sufficient: bool
    limitations: list[str]


class AgentReport(StrictModel):
    agent_name: str
    status: str
    summary: str
    findings: list[Finding]
    evidence: list[EvidenceRef]
    recommendations: list[str]
    created_at: datetime


class DecisionSupportReport(StrictModel):
    summary: str
    model_output_interpretation: str
    limitations: list[str]
    evidence: list[EvidenceRef]
    suggested_next_steps: list[str]
    human_review_required: bool = True
    experimental: Literal[True] = True


class ReviewerResult(StrictModel):
    decision: ReviewDecision
    rationale: str
    findings: list[Finding]
    schema_valid: bool


class ReportRecord(StrictModel):
    id: str
    experiment_id: str
    report_type: ReportType
    content: dict[str, object]
    created_at: datetime
