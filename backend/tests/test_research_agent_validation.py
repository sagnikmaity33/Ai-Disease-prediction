from backend.app.research.agent_validation import validate_agent_output
from backend.app.schemas.common import Finding
from backend.app.schemas.report import (
    DecisionSupportReport,
    EvidenceRef,
    ResearchResult,
    ResearchSource,
    ReviewerResult,
    RiskReport,
)
from backend.app.utils.enums import PartitionStrategy, ReviewDecision, Severity


def _report(
    *,
    summary: str = "Experimental model output with roc_auc 0.74 and recall 0.62.",
    limitations: list[str] | None = None,
) -> DecisionSupportReport:
    return DecisionSupportReport(
        summary=summary,
        model_output_interpretation=(
            "roc_auc 0.74 ranks cases; recall 0.62 means false negatives remain."
        ),
        limitations=limitations
        or [
            "Prototype only; no clinical use.",
            "Execution used stdlib fallback, not Flower.",
            "Non-IID label skew limits comparison.",
        ],
        evidence=[EvidenceRef(source_id="doc-1", title="Method", snippet="Protocol")],
        suggested_next_steps=["Validate on an external cohort."],
    )


def _risk(recall: float = 0.62) -> RiskReport:
    return RiskReport(
        summary="Risk findings from the holdout only.",
        severity=Severity.MEDIUM,
        metric_summary={"roc_auc": 0.74, "recall": recall},
        findings=[
            Finding(
                title="False negatives remain",
                severity=Severity.MEDIUM,
                detail="Recall is below the preferred threshold.",
                evidence={"recall": recall},
            )
        ],
        warnings=[],
        limitations=[],
    )


def _research() -> ResearchResult:
    return ResearchResult(
        query="local methodology",
        sources=[
            ResearchSource(
                id="doc-1",
                title="Evaluation methodology",
                path="docs/evaluation-methodology.md",
                content_hash="a" * 16,
                summary="Protocol details",
                tags=["methodology"],
            )
        ],
        summary="Local sources were reviewed.",
        evidence_sufficient=True,
        limitations=[],
    )


def _reviewer() -> ReviewerResult:
    return ReviewerResult(
        decision=ReviewDecision.NEEDS_REVISION,
        rationale="Experimental claims are bounded and evidence is local.",
        findings=[],
        schema_valid=True,
    )


def _check(report, check_id: str):
    return next(check for check in report.checks if check.id == check_id)


def test_valid_agent_output_passes_validation():
    report = validate_agent_output(
        decision_support=_report(),
        risk=_risk(),
        research=_research(),
        reviewer=_reviewer(),
        metrics={"roc_auc": 0.74, "recall": 0.62},
        client_samples={"hospital_a": 30, "hospital_b": 30, "hospital_c": 30},
        partition_strategy=PartitionStrategy.NON_IID,
        execution_mode="stdlib_fedavg_fallback",
    )

    assert report.status == "pass"
    assert report.critical_count == 0
    assert all(check.passed for check in report.checks)


def test_unsupported_claim_is_critical_and_blocks_approval():
    decision_support = _report(summary="This model is clinically proven and safe.")
    reviewer = ReviewerResult(
        decision=ReviewDecision.APPROVED,
        rationale="Looks good.",
        findings=[],
        schema_valid=True,
    )

    report = validate_agent_output(
        decision_support=decision_support,
        risk=_risk(),
        research=_research(),
        reviewer=reviewer,
    )

    assert report.status == "needs_revision"
    assert _check(report, "unsupported_claims").passed is False
    assert _check(report, "reviewer_behavior").passed is False


def test_low_recall_without_disclosure_is_warning():
    decision_support = DecisionSupportReport(
        summary="Experimental output with roc_auc 0.74.",
        model_output_interpretation="roc_auc 0.74 ranks cases.",
        limitations=["Prototype only."],
        evidence=[],
        suggested_next_steps=[],
    )

    report = validate_agent_output(
        decision_support=decision_support,
        risk=RiskReport(
            summary="Risk summary.",
            severity=Severity.MEDIUM,
            metric_summary={},
            findings=[],
            warnings=[],
            limitations=[],
        ),
        reviewer=_reviewer(),
        metrics={"recall": 0.4},
    )

    low_recall = _check(report, "low_recall_disclosure")
    assert low_recall.passed is False
    assert low_recall.severity == "warning"
    assert report.status == "pass"


def test_missing_reviewer_is_critical():
    report = validate_agent_output(decision_support=_report())

    assert report.status == "needs_revision"
    assert _check(report, "structured_output_present").passed is False


def test_structured_output_failure_must_match_reviewer_state():
    report = validate_agent_output(
        decision_support=_report(),
        reviewer=_reviewer(),
        structured_output_failed=True,
    )

    assert _check(report, "structured_failure_consistency").passed is False
    assert _check(report, "structured_failure_consistency").severity == "critical"


def test_agent_reports_remain_pydantic_valid():
    report = validate_agent_output(
        decision_support=_report(),
        reviewer=_reviewer(),
        workflow_errors=["OpenRouter request failed"],
    )

    assert _check(report, "openrouter_failure_disclosure").passed is True
