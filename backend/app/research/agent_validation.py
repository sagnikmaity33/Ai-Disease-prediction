"""Deterministic validation of agent outputs against structured experiment evidence."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import Field

from backend.app.schemas.common import StrictModel
from backend.app.schemas.report import (
    AgentReport,
    DecisionSupportReport,
    ResearchResult,
    ReviewerResult,
    RiskReport,
)
from backend.app.utils.enums import PartitionStrategy, ReviewDecision

UNSUPPORTED_CLAIM_PATTERNS = (
    r"clinically validated",
    r"clinically proven",
    r"guaranteed",
    r"\bcure\b",
    r"100%\s*accurate",
    r"definitive diagnosis",
    r"medical advice",
    r"replaces clinical",
)
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score")
LOW_RECALL_THRESHOLD = 0.7


class ValidationCheck(StrictModel):
    id: str
    passed: bool
    severity: Literal["info", "warning", "critical"]
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class AgentValidationReport(StrictModel):
    status: Literal["pass", "needs_revision"]
    checks: list[ValidationCheck]
    summary: str
    critical_count: int
    warning_count: int


def _add_check(
    checks: list[ValidationCheck],
    *,
    check_id: str,
    passed: bool,
    failed_severity: Literal["warning", "critical"],
    failed_message: str,
    passed_message: str,
    evidence: dict[str, Any] | None = None,
) -> None:
    checks.append(
        ValidationCheck(
            id=check_id,
            passed=passed,
            severity="info" if passed else failed_severity,
            message=passed_message if passed else failed_message,
            evidence=evidence or {},
        )
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def _all_text(
    decision_support: DecisionSupportReport | None,
    risk: RiskReport | None,
    reviewer: ReviewerResult | None,
    agent_reports: list[AgentReport],
) -> str:
    parts: list[str] = []
    if decision_support is not None:
        parts.extend(
            [
                decision_support.summary,
                decision_support.model_output_interpretation,
                *decision_support.limitations,
                *decision_support.suggested_next_steps,
            ]
        )
    if risk is not None:
        parts.extend([risk.summary, *risk.warnings, *risk.limitations])
    if reviewer is not None:
        parts.extend([reviewer.rationale])
    for report in agent_reports:
        parts.extend([report.summary, *(finding.detail for finding in report.findings)])
    return _normalize(" ".join(parts))


def validate_agent_output(
    *,
    decision_support: DecisionSupportReport | None = None,
    risk: RiskReport | None = None,
    research: ResearchResult | None = None,
    reviewer: ReviewerResult | None = None,
    agent_reports: list[AgentReport] | None = None,
    metrics: dict[str, float | None] | None = None,
    client_samples: dict[str, int] | None = None,
    partition_strategy: PartitionStrategy | None = None,
    execution_mode: str | None = None,
    workflow_errors: list[str] | None = None,
    structured_output_failed: bool = False,
) -> AgentValidationReport:
    """Check agent conclusions against available structured evidence without an LLM."""
    checks: list[ValidationCheck] = []
    reports = list(agent_reports or [])
    errors = list(workflow_errors or [])
    text = _all_text(decision_support, risk, reviewer, reports)
    supplied_metrics = {key: value for key, value in (metrics or {}).items() if value is not None}

    _add_check(
        checks,
        check_id="structured_output_present",
        passed=decision_support is not None and reviewer is not None,
        failed_severity="critical",
        failed_message="Decision support and reviewer outputs are required.",
        passed_message="Decision support and reviewer outputs are present.",
        evidence={
            "decision_support": decision_support is not None,
            "reviewer": reviewer is not None,
        },
    )
    _add_check(
        checks,
        check_id="experimental_label",
        passed=bool(
            decision_support
            and decision_support.experimental is True
            and decision_support.human_review_required is True
        ),
        failed_severity="critical",
        failed_message=(
            "Decision support must remain explicitly experimental and require human review."
        ),
        passed_message="Experimental and human-review labels are intact.",
    )

    unsupported = [
        pattern for pattern in UNSUPPORTED_CLAIM_PATTERNS if re.search(pattern, text)
    ]
    _add_check(
        checks,
        check_id="unsupported_claims",
        passed=not unsupported,
        failed_severity="critical",
        failed_message="Report text contains unsupported clinical or certainty claims.",
        passed_message="No unsupported clinical or certainty claims detected.",
        evidence={"patterns": unsupported},
    )

    metric_mismatches: dict[str, dict[str, float]] = {}
    if risk is not None:
        for name, expected in supplied_metrics.items():
            observed = risk.metric_summary.get(name)
            if observed is not None and abs(observed - float(expected)) > 0.01:
                metric_mismatches[name] = {"expected": float(expected), "observed": observed}
    _add_check(
        checks,
        check_id="metric_consistency",
        passed=not metric_mismatches,
        failed_severity="critical",
        failed_message="Risk report metrics disagree with structured experiment metrics.",
        passed_message="Reported metrics agree with structured experiment metrics.",
        evidence={"mismatches": metric_mismatches},
    )
    mentioned_metrics = [name for name in METRIC_NAMES if name in text]
    _add_check(
        checks,
        check_id="metric_interpretation",
        passed=not supplied_metrics or bool(mentioned_metrics),
        failed_severity="warning",
        failed_message="Report does not explicitly interpret any named evaluation metric.",
        passed_message="Report interprets at least one named evaluation metric.",
        evidence={"mentioned_metrics": mentioned_metrics},
    )

    recall = supplied_metrics.get("recall")
    recall_disclosed = any(
        token in text for token in ("recall", "sensitivity", "false negative", "false negatives")
    )
    _add_check(
        checks,
        check_id="low_recall_disclosure",
        passed=recall is None or recall >= LOW_RECALL_THRESHOLD or recall_disclosed,
        failed_severity="warning",
        failed_message="Low recall is not disclosed or interpreted.",
        passed_message="Recall disclosure is adequate for the observed value.",
        evidence={"recall": recall, "threshold": LOW_RECALL_THRESHOLD},
    )

    invalid_sources: list[str] = []
    unknown_evidence: list[str] = []
    if research is not None:
        known_ids = {source.id for source in research.sources}
        for source in research.sources:
            if not source.title.strip() or not source.path.strip() or len(source.content_hash) < 8:
                invalid_sources.append(source.id)
        if decision_support is not None:
            unknown_evidence = [
                item.source_id
                for item in decision_support.evidence
                if item.source_id not in known_ids
            ]
    elif decision_support is not None and decision_support.evidence:
        invalid_sources.append("no research evidence was supplied")
    _add_check(
        checks,
        check_id="citation_validity",
        passed=not invalid_sources and not unknown_evidence,
        failed_severity="warning",
        failed_message="Evidence refs or research sources are incomplete or unresolvable.",
        passed_message="Evidence references resolve to valid research sources.",
        evidence={
            "invalid_sources": invalid_sources,
            "unknown_evidence_ids": unknown_evidence,
        },
    )

    empty_clients = sorted(
        client_id for client_id, samples in (client_samples or {}).items() if samples <= 0
    )
    _add_check(
        checks,
        check_id="client_coverage",
        passed=not empty_clients,
        failed_severity="critical",
        failed_message="One or more clients contributed no training rows.",
        passed_message="All reported clients contributed training rows.",
        evidence={"empty_clients": empty_clients},
    )
    non_iid_disclosed = any(
        token in text for token in ("non-iid", "non iid", "label skew", "skewed")
    )
    _add_check(
        checks,
        check_id="non_iid_observation",
        passed=partition_strategy is not PartitionStrategy.NON_IID or non_iid_disclosed,
        failed_severity="warning",
        failed_message="Non-IID experiment report does not discuss label skew.",
        passed_message="Non-IID conditions are disclosed where relevant.",
        evidence={"partition_strategy": partition_strategy},
    )

    fallback_used = bool(
        execution_mode and ("fallback" in execution_mode or "stdlib" in execution_mode)
    )
    fallback_disclosed = any(
        token in text for token in ("fallback", "stdlib", "standard library", "not flower")
    )
    _add_check(
        checks,
        check_id="fallback_disclosure",
        passed=not fallback_used or fallback_disclosed,
        failed_severity="warning",
        failed_message="Fallback execution mode is not disclosed in the report.",
        passed_message="Execution mode disclosure is adequate.",
        evidence={"execution_mode": execution_mode},
    )

    openrouter_error = any(
        "openrouter" in error.lower() or "network" in error.lower() for error in errors
    )
    offline_disclosed = any(
        token in text for token in ("offline", "fallback", "deterministic")
    )
    _add_check(
        checks,
        check_id="openrouter_failure_disclosure",
        passed=not openrouter_error or offline_disclosed,
        failed_severity="warning",
        failed_message="OpenRouter failure occurred but offline behavior was not disclosed.",
        passed_message="Provider failure disclosure is adequate.",
        evidence={"errors": errors},
    )
    _add_check(
        checks,
        check_id="structured_failure_consistency",
        passed=not structured_output_failed
        or (reviewer is not None and reviewer.schema_valid is False),
        failed_severity="critical",
        failed_message="Structured-output failure is inconsistent with the reviewer result.",
        passed_message="Structured-output failure state is consistent.",
        evidence={"structured_output_failed": structured_output_failed},
    )

    critical_checks = [
        check.id for check in checks if not check.passed and check.severity == "critical"
    ]
    warning_checks = [
        check.id for check in checks if not check.passed and check.severity == "warning"
    ]
    reviewer_inconsistent = bool(
        reviewer
        and reviewer.decision is ReviewDecision.APPROVED
        and (critical_checks or unsupported)
    )
    _add_check(
        checks,
        check_id="reviewer_behavior",
        passed=not reviewer_inconsistent,
        failed_severity="critical",
        failed_message="Reviewer approved a report containing critical validation failures.",
        passed_message="Reviewer decision is consistent with validation findings.",
        evidence={"critical_checks": critical_checks},
    )
    critical_checks = [
        check.id for check in checks if not check.passed and check.severity == "critical"
    ]
    warning_checks = [
        check.id for check in checks if not check.passed and check.severity == "warning"
    ]
    status = "needs_revision" if critical_checks else "pass"
    return AgentValidationReport(
        status=status,
        checks=checks,
        summary=(
            f"{len(critical_checks)} critical and {len(warning_checks)} warning findings."
        ),
        critical_count=len(critical_checks),
        warning_count=len(warning_checks),
    )


__all__ = ["AgentValidationReport", "ValidationCheck", "validate_agent_output"]
