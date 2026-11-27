from backend.app.agents.llm import OpenRouterClient
from backend.app.schemas.agent import WorkflowStateSchema
from backend.app.schemas.common import Finding
from backend.app.schemas.report import (
    AgentReport,
    DecisionSupportReport,
    EvidenceRef,
    ResearchResult,
    ResearchSource,
    ReviewerResult,
    RiskReport,
)
from backend.app.utils.enums import ReviewDecision, Severity, WorkflowStatus
from backend.app.utils.exceptions import LLMAvailabilityError
from backend.app.utils.timestamps import utc_now


def orchestrator(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    return state.model_copy(update={"workflow_status": WorkflowStatus.RUNNING})


def data_quality_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    report = state.dataset_quality_report or {}
    rows = _as_int(report.get("row_count"))
    schema_valid = bool(report.get("schema_valid", True))
    duplicates = _as_int(report.get("duplicates"))
    missing_total = _as_int(report.get("missing_values_total"))
    invalid_total = _as_int(report.get("invalid_values_total"))
    findings: list[Finding] = []
    if not schema_valid:
        findings.append(
            Finding(
                title="Dataset schema validation failed",
                severity=Severity.CRITICAL,
                detail="The dataset does not satisfy the shared schema contract.",
                evidence={"schema_valid": schema_valid},
                recommendation="Regenerate the dataset before interpreting model results.",
            )
        )
    if duplicates:
        findings.append(
            Finding(
                title="Duplicate rows detected",
                severity=Severity.MEDIUM,
                detail=f"{duplicates} duplicate rows were found in the dataset.",
                evidence={"duplicates": duplicates},
                recommendation="Review deduplication settings in the data pipeline.",
            )
        )
    if rows and rows < 100:
        findings.append(
            Finding(
                title="Small dataset",
                severity=Severity.HIGH,
                detail=f"Only {rows} rows are available for training and evaluation.",
                evidence={"row_count": rows},
                recommendation="Treat all metrics as unstable and experimental.",
            )
        )
    summary = f"Structured quality review completed for {rows} rows; schema_valid={schema_valid}."
    if missing_total or invalid_total:
        summary += (
            f" Missing={missing_total}, invalid={invalid_total} values were reported."
        )
    return state.model_copy(
        update={
            "findings": [*state.findings, *findings],
            "dataset_quality_report": {**report, "agent_summary": summary},
        }
    )


def research_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    payload = {
        "experiment_results": state.experiment_results or {},
        "dataset_quality_summary": state.dataset_quality_report or {},
    }
    result = ResearchResult(
        query="local structured evidence review",
        sources=[
            ResearchSource(
                id="local-spec",
                title="FedMed-AI specification and methodology docs",
                path="docs/",
                content_hash="local-docs",
                summary="Local methodology documentation was used as evidence.",
                tags=["local", "methodology"],
            )
        ],
        summary="Evidence was limited to local documentation and computed experiment reports.",
        evidence_sufficient=bool(state.experiment_results),
        limitations=[
            "No external literature lookup is performed by default.",
            "No raw patient data is sent to any model provider.",
        ],
    )
    if llm is not None and llm.enabled:
        try:
            result = llm.complete(
                "research",
                "Summarize only the supplied structured reports. Never invent citations.",
                payload,
                ResearchResult,
            )
        except LLMAvailabilityError:
            pass
    return state.model_copy(update={"research_results": result.model_dump(mode="json")})


def model_analyst_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    results = state.experiment_results or {}
    metrics = results.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    accuracy = _as_float(metrics.get("accuracy"))
    f1 = _as_float(metrics.get("f1"))
    summary = (
        "Model analysis used computed metrics only. "
        f"accuracy={_fmt(accuracy)}, f1={_fmt(f1)}, clients={len(state.client_metrics)}."
    )
    findings = [
        Finding(
            title="Experimental performance baseline",
            severity=Severity.INFO,
            detail="Metrics describe a simulated local prototype, not clinical performance.",
            evidence={"accuracy": accuracy, "f1": f1},
            recommendation="Keep human review and do not use for diagnosis.",
        )
    ]
    if f1 is not None and f1 < 0.7:
        findings.append(
            Finding(
                title="Low aggregate F1",
                severity=Severity.HIGH,
                detail=f"Aggregate F1 is {f1:.3f}, below the 0.700 review threshold.",
                evidence={"f1": f1},
                recommendation="Review training configuration and client heterogeneity.",
            )
        )
    report = AgentReport(
        agent_name="Model Analyst",
        status="completed",
        summary=summary,
        findings=findings,
        evidence=[EvidenceRef(source_id="metrics", title="Computed metrics", snippet=summary)],
        recommendations=[
            "Compare centralized, local-only and federated results before drawing conclusions."
        ],
        created_at=utc_now(),
    )
    if llm is not None and llm.enabled:
        try:
            report = llm.complete(
                "analyst",
                "Interpret only the supplied structured metrics. Do not claim clinical validity.",
                {
                    "metrics": metrics,
                    "client_metrics": [m.model_dump(mode="json") for m in state.client_metrics],
                },
                AgentReport,
            )
        except LLMAvailabilityError:
            pass
    return state.model_copy(
        update={"analyst_report": report, "findings": [*state.findings, *report.findings]}
    )


def risk_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    results = state.experiment_results or {}
    metrics = results.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    f1 = _as_float(metrics.get("f1"))
    severity = Severity.HIGH if f1 is not None and f1 < 0.7 else Severity.MEDIUM
    report = RiskReport(
        summary="Risk summary generated from computed metrics and structured findings.",
        severity=severity,
        metric_summary={
            key: value for key, value in metrics.items() if isinstance(value, (int, float))
        },
        findings=state.findings,
        warnings=[
            "Experimental prototype only.",
            "Not clinically validated.",
            "No raw patient data was transmitted.",
        ],
        limitations=["Simulated hospitals and synthetic data.", "Small local evaluation set."],
    )
    if llm is not None and llm.enabled:
        try:
            report = llm.complete(
                "risk",
                "Assess risk using only supplied structured findings. Preserve all limitations.",
                {
                    "findings": [f.model_dump(mode="json") for f in state.findings],
                    "metrics": metrics,
                },
                RiskReport,
            )
        except LLMAvailabilityError:
            pass
    return state.model_copy(update={"risk_report": report.model_dump(mode="json")})


def decision_support_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    analyst = state.analyst_report
    risk = RiskReport.model_validate(state.risk_report) if state.risk_report else None
    report = DecisionSupportReport(
        summary="Decision support is limited to a non-clinical interpretation of computed results.",
        model_output_interpretation=analyst.summary if analyst else "No analyst report available.",
        limitations=[
            *(risk.limitations if risk else ["No risk report available."]),
            "Requires human review.",
        ],
        evidence=[*(analyst.evidence if analyst else [])],
        suggested_next_steps=[
            "Review dataset quality and training configuration.",
            "Compare federated results against centralized and local-only baselines.",
            "Keep this output out of clinical workflows.",
        ],
    )
    if llm is not None and llm.enabled:
        try:
            report = llm.complete(
                "decision_support",
                "Produce non-clinical decision support from supplied reports only.",
                {
                    "analyst_report": analyst.model_dump(mode="json") if analyst else {},
                    "risk_report": state.risk_report or {},
                },
                DecisionSupportReport,
            )
        except LLMAvailabilityError:
            pass
    return state.model_copy(
        update={
            "decision_support_report": report,
            "workflow_status": WorkflowStatus.AWAITING_REVIEW,
        }
    )


def reviewer_agent(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    blocking = [f for f in state.findings if f.severity in {Severity.CRITICAL, Severity.HIGH}]
    result = ReviewerResult(
        decision=ReviewDecision.NEEDS_REVISION if blocking else ReviewDecision.APPROVED,
        rationale="Review based on structured findings and schema validity.",
        findings=state.findings,
        schema_valid=True,
    )
    if llm is not None and llm.enabled:
        try:
            result = llm.complete(
                "reviewer",
                "Review only the supplied structured reports for schema validity "
                "and unsupported claims.",
                {"findings": [f.model_dump(mode="json") for f in state.findings]},
                ReviewerResult,
            )
        except LLMAvailabilityError:
            pass
    status = (
        WorkflowStatus.COMPLETED
        if result.decision == ReviewDecision.APPROVED
        else WorkflowStatus.REVISING
    )
    return state.model_copy(update={"reviewer_result": result, "workflow_status": status})


def _as_int(value: object) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _as_float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _fmt(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"
