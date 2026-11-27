from backend.app.agents import AgentReports, AgentWorkflow
from backend.app.schemas.agent import AgentAnalysisRequest
from backend.app.utils.enums import WorkflowStatus


def _reports(f1: float = 0.82) -> AgentReports:
    return AgentReports(
        dataset_quality_report={
            "row_count": 3000,
            "schema_valid": True,
            "duplicates": 0,
            "missing_values_total": 0,
            "invalid_values_total": 0,
        },
        experiment_results={"metrics": {"accuracy": 0.84, "f1": f1}},
        client_metrics=[
            {"client_id": "hospital_a", "samples": 1000, "loss": 0.31, "metrics": {"f1": f1}},
            {"client_id": "hospital_b", "samples": 1000, "loss": 0.33, "metrics": {"f1": f1}},
        ],
    )


def test_workflow_completes_without_llm():
    response = AgentWorkflow().run(
        AgentAnalysisRequest(experiment_id="exp_test", max_retries=0), _reports()
    )
    assert response.status == WorkflowStatus.COMPLETED
    assert response.decision_support_report is not None
    assert response.decision_support_report.experimental is True
    assert response.decision_support_report.human_review_required is True
    assert response.reviewer_result is not None
    assert response.reviewer_result.schema_valid is True
    assert response.errors == []


def test_workflow_flags_low_f1_for_revision():
    response = AgentWorkflow().run(
        AgentAnalysisRequest(experiment_id="exp_low", max_retries=0), _reports(f1=0.42)
    )
    assert response.status == WorkflowStatus.REJECTED
    assert response.reviewer_result is not None
    assert response.reviewer_result.decision.value == "needs_revision"


def test_workflow_retries_then_rejects_low_f1():
    response = AgentWorkflow().run(
        AgentAnalysisRequest(experiment_id="exp_retry", max_retries=2), _reports(f1=0.42)
    )
    assert response.status == WorkflowStatus.REJECTED
    assert response.errors == ["Reviewer requested revision", "Reviewer requested revision"]
