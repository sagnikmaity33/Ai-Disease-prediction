from dataclasses import dataclass, field

from backend.app.agents.graph import LANGGRAPH_AVAILABLE, execute_graph
from backend.app.agents.llm import OpenRouterClient
from backend.app.config import Settings, get_settings
from backend.app.schemas.agent import (
    AgentAnalysisRequest,
    AgentAnalysisResponse,
    WorkflowStateSchema,
)
from backend.app.utils.enums import ReviewDecision, WorkflowStatus
from backend.app.utils.ids import new_id
from backend.app.utils.timestamps import utc_now


@dataclass(slots=True)
class AgentReports:
    dataset_quality_report: dict[str, object] | None = None
    experiment_results: dict[str, object] | None = None
    client_metrics: list[dict[str, object]] = field(default_factory=list)


class AgentWorkflow:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = OpenRouterClient(self.settings)

    def run(self, request: AgentAnalysisRequest, reports: AgentReports) -> AgentAnalysisResponse:
        state = WorkflowStateSchema(
            experiment_id=request.experiment_id,
            workflow_status=WorkflowStatus.NOT_STARTED,
            retry_count=0,
            errors=[],
            dataset_quality_report=reports.dataset_quality_report,
            experiment_results=reports.experiment_results,
            client_metrics=reports.client_metrics,
            findings=[],
        )
        for attempt in range(request.max_retries + 1):
            state = state.model_copy(update={"findings": []})
            try:
                state = execute_graph(state, self.llm)
            except Exception as exc:
                state = state.model_copy(
                    update={
                        "errors": [*state.errors, str(exc)],
                        "workflow_status": WorkflowStatus.FAILED,
                    }
                )
                break
            reviewer = state.reviewer_result
            if (
                reviewer is not None
                and reviewer.decision == ReviewDecision.NEEDS_REVISION
                and attempt < request.max_retries
            ):
                state = state.model_copy(
                    update={
                        "workflow_status": WorkflowStatus.REVISING,
                        "retry_count": attempt + 1,
                        "errors": [*state.errors, "Reviewer requested revision"],
                    }
                )
                continue
            break
        if state.workflow_status == WorkflowStatus.REVISING:
            state = state.model_copy(update={"workflow_status": WorkflowStatus.REJECTED})
        return AgentAnalysisResponse(
            workflow_id=new_id("wf"),
            experiment_id=state.experiment_id,
            status=state.workflow_status,
            decision_support_report=state.decision_support_report,
            reviewer_result=state.reviewer_result,
            errors=state.errors,
            created_at=utc_now(),
        )

    @property
    def uses_langgraph(self) -> bool:
        return LANGGRAPH_AVAILABLE
