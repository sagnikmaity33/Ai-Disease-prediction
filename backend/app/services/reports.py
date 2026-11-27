from sqlalchemy.orm import Session

from backend.app.agents import AgentReports, AgentWorkflow
from backend.app.config import Settings, get_settings
from backend.app.db.models import DatasetRecord, ReportRecord
from backend.app.schemas.agent import AgentAnalysisRequest, AgentAnalysisResponse
from backend.app.schemas.report import ReportRecord as ReportRecordSchema
from backend.app.services.experiments import get_experiment
from backend.app.utils.enums import ReportType
from backend.app.utils.exceptions import NotFoundError
from backend.app.utils.ids import new_id


def analyze_experiment(
    db: Session, request: AgentAnalysisRequest, settings: Settings | None = None
) -> AgentAnalysisResponse:
    experiment = get_experiment(db, request.experiment_id)
    dataset = db.get(DatasetRecord, experiment.dataset_id)
    reports = AgentReports(
        dataset_quality_report=dataset.quality_json if dataset else None,
        experiment_results={
            "metrics": (
                experiment.global_metrics.model_dump(mode="json")
                if experiment.global_metrics
                else {}
            )
        },
        client_metrics=[client.model_dump(mode="json") for client in experiment.client_metrics],
    )
    response = AgentWorkflow(settings or get_settings()).run(request, reports)
    db.add(
        ReportRecord(
            id=new_id("rpt"),
            experiment_id=request.experiment_id,
            report_type=ReportType.AGENT_ANALYSIS.value,
            content_json=response.model_dump(mode="json"),
        )
    )
    db.commit()
    return response


def list_reports(db: Session, experiment_id: str | None = None) -> list[ReportRecordSchema]:
    query = db.query(ReportRecord)
    if experiment_id is not None:
        query = query.filter(ReportRecord.experiment_id == experiment_id)
    return [
        ReportRecordSchema(
            id=record.id,
            experiment_id=record.experiment_id,
            report_type=ReportType(record.report_type),
            content=record.content_json,
            created_at=record.created_at,
        )
        for record in query.all()
    ]


def get_report(db: Session, report_id: str) -> ReportRecordSchema:
    record = db.get(ReportRecord, report_id)
    if record is None:
        raise NotFoundError(f"Unknown report: {report_id}")
    return ReportRecordSchema(
        id=record.id,
        experiment_id=record.experiment_id,
        report_type=ReportType(record.report_type),
        content=record.content_json,
        created_at=record.created_at,
    )


__all__ = ["analyze_experiment", "get_report", "list_reports"]
