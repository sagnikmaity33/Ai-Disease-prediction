from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.agent import AgentAnalysisRequest, AgentAnalysisResponse
from backend.app.schemas.report import ReportRecord
from backend.app.services.reports import analyze_experiment, get_report, list_reports

router = APIRouter()


@router.get("", response_model=list[ReportRecord])
def list_reports_route(
    experiment_id: str | None = None, db: Session = Depends(get_db)
) -> list[ReportRecord]:
    return list_reports(db, experiment_id)


@router.post("/analyze", response_model=AgentAnalysisResponse)
def analyze_route(
    payload: AgentAnalysisRequest, db: Session = Depends(get_db)
) -> AgentAnalysisResponse:
    return analyze_experiment(db, payload)


@router.get("/{report_id}", response_model=ReportRecord)
def get_report_route(report_id: str, db: Session = Depends(get_db)) -> ReportRecord:
    return get_report(db, report_id)
