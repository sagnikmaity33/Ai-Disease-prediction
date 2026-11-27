from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.agent import AgentAnalysisRequest, AgentAnalysisResponse
from backend.app.services.reports import analyze_experiment

router = APIRouter()


@router.post("/analyze", response_model=AgentAnalysisResponse)
def analyze_route(
    payload: AgentAnalysisRequest, db: Session = Depends(get_db)
) -> AgentAnalysisResponse:
    return analyze_experiment(db, payload)
