from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.monitoring import MonitoringReport
from backend.app.services.monitoring import build_monitoring_report

router = APIRouter()


@router.get("", response_model=MonitoringReport)
def monitoring_route(db: Session = Depends(get_db)) -> MonitoringReport:
    return build_monitoring_report(db)
