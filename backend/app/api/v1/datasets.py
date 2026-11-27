from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.dataset import DataQualityReport, DatasetMetadata
from backend.app.services.experiments import ensure_dataset, get_quality_report, list_datasets

router = APIRouter()


@router.get("", response_model=list[DatasetMetadata])
def list_datasets_route(db: Session = Depends(get_db)) -> list[DatasetMetadata]:
    ensure_dataset(db)
    return list_datasets(db)


@router.post("/generate", response_model=DatasetMetadata)
def generate_dataset_route(db: Session = Depends(get_db)) -> DatasetMetadata:
    metadata, _quality = ensure_dataset(db)
    return metadata


@router.get("/{dataset_id}/quality", response_model=DataQualityReport)
def dataset_quality_route(dataset_id: str, db: Session = Depends(get_db)) -> DataQualityReport:
    return get_quality_report(db, dataset_id)
