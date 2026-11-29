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


from datetime import datetime, timezone
from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.config import get_settings
from backend.app.data import FEATURE_NAMES, TARGET_COLUMN, load_dataset_rows
from backend.app.db.models import DatasetRecord
from backend.app.research.datasets import _partition, _split_rows
from backend.app.utils.enums import PartitionStrategy


@router.get("/{dataset_id}/partitions")
def get_dataset_partitions(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    dataset = db.get(DatasetRecord, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")

    settings = get_settings()
    rows = load_dataset_rows(settings.datasets_dir)
    train, test = _split_rows(rows, test_size=0.2, seed=settings.seed)
    clients_map = _partition(
        train,
        PartitionStrategy.NON_IID,
        seed=settings.seed,
        feature_names=FEATURE_NAMES,
    )

    clients = []
    for client_id, client_rows in clients_map.items():
        pos = sum(1 for r in client_rows if int(r[TARGET_COLUMN]) == 1)
        neg = len(client_rows) - pos
        clients.append(
            {
                "client_id": client_id.value,
                "name": client_id.value.replace("_", " ").title(),
                "samples": len(client_rows),
                "class_distribution": {"0": neg, "1": pos},
                "feature_summary": {},
                "partition_strategy": PartitionStrategy.NON_IID.value,
            }
        )

    return {
        "strategy": PartitionStrategy.NON_IID.value,
        "seed": settings.seed,
        "test_size": 0.2,
        "held_out_samples": len(test),
        "clients": clients,
        "algorithm": "dirichlet-rate-skewed-stratified",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
