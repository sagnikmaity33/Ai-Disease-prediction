from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.experiment import Experiment, ExperimentCreate, ExperimentMetrics
from backend.app.services.experiments import (
    create_experiment,
    get_experiment,
    get_experiment_metrics,
    list_experiments,
    run_experiment,
)

router = APIRouter()


@router.post("", response_model=Experiment, status_code=status.HTTP_201_CREATED)
def create_experiment_route(payload: ExperimentCreate, db: Session = Depends(get_db)) -> Experiment:
    return create_experiment(db, payload)


@router.get("", response_model=list[Experiment])
def list_experiments_route(db: Session = Depends(get_db)) -> list[Experiment]:
    return list_experiments(db)


@router.get("/{experiment_id}", response_model=Experiment)
def get_experiment_route(experiment_id: str, db: Session = Depends(get_db)) -> Experiment:
    return get_experiment(db, experiment_id)


@router.get("/{experiment_id}/metrics", response_model=ExperimentMetrics)
def get_metrics_route(experiment_id: str, db: Session = Depends(get_db)) -> ExperimentMetrics:
    return get_experiment_metrics(db, experiment_id)


@router.post("/{experiment_id}/run", response_model=Experiment)
def run_experiment_route(experiment_id: str, db: Session = Depends(get_db)) -> Experiment:
    return run_experiment(db, experiment_id)
