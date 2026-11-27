from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db
from backend.app.schemas.prediction import PredictionRecord, PredictionRequest, PredictionResponse
from backend.app.services.predictions import get_prediction, predict

router = APIRouter()


@router.post("", response_model=PredictionResponse)
def predict_route(payload: PredictionRequest, db: Session = Depends(get_db)) -> PredictionResponse:
    return predict(db, payload)


@router.get("/{prediction_id}", response_model=PredictionRecord)
def get_prediction_route(prediction_id: str, db: Session = Depends(get_db)) -> PredictionRecord:
    return get_prediction(db, prediction_id)
