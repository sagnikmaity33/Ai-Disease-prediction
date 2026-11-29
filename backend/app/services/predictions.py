import hashlib
import json

from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.data import (
    FEATURE_NAMES,
    ensure_dataset_artifacts,
    feature_matrix,
    load_dataset_rows,
)
from backend.app.db.models import PredictionRecord
from backend.app.ml import BaselineModel, train_baseline
from backend.app.schemas.prediction import (
    PredictionExplanation,
    PredictionRequest,
    PredictionResponse,
)
from backend.app.schemas.prediction import (
    PredictionRecord as PredictionRecordSchema,
)
from backend.app.utils.enums import ReportType
from backend.app.utils.exceptions import InputValidationError, NotFoundError
from backend.app.utils.ids import new_id

MODEL_ID = "fedmed-central-logreg"
_model_cache: dict[str, BaselineModel] = {}


def predict(
    db: Session, request: PredictionRequest, settings: Settings | None = None
) -> PredictionResponse:
    settings = settings or get_settings()
    ensure_dataset_artifacts(settings.datasets_dir, seed=settings.seed)
    model = _get_model(settings)
    vector = _feature_vector(request.features)
    probability = float(model.predict_proba([vector])[0])
    predicted_class = int(probability >= 0.5)
    prediction_id = new_id("pred")
    db.add(
        PredictionRecord(
            id=prediction_id,
            model_id=MODEL_ID,
            model_version=settings.version,
            input_hash=_input_hash(request.features),
            risk_probability=probability,
            predicted_class=predicted_class,
        )
    )
    db.commit()
    return PredictionResponse(
        prediction_id=prediction_id,
        model_version=settings.version,
        risk_probability=probability,
        predicted_class=predicted_class,
        predicted_label="positive" if predicted_class else "negative",
        explanation=_explanation(model, vector),
        limitations=[
            "Experimental prototype on synthetic data.",
            "Not validated for clinical use.",
            "No causal claims are made.",
        ],
        decision_support_report=None,
    )


def list_predictions(db: Session) -> list[PredictionRecordSchema]:
    records = db.query(PredictionRecord).order_by(PredictionRecord.created_at.desc()).all()
    return [_to_prediction_record(record) for record in records]


def get_prediction(db: Session, prediction_id: str) -> PredictionRecordSchema:
    record = db.get(PredictionRecord, prediction_id)
    if record is None:
        raise NotFoundError(f"Unknown prediction: {prediction_id}")
    return _to_prediction_record(record)


def _to_prediction_record(record: PredictionRecord) -> PredictionRecordSchema:
    return PredictionRecordSchema(
        id=record.id,
        model_id=record.model_id,
        model_version=record.model_version,
        input_hash=record.input_hash,
        risk_probability=record.risk_probability,
        predicted_class=record.predicted_class,
        created_at=record.created_at,
    )


def _get_model(settings: Settings) -> BaselineModel:
    key = f"{settings.datasets_dir}:{settings.seed}"
    if key not in _model_cache:
        rows = load_dataset_rows(settings.datasets_dir)
        features, labels = feature_matrix(rows)
        _model_cache[key] = train_baseline(
            "logistic_regression", features, labels, list(FEATURE_NAMES), seed=settings.seed
        )
    return _model_cache[key]


def _feature_vector(features: dict[str, float]) -> list[float]:
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise InputValidationError(f"Missing required features: {', '.join(missing)}")
    return [float(features[name]) for name in FEATURE_NAMES]


def _input_hash(features: dict[str, float]) -> str:
    payload = json.dumps(features, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _explanation(model: BaselineModel, vector: list[float]) -> PredictionExplanation:
    weights = getattr(model, "weights_", None)
    if not isinstance(weights, list) or len(weights) != len(vector):
        return PredictionExplanation(
            method="unavailable",
            contributions=[],
            limitations=["This model type does not expose linear coefficients."],
        )
    return PredictionExplanation(
        method="linear_coefficient_contribution",
        contributions=[
            {
                "feature": name,
                "value": value,
                "contribution": weight * value,
            }
            for name, value, weight in zip(FEATURE_NAMES, vector, weights, strict=True)
        ],
        limitations=["Associative contribution only; no causal interpretation."],
    )


__all__ = ["ReportType", "get_prediction", "list_predictions", "predict"]
