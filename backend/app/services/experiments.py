from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.data import ensure_dataset_artifacts, load_dataset_metadata, load_quality_report
from backend.app.db.models import DatasetRecord, ExperimentRecord
from backend.app.federated import run_federated_experiment
from backend.app.schemas.dataset import DataQualityReport, DatasetMetadata
from backend.app.schemas.experiment import Experiment, ExperimentCreate, ExperimentMetrics
from backend.app.schemas.model import Metrics, ModelEvaluation
from backend.app.schemas.training import ClientMetrics, RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import ExperimentStatus, PartitionStrategy
from backend.app.utils.exceptions import NotFoundError, TrainingError
from backend.app.utils.ids import new_id
from backend.app.utils.timestamps import utc_now


def ensure_dataset(
    db: Session, settings: Settings | None = None
) -> tuple[DatasetMetadata, DataQualityReport]:
    settings = settings or get_settings()
    ensure_dataset_artifacts(settings.datasets_dir, seed=settings.seed)
    metadata = load_dataset_metadata(settings.datasets_dir)
    quality = load_quality_report(settings.datasets_dir)
    if db.get(DatasetRecord, metadata.id) is None:
        db.add(
            DatasetRecord(
                id=metadata.id,
                name=metadata.name,
                row_count=metadata.row_count,
                schema_hash=metadata.schema_hash,
                metadata_json=metadata.model_dump(mode="json"),
                quality_json=quality.model_dump(mode="json"),
            )
        )
        db.commit()
    return metadata, quality


def list_datasets(db: Session) -> list[DatasetMetadata]:
    return [
        DatasetMetadata.model_validate(record.metadata_json)
        for record in db.query(DatasetRecord).all()
    ]


def get_quality_report(db: Session, dataset_id: str) -> DataQualityReport:
    record = db.get(DatasetRecord, dataset_id)
    if record is None:
        raise NotFoundError(f"Unknown dataset: {dataset_id}")
    return DataQualityReport.model_validate(record.quality_json)


def create_experiment(db: Session, payload: ExperimentCreate) -> Experiment:
    if db.get(DatasetRecord, payload.dataset_id) is None:
        ensure_dataset(db)
        if db.get(DatasetRecord, payload.dataset_id) is None:
            raise NotFoundError(f"Unknown dataset: {payload.dataset_id}")
    record = ExperimentRecord(
        id=new_id("exp"),
        name=payload.name,
        dataset_id=payload.dataset_id,
        description=payload.description,
        status=ExperimentStatus.PENDING.value,
        partition_strategy=payload.partition_strategy.value,
        configuration_json=payload.configuration.model_dump(mode="json"),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _to_experiment(record)


def run_experiment(db: Session, experiment_id: str, settings: Settings | None = None) -> Experiment:
    settings = settings or get_settings()
    record = db.get(ExperimentRecord, experiment_id)
    if record is None:
        raise NotFoundError(f"Unknown experiment: {experiment_id}")
    configuration = TrainingConfiguration.model_validate(record.configuration_json)
    configuration.partition_strategy = PartitionStrategy(record.partition_strategy)
    try:
        result = run_federated_experiment(
            experiment_name=record.name,
            datasets_dir=settings.datasets_dir,
            configuration=configuration,
            settings=settings,
        )
        record.status = ExperimentStatus.COMPLETED.value
        record.global_metrics_json = result.global_evaluation.metrics.model_dump(mode="json")
        record.client_metrics_json = [
            client.model_dump(mode="json")
            for round_metrics in result.rounds
            for client in round_metrics.client_metrics
        ]
        record.round_history_json = [
            round_metrics.model_dump(mode="json") for round_metrics in result.rounds
        ]
        record.comparisons_json = [result.global_evaluation.model_dump(mode="json")]
        record.mlflow_run_id = result.tracking_run_id
        record.artifact_path = result.artifact_path
        record.error = None
        record.completed_at = utc_now()
    except Exception as exc:
        record.status = ExperimentStatus.FAILED.value
        record.error = str(exc)
        db.commit()
        raise TrainingError(str(exc)) from exc
    db.commit()
    db.refresh(record)
    return _to_experiment(record)


def list_experiments(db: Session) -> list[Experiment]:
    return [_to_experiment(record) for record in db.query(ExperimentRecord).all()]


def get_experiment(db: Session, experiment_id: str) -> Experiment:
    record = db.get(ExperimentRecord, experiment_id)
    if record is None:
        raise NotFoundError(f"Unknown experiment: {experiment_id}")
    return _to_experiment(record)


def get_experiment_metrics(db: Session, experiment_id: str) -> ExperimentMetrics:
    experiment = get_experiment(db, experiment_id)
    return ExperimentMetrics(
        experiment_id=experiment.id,
        global_metrics=experiment.global_metrics,
        client_metrics=experiment.client_metrics,
        round_history=experiment.round_history,
        comparisons=[
            ModelEvaluation.model_validate(value) for value in _comparisons(db, experiment_id)
        ],
    )


def _comparisons(db: Session, experiment_id: str) -> list[dict[str, object]]:
    record = db.get(ExperimentRecord, experiment_id)
    return [] if record is None else list(record.comparisons_json)


def _to_experiment(record: ExperimentRecord) -> Experiment:
    return Experiment(
        id=record.id,
        name=record.name,
        dataset_id=record.dataset_id,
        description=record.description,
        status=ExperimentStatus(record.status),
        partition_strategy=PartitionStrategy(record.partition_strategy),
        configuration=TrainingConfiguration.model_validate(record.configuration_json),
        global_metrics=(
            Metrics.model_validate(record.global_metrics_json)
            if record.global_metrics_json
            else None
        ),
        client_metrics=[
            ClientMetrics.model_validate(value) for value in record.client_metrics_json
        ],
        round_history=[RoundMetrics.model_validate(value) for value in record.round_history_json],
        mlflow_run_id=record.mlflow_run_id,
        error=record.error,
        created_at=record.created_at,
        completed_at=record.completed_at,
    )
