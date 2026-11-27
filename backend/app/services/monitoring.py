from sqlalchemy.orm import Session

from backend.app.db.models import ExperimentRecord, PredictionRecord
from backend.app.schemas.monitoring import (
    MonitoringReport,
    RetrainingRecommendation,
)
from backend.app.utils.enums import ExperimentStatus
from backend.app.utils.timestamps import utc_now


def build_monitoring_report(db: Session) -> MonitoringReport:
    experiments = db.query(ExperimentRecord).all()
    performance_history: list[dict[str, object]] = []
    client_performance: list[dict[str, object]] = []
    low_f1 = False
    for experiment in experiments:
        metrics = experiment.global_metrics_json or {}
        f1 = metrics.get("f1")
        if isinstance(f1, (int, float)) and f1 < 0.7:
            low_f1 = True
        performance_history.append(
            {
                "experiment_id": experiment.id,
                "name": experiment.name,
                "status": experiment.status,
                "metrics": metrics,
            }
        )
        for client in experiment.client_metrics_json:
            client_performance.append(
                {
                    "experiment_id": experiment.id,
                    "client_id": client.get("client_id"),
                    "metrics": client.get("metrics", {}),
                }
            )
    recommendations: list[RetrainingRecommendation] = []
    if low_f1:
        recommendations.append(
            RetrainingRecommendation(
                reason="At least one completed experiment has F1 below 0.700.",
                priority="high",
                suggested_action=(
                    "Review data quality and training configuration before retraining."
                ),
            )
        )
    prediction_count = db.query(PredictionRecord).count()
    return MonitoringReport(
        generated_at=utc_now(),
        experiment_ids=[experiment.id for experiment in experiments],
        performance_history=performance_history,
        client_performance=client_performance,
        drift=[],
        recommendations=recommendations,
        limitations=[
            "No production traffic is available for drift estimation.",
            f"Only {prediction_count} local prediction records are stored.",
            "Automatic retraining is disabled.",
        ],
    )


__all__ = ["ExperimentStatus", "build_monitoring_report"]
