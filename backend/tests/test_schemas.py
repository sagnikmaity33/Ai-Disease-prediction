import pytest
from pydantic import ValidationError

from backend.app.schemas import HealthResponse, Metrics, TrainingConfiguration
from backend.app.utils.enums import PartitionStrategy


def test_training_configuration_defaults_follow_spec():
    config = TrainingConfiguration()
    assert config.num_clients == 3
    assert config.rounds == 5
    assert config.local_epochs == 2
    assert config.batch_size == 32
    assert config.learning_rate == 0.001
    assert config.partition_strategy == PartitionStrategy.IID


def test_metrics_allow_undefined_values_with_reason():
    metrics = Metrics(undefined_reason="only one class present")
    assert metrics.accuracy is None
    assert metrics.undefined_reason == "only one class present"


def test_health_response_rejects_extra_fields():
    payload = {
        "status": "ok",
        "app_name": "FedMed-AI",
        "version": "0.1.0",
        "timestamp": "2026-01-01T00:00:00Z",
        "database": "ok",
        "unexpected": True,
    }
    with pytest.raises(ValidationError):
        HealthResponse.model_validate(payload)
