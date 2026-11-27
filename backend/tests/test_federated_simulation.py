"""Tests for deterministic FedAvg simulation, metrics, persistence and isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.data import (
    ROW_ID_COLUMN,
    generate_dataset_artifacts,
    load_partition_artifacts,
)
from backend.app.federated import (
    parameters_hash,
    run_federated_experiment,
)
from backend.app.federated.persistence import load_federated_result
from backend.app.schemas.training import TrainingConfiguration
from backend.app.utils.enums import ClientId, PartitionStrategy


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("federated_data")
    return generate_dataset_artifacts(root, seed=11, row_count=240, test_size=0.2).root


@pytest.fixture
def configuration() -> TrainingConfiguration:
    return TrainingConfiguration(
        num_clients=3,
        rounds=2,
        local_epochs=1,
        batch_size=32,
        learning_rate=0.05,
        seed=11,
        partition_strategy=PartitionStrategy.IID,
        hidden_dims=[4],
        dropout=0.0,
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        artifacts_dir=tmp_path / "artifacts",
    )


def test_fedavg_run_records_rounds_metrics_and_holdout_evaluation(
    dataset_dir: Path,
    tmp_path: Path,
    configuration: TrainingConfiguration,
):
    result = run_federated_experiment(
        experiment_name="iid_fedavg",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="stdlib",
        use_mlflow=False,
    )
    partition = load_partition_artifacts(dataset_dir, PartitionStrategy.IID)

    assert result.backend == "stdlib"
    assert [round_metrics.round_number for round_metrics in result.rounds] == [1, 2]
    assert result.configuration == configuration
    assert result.partition_strategy is PartitionStrategy.IID
    assert result.global_evaluation.population == "holdout"
    assert result.global_evaluation.metrics.support == len(partition.test)
    assert sum(result.client_samples.values()) == sum(
        len(partition.train[client_id]) for client_id in ClientId
    )

    for round_metrics in result.rounds:
        assert round_metrics.global_loss is not None
        assert round_metrics.global_metrics is not None
        assert round_metrics.global_metrics.support == len(partition.test)
        assert [metrics.client_id for metrics in round_metrics.client_metrics] == list(ClientId)
        assert all(
            metrics.round_number == round_metrics.round_number
            for metrics in round_metrics.client_metrics
        )
        assert all(metrics.samples > 0 for metrics in round_metrics.client_metrics)
        assert round_metrics.aggregated_parameters_hash is not None

    assert result.rounds[-1].aggregated_parameters_hash == parameters_hash(result.final_parameters)
    assert len(result.final_parameters) == result.model_state["parameters"]

    serialized = result.model_dump(mode="json")
    assert ROW_ID_COLUMN not in serialized


def test_federated_artifact_and_tracking_records_rounds(
    dataset_dir: Path,
    tmp_path: Path,
    configuration: TrainingConfiguration,
):
    result = run_federated_experiment(
        experiment_name="tracked_fedavg",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="stdlib",
        use_mlflow=False,
    )

    loaded = load_federated_result(result.artifact_path)
    assert loaded == result

    assert result.tracking_path is not None
    tracking_record = json.loads(Path(result.tracking_path).read_text(encoding="utf-8"))
    assert tracking_record["params"]["rounds"] == "2"
    assert tracking_record["params"]["partition_strategy"] == "iid"
    assert tracking_record["metrics"]["round_1.global.accuracy"] >= 0.0
    assert tracking_record["metrics"]["round_2.hospital_a.loss"] >= 0.0
    assert result.artifact_path in tracking_record["artifacts"]


def test_repeated_fedavg_runs_are_deterministic(
    dataset_dir: Path,
    tmp_path: Path,
    configuration: TrainingConfiguration,
):
    first = run_federated_experiment(
        experiment_name="repeat_a",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="stdlib",
        use_mlflow=False,
    )
    second = run_federated_experiment(
        experiment_name="repeat_b",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="stdlib",
        use_mlflow=False,
    )

    assert [item.model_dump(mode="json") for item in first.rounds] == [
        item.model_dump(mode="json") for item in second.rounds
    ]
    assert first.final_parameters == second.final_parameters
    assert first.global_evaluation.metrics == second.global_evaluation.metrics
    assert first.tracking_run_id != second.tracking_run_id


def test_auto_backend_falls_back_when_flower_is_unavailable(
    dataset_dir: Path,
    tmp_path: Path,
):
    configuration = TrainingConfiguration(
        rounds=1,
        local_epochs=1,
        hidden_dims=[4],
        dropout=0.0,
        seed=11,
    )
    result = run_federated_experiment(
        experiment_name="auto_fedavg",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="auto",
        use_mlflow=False,
    )
    if result.backend == "flower":
        assert result.fallback_reason is None
    else:
        assert result.backend == "stdlib"
        assert result.fallback_reason


def test_non_iid_configuration_loads_non_iid_partition(
    dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    configuration = TrainingConfiguration(
        rounds=1,
        local_epochs=1,
        hidden_dims=[4],
        dropout=0.0,
        partition_strategy=PartitionStrategy.NON_IID,
        seed=11,
    )
    observed: list[PartitionStrategy | str] = []
    from backend.app.federated import simulation

    original = simulation.load_partition_artifacts

    def recording_loader(datasets_dir, strategy=PartitionStrategy.IID):
        observed.append(strategy)
        return original(datasets_dir, strategy)

    monkeypatch.setattr(simulation, "load_partition_artifacts", recording_loader)

    result = run_federated_experiment(
        experiment_name="non_iid_fedavg",
        datasets_dir=dataset_dir,
        configuration=configuration,
        settings=_settings(tmp_path),
        backend="stdlib",
        use_mlflow=False,
    )
    partition = load_partition_artifacts(dataset_dir, PartitionStrategy.NON_IID)

    assert observed == [PartitionStrategy.NON_IID]
    assert result.partition_strategy is PartitionStrategy.NON_IID
    assert result.client_samples == {
        client_id.value: len(partition.train[client_id]) for client_id in ClientId
    }


def test_federated_simulation_requires_three_hospitals(
    dataset_dir: Path,
    tmp_path: Path,
):
    configuration = TrainingConfiguration(num_clients=2, rounds=1, hidden_dims=[4], dropout=0.0)
    with pytest.raises(ValueError, match="exactly 3 hospital clients"):
        run_federated_experiment(
            experiment_name="invalid_clients",
            datasets_dir=dataset_dir,
            configuration=configuration,
            settings=_settings(tmp_path),
            backend="stdlib",
            use_mlflow=False,
        )
