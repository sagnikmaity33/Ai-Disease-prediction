"""Deterministic FedAvg simulation with three simulated hospitals and local tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from backend.app.config import Settings, get_settings
from backend.app.data import DEFAULT_DATASETS_DIR, FEATURE_NAMES, load_partition_artifacts
from backend.app.federated.aggregation import fedavg, parameters_hash
from backend.app.federated.client import FederatedClient, LocalDataset
from backend.app.federated.evaluation import HoldoutEvaluator
from backend.app.federated.flower import (
    FlowerExperiment,
    flower_support,
    run_flower_simulation,
)
from backend.app.federated.model import FederatedModel, FixedFeatureScaler
from backend.app.federated.persistence import (
    persist_federated_result,
    resolve_federated_artifact_path,
)
from backend.app.federated.result import FederatedExperimentResult
from backend.app.ml.metrics import evaluate_model, flatten_metrics
from backend.app.ml.tracking import MLflowTracker, TrackingRun
from backend.app.schemas.training import RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import ClientId, ModelRole

SimulationBackend = Literal["auto", "flower", "stdlib"]


def _require_three_clients(configuration: TrainingConfiguration) -> None:
    if configuration.num_clients != len(ClientId):
        raise ValueError(
            f"federated simulation requires exactly {len(ClientId)} hospital clients; "
            f"got {configuration.num_clients}"
        )


def _build_clients(
    datasets_dir: str | Path,
    configuration: TrainingConfiguration,
    scaler: FixedFeatureScaler,
) -> tuple[dict[ClientId, FederatedClient], HoldoutEvaluator]:
    """Load one partition per hospital and keep the holdout set at the coordinator."""
    partition = load_partition_artifacts(datasets_dir, configuration.partition_strategy)
    clients: dict[ClientId, FederatedClient] = {}
    for client_id in ClientId:
        dataset = LocalDataset.from_rows(client_id, partition.train[client_id], scaler)
        clients[client_id] = FederatedClient(
            client_id=client_id,
            dataset=dataset,
            configuration=configuration,
            feature_names=list(FEATURE_NAMES),
        )
    holdout_features = scaler.transform_rows(partition.test)
    holdout_labels = [int(row["target"]) for row in partition.test]
    evaluator = HoldoutEvaluator(
        features=holdout_features,
        labels=holdout_labels,
        configuration=configuration,
        feature_names=list(FEATURE_NAMES),
    )
    return clients, evaluator


def _run_stdlib(
    clients: dict[ClientId, FederatedClient],
    evaluator: HoldoutEvaluator,
    initial_parameters: list[float],
    configuration: TrainingConfiguration,
) -> tuple[list[RoundMetrics], list[float]]:
    """Federated averaging without any optional dependency or framework process."""
    parameters = list(initial_parameters)
    rounds: list[RoundMetrics] = []
    for round_number in range(1, configuration.rounds + 1):
        updates: list[tuple[int, list[float]]] = []
        client_metrics = []
        for client_id in ClientId:
            outcome = clients[client_id].fit(parameters, round_number=round_number)
            updates.append((outcome.metrics.samples, outcome.parameters))
            client_metrics.append(outcome.metrics)
        parameters = fedavg(updates)
        loss, global_metrics = evaluator.evaluate(parameters)
        rounds.append(
            RoundMetrics(
                round_number=round_number,
                global_loss=loss,
                global_metrics=global_metrics,
                client_metrics=client_metrics,
                aggregated_parameters_hash=parameters_hash(parameters),
            )
        )
    return rounds, parameters


def _log_rounds(tracker: MLflowTracker, run: TrackingRun, rounds: list[RoundMetrics]) -> None:
    for round_metrics in rounds:
        prefix = f"round_{round_metrics.round_number}"
        values: dict[str, float] = {}
        if round_metrics.global_loss is not None:
            values[f"{prefix}.global_loss"] = round_metrics.global_loss
        if round_metrics.global_metrics is not None:
            for name, value in flatten_metrics(round_metrics.global_metrics).items():
                values[f"{prefix}.global.{name}"] = value
        for metrics in round_metrics.client_metrics:
            client_prefix = f"{prefix}.{metrics.client_id.value}"
            values[f"{client_prefix}.loss"] = metrics.loss
            for name, value in flatten_metrics(metrics.metrics).items():
                values[f"{client_prefix}.{name}"] = value
        tracker.log_metrics(run, values)


def run_federated_experiment(
    *,
    experiment_name: str,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
    configuration: TrainingConfiguration | None = None,
    settings: Settings | None = None,
    backend: SimulationBackend = "auto",
    use_mlflow: bool | None = None,
    artifacts_dir: str | Path | None = None,
) -> FederatedExperimentResult:
    """Train Hospital A/B/C clients with FedAvg and persist a deterministic report."""
    config = configuration or TrainingConfiguration()
    _require_three_clients(config)

    scaler = FixedFeatureScaler()
    clients, evaluator = _build_clients(datasets_dir, config, scaler)
    global_model = FederatedModel.initialize(
        n_features=scaler.width,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        seed=config.seed,
        feature_names=FEATURE_NAMES,
    )
    initial_parameters = global_model.to_vector()

    tracker = MLflowTracker(settings, use_mlflow=use_mlflow)
    tracking_run = tracker.start_run(
        experiment_name, run_name=f"fedavg_{config.partition_strategy.value}"
    )
    tracker.log_params(
        tracking_run,
        {
            "experiment_name": experiment_name,
            "backend": backend,
            "num_clients": config.num_clients,
            "rounds": config.rounds,
            "local_epochs": config.local_epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "seed": config.seed,
            "partition_strategy": config.partition_strategy.value,
            "hidden_dims": list(config.hidden_dims),
            "dropout": config.dropout,
            "feature_count": scaler.width,
            "holdout_samples": len(evaluator.labels),
        },
    )

    flower_experiment = FlowerExperiment(
        configuration=config,
        clients=clients,
        evaluator=evaluator,
        initial_parameters=initial_parameters,
    )
    backend_used: Literal["flower", "stdlib"] = "stdlib"
    flower_version: str | None = None
    fallback_reason: str | None = None

    if backend == "flower":
        flower_result = run_flower_simulation(flower_experiment)
        rounds, final_parameters = flower_result.rounds, flower_result.final_parameters
        backend_used = "flower"
        flower_version = flower_result.flower_version
    elif backend == "auto":
        support = flower_support()
        if support.available:
            try:
                flower_result = run_flower_simulation(flower_experiment)
            except Exception as exc:
                fallback_reason = f"Flower simulation failed: {type(exc).__name__}: {exc}"
                rounds, final_parameters = _run_stdlib(
                    clients, evaluator, initial_parameters, config
                )
            else:
                rounds, final_parameters = flower_result.rounds, flower_result.final_parameters
                backend_used = "flower"
                flower_version = flower_result.flower_version
        else:
            fallback_reason = support.reason or "Flower 1.x is unavailable"
            rounds, final_parameters = _run_stdlib(clients, evaluator, initial_parameters, config)
    else:
        rounds, final_parameters = _run_stdlib(clients, evaluator, initial_parameters, config)

    if len(rounds) != config.rounds:
        raise RuntimeError(f"expected {config.rounds} recorded rounds, got {len(rounds)}")
    for round_index, round_metrics in enumerate(rounds, start=1):
        if round_metrics.round_number != round_index or len(round_metrics.client_metrics) != len(
            ClientId
        ):
            raise RuntimeError("federated round records are incomplete")
    _log_rounds(tracker, tracking_run, rounds)

    final_model = FederatedModel.from_vector(
        final_parameters,
        n_features=scaler.width,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        seed=config.seed,
        feature_names=FEATURE_NAMES,
    )
    global_evaluation = evaluate_model(
        final_model,
        evaluator.features,
        evaluator.labels,
        model_id=f"federated_{experiment_name}",
        model_version="1.0.0",
        role=ModelRole.FEDERATED_GLOBAL,
        population="holdout",
    )
    final_metrics = flatten_metrics(global_evaluation.metrics)
    tracker.log_metrics(
        tracking_run,
        {f"final.{name}": value for name, value in final_metrics.items()},
    )

    artifact_path = resolve_federated_artifact_path(
        experiment_name, tracking_run.run_id, artifacts_dir, settings or get_settings()
    )
    result = FederatedExperimentResult(
        experiment_name=experiment_name,
        configuration=config,
        backend=backend_used,
        partition_strategy=config.partition_strategy,
        rounds=rounds,
        final_parameters=final_parameters,
        model_state=final_model.state_dict(),
        feature_names=list(FEATURE_NAMES),
        client_samples={
            client_id.value: clients[client_id].dataset.samples for client_id in ClientId
        },
        global_evaluation=global_evaluation,
        tracking_run_id=tracking_run.run_id,
        tracking_path=None,
        artifact_path=str(artifact_path),
        flower_version=flower_version,
        fallback_reason=fallback_reason,
    )
    persisted_path = persist_federated_result(result, artifacts_dir, settings)
    tracker.log_artifact(tracking_run, persisted_path)
    tracking_path = tracker.finish_run(tracking_run)
    final_result = result.model_copy(
        update={"tracking_path": str(tracking_path) if tracking_path else None}
    )
    persist_federated_result(final_result, artifacts_dir, settings)
    return final_result


__all__ = ["SimulationBackend", "run_federated_experiment"]
