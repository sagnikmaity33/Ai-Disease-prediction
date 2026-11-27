"""Reproducible E1-E6 experiment execution with explicit execution metadata."""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.federated.aggregation import fedavg, parameters_hash
from backend.app.federated.client import FederatedClient, LocalDataset
from backend.app.federated.evaluation import HoldoutEvaluator
from backend.app.federated.flower import FlowerExperiment, flower_support, run_flower_simulation
from backend.app.federated.model import FederatedModel, FixedFeatureScaler
from backend.app.ml.baselines import train_baseline
from backend.app.ml.metrics import flatten_metrics
from backend.app.ml.tracking import MLflowTracker
from backend.app.research.datasets import (
    PreparedResearchDataset,
    ResearchDataset,
    feature_matrix,
    labels,
    load_pima_csv,
    load_synthetic_research_dataset,
    prepare_research_dataset,
)
from backend.app.research.design import VALID_COMPARISONS, spec_for
from backend.app.research.schemas import (
    ExperimentId,
    ExperimentResult,
    ResearchExperimentConfig,
    ResearchRunResult,
)
from backend.app.schemas.model import Metrics
from backend.app.schemas.training import ClientMetrics, RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import ClientId, ModelType, PartitionStrategy
from backend.app.utils.timestamps import utc_now

SUMMARY_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score")


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _config_hash(config: ResearchExperimentConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _result_id(config_hash: str, experiment_id: ExperimentId, seed: int) -> str:
    payload = f"{config_hash}:{experiment_id}:{seed}"
    return f"research_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _library_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _runtime_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "fedmed_ai": _library_version("fedmed-ai"),
        "flwr": _library_version("flwr"),
        "mlflow": _library_version("mlflow"),
        "langgraph": _library_version("langgraph"),
    }


def _load_dataset(config: ResearchExperimentConfig) -> ResearchDataset:
    if config.dataset_kind == "pima":
        if not config.pima_csv:
            raise ValueError("dataset_kind='pima' requires pima_csv")
        return load_pima_csv(config.pima_csv)
    return load_synthetic_research_dataset(seed=config.seeds[0], row_count=config.row_count)


def _training_config(
    config: ResearchExperimentConfig,
    strategy: PartitionStrategy,
    *,
    local_epochs: int | None = None,
) -> TrainingConfiguration:
    return TrainingConfiguration(
        num_clients=3,
        rounds=config.rounds,
        local_epochs=config.local_epochs if local_epochs is None else local_epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        seed=config.seeds[0],
        partition_strategy=strategy,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
    )


def _scaler(prepared: PreparedResearchDataset) -> FixedFeatureScaler:
    return FixedFeatureScaler(
        names=prepared.dataset.feature_names,
        bounds=prepared.dataset.feature_bounds,
    )


def _model_kwargs(config: ResearchExperimentConfig) -> dict[str, Any]:
    return {
        "rounds": config.rounds,
        "local_epochs": config.local_epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "hidden_dims": config.hidden_dims,
        "dropout": config.dropout,
        "centralized_epochs": config.centralized_epochs,
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
    }


def _client_metrics_from_round(round_metrics: RoundMetrics) -> list[ClientMetrics]:
    return list(round_metrics.client_metrics)


def _run_centralized_baseline(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    model_type: ModelType,
    seed: int,
) -> tuple[Metrics, dict[str, Any]]:
    train_features = feature_matrix(prepared.train, prepared.dataset.feature_names)
    test_features = feature_matrix(prepared.test, prepared.dataset.feature_names)
    train_labels = labels(prepared.train)
    test_labels = labels(prepared.test)
    if model_type is ModelType.LOGISTIC_REGRESSION:
        kwargs: dict[str, Any] = {
            "epochs": config.centralized_epochs,
            "learning_rate": config.learning_rate,
            "seed": seed,
        }
    elif model_type is ModelType.RANDOM_FOREST:
        kwargs = {
            "n_estimators": config.n_estimators,
            "max_depth": config.max_depth,
            "seed": seed,
        }
    else:
        kwargs = {
            "hidden_dims": config.hidden_dims,
            "epochs": config.centralized_epochs,
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "dropout": config.dropout,
            "seed": seed,
        }
    model = train_baseline(
        model_type,
        train_features,
        train_labels,
        feature_names=prepared.dataset.feature_names,
        **kwargs,
    )
    from backend.app.ml.metrics import compute_metrics

    metrics = compute_metrics(test_labels, model.predict_proba(test_features))
    return metrics, {"baseline": model_type.value, **kwargs}


def _build_clients_and_evaluator(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    seed: int,
    *,
    local_epochs: int | None = None,
) -> tuple[dict[ClientId, FederatedClient], HoldoutEvaluator, TrainingConfiguration]:
    scaler = _scaler(prepared)
    training_config = _training_config(
        config, prepared.partition_strategy, local_epochs=local_epochs
    )
    training_config.seed = seed
    clients = {
        client_id: FederatedClient(
            client_id=client_id,
            dataset=LocalDataset.from_rows(
                client_id, rows, scaler=scaler
            ),
            configuration=training_config,
            feature_names=list(prepared.dataset.feature_names),
        )
        for client_id, rows in prepared.clients.items()
    }
    evaluator = HoldoutEvaluator(
        features=scaler.transform_rows(prepared.test),
        labels=labels(prepared.test),
        configuration=training_config,
        feature_names=list(prepared.dataset.feature_names),
    )
    return clients, evaluator, training_config


def _initial_parameters(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    seed: int,
) -> list[float]:
    model = FederatedModel.initialize(
        n_features=len(prepared.dataset.feature_names),
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        seed=seed,
        feature_names=list(prepared.dataset.feature_names),
    )
    return model.to_vector()


def _run_central_mlp(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    seed: int,
) -> tuple[Metrics, dict[str, Any]]:
    scaler = _scaler(prepared)
    training_config = _training_config(
        config,
        prepared.partition_strategy,
        local_epochs=config.centralized_epochs,
    )
    training_config.seed = seed
    dataset = LocalDataset(
        client_id=ClientId.HOSPITAL_A,
        features=scaler.transform_rows(prepared.train),
        labels=labels(prepared.train),
    )
    client = FederatedClient(
        client_id=ClientId.HOSPITAL_A,
        dataset=dataset,
        configuration=training_config,
        feature_names=list(prepared.dataset.feature_names),
    )
    parameters = _initial_parameters(prepared, config, seed)
    outcome = client.fit(parameters, round_number=1)
    evaluator = HoldoutEvaluator(
        features=scaler.transform_rows(prepared.test),
        labels=labels(prepared.test),
        configuration=training_config,
        feature_names=list(prepared.dataset.feature_names),
    )
    _, metrics = evaluator.evaluate(outcome.parameters)
    return metrics, {
        "model": "federated_model_centralized",
        "epochs": config.centralized_epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "hidden_dims": config.hidden_dims,
        "dropout": config.dropout,
        "seed": seed,
    }


def _run_local_models(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    seed: int,
) -> tuple[Metrics, dict[str, list[ClientMetrics]], dict[str, Metrics], dict[str, Any]]:
    clients, evaluator, training_config = _build_clients_and_evaluator(prepared, config, seed)
    initial = _initial_parameters(prepared, config, seed)
    client_metrics: dict[str, list[ClientMetrics]] = {}
    holdout_metrics: dict[str, Metrics] = {}
    for client_id, client in clients.items():
        outcome = client.fit(initial, round_number=1)
        client_metrics[client_id.value] = [outcome.metrics]
        _, holdout_metrics[client_id.value] = evaluator.evaluate(outcome.parameters)
    aggregate = _avg_metrics(list(holdout_metrics.values()))
    return (
        aggregate,
        client_metrics,
        holdout_metrics,
        {
            "model": "federated_model_local_only",
            "local_epochs": training_config.local_epochs,
            "clients": len(clients),
            "seed": seed,
        },
    )


def _run_stdlib_fedavg(
    clients: dict[ClientId, FederatedClient],
    evaluator: HoldoutEvaluator,
    initial_parameters: list[float],
    config: ResearchExperimentConfig,
) -> tuple[list[float], list[RoundMetrics]]:
    parameters = list(initial_parameters)
    rounds: list[RoundMetrics] = []
    for round_number in range(1, config.rounds + 1):
        outcomes = {
            client_id: client.fit(parameters, round_number=round_number)
            for client_id, client in clients.items()
        }
        parameters = fedavg(
            [
                (clients[client_id].dataset.samples, outcome.parameters)
                for client_id, outcome in outcomes.items()
            ]
        )
        loss, metrics = evaluator.evaluate(parameters)
        rounds.append(
            RoundMetrics(
                round_number=round_number,
                global_loss=loss,
                global_metrics=metrics,
                client_metrics=[outcomes[client_id].metrics for client_id in ClientId],
                aggregated_parameters_hash=parameters_hash(parameters),
            )
        )
    return parameters, rounds


def _run_federated(
    prepared: PreparedResearchDataset,
    config: ResearchExperimentConfig,
    seed: int,
) -> tuple[
    Metrics,
    list[ClientMetrics],
    list[RoundMetrics],
    str,
    str,
    str | None,
    str | None,
    dict[str, Any],
]:
    clients, evaluator, training_config = _build_clients_and_evaluator(prepared, config, seed)
    initial = _initial_parameters(prepared, config, seed)
    backend_used: str = "stdlib"
    flower_version: str | None = None
    fallback_reason: str | None = None
    execution_mode = "stdlib_fedavg_explicit"
    experiment = FlowerExperiment(
        configuration=training_config,
        clients=clients,
        evaluator=evaluator,
        initial_parameters=initial,
    )

    if config.backend == "flower":
        flower_result = run_flower_simulation(experiment)
        parameters = flower_result.final_parameters
        rounds = flower_result.rounds
        backend_used = "flower"
        flower_version = flower_result.flower_version
        execution_mode = "flower"
    elif config.backend == "auto":
        support = flower_support()
        if support.available:
            try:
                flower_result = run_flower_simulation(experiment)
            except Exception as exc:
                fallback_reason = f"Flower simulation failed: {type(exc).__name__}: {exc}"
                parameters, rounds = _run_stdlib_fedavg(
                    clients, evaluator, initial, config
                )
                execution_mode = "stdlib_fedavg_fallback"
            else:
                parameters = flower_result.final_parameters
                rounds = flower_result.rounds
                backend_used = "flower"
                flower_version = flower_result.flower_version
                execution_mode = "flower"
        else:
            fallback_reason = support.reason or "Flower 1.x is unavailable"
            parameters, rounds = _run_stdlib_fedavg(clients, evaluator, initial, config)
            execution_mode = "stdlib_fedavg_fallback"
    else:
        parameters, rounds = _run_stdlib_fedavg(clients, evaluator, initial, config)

    _, metrics = evaluator.evaluate(parameters)
    last_round = rounds[-1]
    return (
        metrics,
        _client_metrics_from_round(last_round),
        rounds,
        execution_mode,
        backend_used,
        flower_version,
        fallback_reason,
        {
            "rounds": training_config.rounds,
            "local_epochs": training_config.local_epochs,
            "client_samples": {
                client_id.value: client.dataset.samples for client_id, client in clients.items()
            },
            "seed": seed,
        },
    )


def _avg_metrics(values: list[Metrics]) -> Metrics:
    if not values:
        return Metrics(support=0, undefined_reason="empty evaluation set")
    averaged: dict[str, float] = {}
    for name in SUMMARY_METRICS:
        observed = [getattr(value, name) for value in values if getattr(value, name) is not None]
        if observed:
            averaged[name] = statistics.fmean(observed)
    from backend.app.schemas.model import ConfusionMatrix

    matrix_values = [
        value.confusion_matrix for value in values if value.confusion_matrix is not None
    ]
    matrix = None
    if matrix_values:
        matrix = ConfusionMatrix(
            true_negative=round(
                statistics.fmean(item.true_negative for item in matrix_values)
            ),
            false_positive=round(
                statistics.fmean(item.false_positive for item in matrix_values)
            ),
            false_negative=round(
                statistics.fmean(item.false_negative for item in matrix_values)
            ),
            true_positive=round(
                statistics.fmean(item.true_positive for item in matrix_values)
            ),
        )
    return Metrics(
        **averaged,
        confusion_matrix=matrix,
        support=sum(value.support for value in values),
        undefined_reason="; ".join(
            reason for value in values if (reason := value.undefined_reason) is not None
        )
        or None,
    )


def _tracking_params(
    config: ResearchExperimentConfig,
    config_hash_value: str,
    prepared: PreparedResearchDataset,
    seed: int,
    experiment_id: ExperimentId,
    execution_mode: str,
    backend_used: str | None,
    fallback_reason: str | None,
    flower_version: str | None,
    training_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "config_hash": config_hash_value,
        "dataset_kind": prepared.dataset.kind,
        "dataset_name": prepared.dataset.name,
        "dataset_version": prepared.dataset.version,
        "dataset_hash": prepared.dataset.content_hash,
        "prepared_hash": prepared.prepared_hash,
        "feature_names": list(prepared.dataset.feature_names),
        "target_column": prepared.dataset.target_column,
        "seed": seed,
        "split_seed": prepared.split_seed,
        "partition_seed": prepared.partition_seed,
        "partition_strategy": prepared.partition_strategy.value,
        "test_size": prepared.test_size,
        "preprocessing": prepared.preprocessing,
        "imputation_values": prepared.imputation_values,
        "client_samples": {
            client_id.value: len(rows) for client_id, rows in prepared.clients.items()
        },
        "client_class_distributions": {
            client_id.value: {
                str(key): value
                for key, value in _class_distribution(rows).items()
            }
            for client_id, rows in prepared.clients.items()
        },
        "training_config": training_config,
        "execution_mode": execution_mode,
        "backend_requested": config.backend,
        "backend_used": backend_used or "none",
        "fallback_status": "fallback" if fallback_reason else "none",
        "fallback_reason": fallback_reason or "none",
        "flower_version": flower_version or "none",
        "runtime_info": _runtime_info(),
    }


def _class_distribution(rows: list[Any]) -> dict[int, int]:
    return {
        label: sum(int(row["target"]) == label for row in rows) for label in (0, 1)
    }


def _summary(results: list[ExperimentResult]) -> dict[str, Any]:
    grouped: dict[str, dict[str, dict[str, float]]] = {}
    for result in results:
        experiment_group = grouped.setdefault(result.experiment_id, {})
        metrics = result.metrics.model_dump(exclude_none=True)
        for name in SUMMARY_METRICS:
            value = metrics.get(name)
            if not isinstance(value, (int, float)):
                continue
            series = experiment_group.setdefault(name, {})
            series[f"seed_{result.seed}"] = float(value)
    summary: dict[str, Any] = {}
    for experiment_id, metric_series in grouped.items():
        summary[experiment_id] = {}
        for name, values in metric_series.items():
            numbers = list(values.values())
            summary[experiment_id][name] = {
                "values": values,
                "mean": statistics.fmean(numbers),
                "std": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
            }
    return summary


def _comparison(
    config: ResearchExperimentConfig,
    dataset_info: dict[str, Any],
    results: list[ExperimentResult],
) -> dict[str, Any]:
    return {
        "dataset": dataset_info,
        "valid_comparisons": list(VALID_COMPARISONS),
        "experiments": [
            {
                "experiment_id": result.experiment_id,
                "name": result.name,
                "seed": result.seed,
                "metrics": result.metrics.model_dump(mode="json"),
                "client_metrics": [
                    item.model_dump(mode="json") for item in result.client_metrics
                ],
                "round_history": [
                    item.model_dump(mode="json") for item in result.round_history
                ],
                "execution_mode": result.execution_mode,
                "backend_used": result.backend_used,
                "fallback_reason": result.fallback_reason,
                "limitations": result.limitations,
            }
            for result in results
        ],
        "seed_count": len(config.seeds),
        "dataset_kind": config.dataset_kind,
    }


def run_research_experiments(
    config: ResearchExperimentConfig,
    settings: Settings | None = None,
) -> ResearchRunResult:
    """Run configured E1-E6 experiments and persist structured, comparable results."""
    resolved_settings = settings or get_settings()
    config_hash_value = _config_hash(config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = _load_dataset(config)
    prepared_cache: dict[tuple[int, PartitionStrategy], PreparedResearchDataset] = {}
    results: list[ExperimentResult] = []

    for seed in config.seeds:
        for experiment_id in config.experiments:
            spec = spec_for(experiment_id)
            cache_key = (seed, spec.partition_strategy)
            if cache_key not in prepared_cache:
                prepared_cache[cache_key] = prepare_research_dataset(
                    dataset,
                    seed=seed,
                    test_size=config.test_size,
                    partition_strategy=spec.partition_strategy,
                )
            prepared = prepared_cache[cache_key]
            tracker = MLflowTracker(resolved_settings, use_mlflow=config.use_mlflow)
            run = tracker.start_run(spec.name, run_name=f"{experiment_id}_seed_{seed}")
            execution_mode = "unknown"
            backend_used: str | None = None
            flower_version: str | None = None
            fallback_reason: str | None = None
            metrics = Metrics(support=0, undefined_reason="experiment did not produce metrics")
            client_metrics: list[ClientMetrics] = []
            client_holdout_metrics: dict[str, Metrics] = {}
            round_history: list[RoundMetrics] = []
            training_config: dict[str, Any] = {"model_config": _model_kwargs(config)}
            model_name = spec.model

            if experiment_id == "E1":
                metrics, model_config = _run_centralized_baseline(
                    prepared, config, ModelType.LOGISTIC_REGRESSION, seed
                )
                training_config.update(model_config)
                execution_mode = "pure_python_centralized"
            elif experiment_id == "E2":
                metrics, model_config = _run_centralized_baseline(
                    prepared, config, ModelType.RANDOM_FOREST, seed
                )
                training_config.update(model_config)
                execution_mode = "pure_python_centralized"
            elif experiment_id == "E3":
                metrics, model_config = _run_central_mlp(prepared, config, seed)
                training_config.update(model_config)
                execution_mode = "federated_model_centralized"
            elif experiment_id == "E4":
                metrics, per_client, holdout, model_config = _run_local_models(
                    prepared, config, seed
                )
                client_metrics = [
                    item for items in per_client.values() for item in items
                ]
                client_holdout_metrics = holdout
                training_config.update(model_config)
                execution_mode = "three_local_only_models"
            else:
                (
                    metrics,
                    client_metrics,
                    round_history,
                    execution_mode,
                    backend_used,
                    flower_version,
                    fallback_reason,
                    model_config,
                ) = _run_federated(prepared, config, seed)
                training_config.update(model_config)

            params = _tracking_params(
                config,
                config_hash_value,
                prepared,
                seed,
                experiment_id,
                execution_mode,
                backend_used,
                fallback_reason,
                flower_version,
                training_config,
            )
            tracker.log_params(run, params)
            flat_metrics = flatten_metrics(metrics)
            if metrics.undefined_reason:
                flat_metrics["undefined_reason_present"] = 1.0
            for name, value in flat_metrics.items():
                tracker.log_metrics(run, {f"final.{name}": value})
            for item in client_metrics:
                tracker.log_metrics(
                    run,
                    {f"client.{item.client_id.value}.loss": item.loss},
                )

            result = ExperimentResult(
                id=_result_id(config_hash_value, experiment_id, seed),
                experiment_id=experiment_id,
                name=spec.name,
                dataset=prepared.info(),
                seed=seed,
                partition_strategy=spec.partition_strategy,
                model=model_name,
                execution_mode=execution_mode,
                backend_requested=config.backend,
                backend_used=backend_used,
                flower_version=flower_version,
                fallback_reason=fallback_reason,
                training_config=training_config,
                metrics=metrics,
                client_metrics=client_metrics,
                client_holdout_metrics=client_holdout_metrics,
                round_history=round_history,
                artifact_path=None,
                tracking_run_id=run.run_id,
                tracking_path=None,
                limitations=list(spec.limitations),
                created_at=utc_now(),
            )
            artifact_path = _write_json(
                output_dir / f"{result.id}.json", result.model_dump(mode="json")
            )
            tracker.log_artifact(run, artifact_path)
            tracking_path = tracker.finish_run(run)
            result = result.model_copy(
                update={
                    "artifact_path": str(artifact_path),
                    "tracking_path": str(tracking_path) if tracking_path else None,
                }
            )
            _write_json(artifact_path, result.model_dump(mode="json"))
            results.append(result)

    summary = _summary(results)
    comparison = _comparison(config, dataset.info(), results)
    run_result = ResearchRunResult(
        config={**config.model_dump(mode="json"), "config_hash": config_hash_value},
        results=results,
        summary=summary,
        comparison=comparison,
        created_at=utc_now(),
    )
    _write_json(output_dir / "research_run.json", run_result.model_dump(mode="json"))
    _write_json(output_dir / "comparison_report.json", comparison)
    return run_result


__all__ = ["SUMMARY_METRICS", "run_research_experiments"]
