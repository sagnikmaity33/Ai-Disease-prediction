"""Optional Flower 1.x adapter for the deterministic FedAvg simulation.

Flower is imported lazily and only when this adapter is explicitly selected. The
protocol used by the clients mirrors ``flwr.client.NumPyClient`` and the server uses
``flwr.server.strategy.FedAvg``; when Flower (or its simulation extras) is missing,
``run_federated_experiment`` uses the standard-library simulation instead.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import dataclass
from typing import Any

from backend.app.federated.aggregation import parameters_hash
from backend.app.federated.client import FederatedClient
from backend.app.federated.evaluation import HoldoutEvaluator
from backend.app.schemas.training import ClientMetrics, RoundMetrics, TrainingConfiguration
from backend.app.utils.enums import ClientId


@dataclass(frozen=True)
class FlowerSupport:
    """Result of the lazy Flower capability check."""

    available: bool
    version: str | None = None
    reason: str | None = None


class FlowerUnavailable(RuntimeError):
    """Raised when Flower 1.x was requested but cannot be used."""


@dataclass(frozen=True)
class FlowerExperiment:
    """Everything the Flower adapter needs; raw client rows stay inside each client."""

    configuration: TrainingConfiguration
    clients: dict[ClientId, FederatedClient]
    evaluator: HoldoutEvaluator
    initial_parameters: list[float]


@dataclass(frozen=True)
class FlowerSimulationResult:
    """Per-round records and aggregated parameters produced by Flower."""

    rounds: list[RoundMetrics]
    final_parameters: list[float]
    flower_version: str


def flower_support() -> FlowerSupport:
    """Report whether an installed Flower major version is usable (1.x only)."""
    try:
        flwr = importlib.import_module("flwr")
    except Exception as exc:
        return FlowerSupport(available=False, reason=f"flwr is not installed: {exc}")
    version = str(getattr(flwr, "__version__", "") or "")
    if not version.startswith("1."):
        return FlowerSupport(
            available=False,
            version=version or None,
            reason=f"Flower {version or 'unknown'} is unsupported; only 1.x is allowed",
        )
    if getattr(flwr, "__file__", None):
        try:
            importlib.import_module("ray")
        except Exception as exc:
            return FlowerSupport(
                available=False,
                version=version,
                reason=f"Flower simulation extras are not installed: {exc}",
            )
    return FlowerSupport(available=True, version=version)


def _import_first(candidates: tuple[tuple[str, str], ...]) -> Any:
    last_error: ImportError | None = None
    for module_name, symbol in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            last_error = exc
            continue
        try:
            return getattr(module, symbol)
        except AttributeError:
            last_error = ImportError(f"{module_name} has no {symbol}")
    raise ImportError(f"none of the Flower symbols {candidates} is available") from last_error


def _client_index(identifier: Any) -> int:
    """Map a Flower client id/context to Hospital A/B/C order."""
    if isinstance(identifier, str):
        text = identifier.strip()
        return max(0, int(text) - 1) if text.isdigit() else 0
    node_config = getattr(identifier, "node_config", None) or {}
    for key in ("partition-id", "node-id"):
        if key in node_config:
            return max(0, int(node_config[key]))
    cid = getattr(identifier, "cid", None)
    if isinstance(cid, str) and cid.isdigit():
        return max(0, int(cid) - 1)
    return 0


def _build_numpy_client_class(np: Any, numpy_client_base: Any, experiment: FlowerExperiment) -> Any:
    """Build a NumPyClient subclass bound to one hospital partition."""
    ordered = [experiment.clients[client_id] for client_id in ClientId]
    initial = experiment.initial_parameters

    class HospitalNumPyClient(numpy_client_base):
        def __init__(self, client: FederatedClient) -> None:
            self.client = client
            self.parameters = list(initial)

        def get_parameters(self, config: dict[str, Any] | None = None) -> list[Any]:
            return [np.asarray(self.parameters, dtype=np.float64)]

        def fit(
            self,
            parameters: list[Any],
            config: dict[str, Any] | None = None,
        ) -> tuple[list[Any], int, dict[str, Any]]:
            vector = [float(value) for value in parameters[0].tolist()]
            round_number = int((config or {}).get("round_number", 1))
            outcome = self.client.fit(vector, round_number=round_number)
            self.parameters = outcome.parameters
            return (
                [np.asarray(outcome.parameters, dtype=np.float64)],
                outcome.metrics.samples,
                {
                    "client_metrics": json.dumps(
                        outcome.metrics.model_dump(mode="json"), sort_keys=True
                    )
                },
            )

        def evaluate(
            self,
            parameters: list[Any],
            config: dict[str, Any] | None = None,
        ) -> tuple[float, int, dict[str, Any]]:
            vector = [float(value) for value in parameters[0].tolist()]
            loss, metrics = self.client.evaluate(vector)
            return (
                float(loss),
                self.client.dataset.samples,
                {"loss": float(loss), "metrics": metrics.model_dump(mode="json")},
            )

    def make_client(index: int) -> Any:
        return HospitalNumPyClient(ordered[index % len(ordered)])

    return make_client


def _build_strategy(
    fedavg_type: Any,
    parameters_to_ndarrays: Any,
    ndarrays_to_parameters: Any,
    experiment: FlowerExperiment,
    rounds: list[RoundMetrics],
    state: dict[str, Any],
    np: Any,
) -> Any:
    """Wrap FedAvg to record global holdout metrics at every aggregation."""

    class RecordingFedAvg(fedavg_type):
        def aggregate_fit(
            self,
            server_round: int,
            results: list[Any],
            failures: list[Any],
        ) -> tuple[Any, dict[str, Any]]:
            aggregated, aggregated_metrics = super().aggregate_fit(
                server_round, results, failures
            )
            if aggregated is None:
                return aggregated, aggregated_metrics
            vector = [float(value) for value in parameters_to_ndarrays(aggregated)[0].tolist()]
            client_metrics = []
            for _, fit_result in results:
                encoded = fit_result.metrics.get("client_metrics")
                if encoded is None:
                    continue
                metrics = ClientMetrics.model_validate_json(encoded)
                client_metrics.append(metrics.model_copy(update={"round_number": server_round}))
            client_metrics.sort(key=lambda item: item.client_id.value)
            loss, global_metrics = experiment.evaluator.evaluate(vector)
            rounds.append(
                RoundMetrics(
                    round_number=server_round,
                    global_loss=loss,
                    global_metrics=global_metrics,
                    client_metrics=client_metrics,
                    aggregated_parameters_hash=parameters_hash(vector),
                )
            )
            state["final_parameters"] = vector
            return aggregated, aggregated_metrics

    configuration = experiment.configuration
    return RecordingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=len(ClientId),
        min_evaluate_clients=len(ClientId),
        min_available_clients=len(ClientId),
        initial_parameters=ndarrays_to_parameters(
            [np.asarray(experiment.initial_parameters, dtype=np.float64)]
        ),
        on_fit_config_fn=lambda server_round: {
            "round_number": server_round,
            "local_epochs": configuration.local_epochs,
            "batch_size": configuration.batch_size,
            "learning_rate": configuration.learning_rate,
        },
    )


def _start_flower(
    experiment: FlowerExperiment,
    strategy: Any,
    make_client: Any,
    start_simulation: Any,
    run_simulation: Any,
) -> None:
    """Prefer the modern ClientApp/ServerApp API, then the legacy 1.x entry point."""
    server_config_type = _import_first((("flwr.server", "ServerConfig"),))
    config = server_config_type(num_rounds=experiment.configuration.rounds)
    client_count = len(ClientId)

    try:
        client_app_type = _import_first(
            (("flwr.clientapp", "ClientApp"), ("flwr.client", "ClientApp"))
        )
        server_app_type = _import_first(
            (("flwr.serverapp", "ServerApp"), ("flwr.server", "ServerApp"))
        )
        components_type = _import_first(
            (
                ("flwr.serverapp", "ServerAppComponents"),
                ("flwr.server", "ServerAppComponents"),
                ("flwr.compat.server", "ServerAppComponents"),
            )
        )

        def client_fn(context: Any) -> Any:
            return make_client(_client_index(context)).to_client()

        def server_fn(context: Any) -> Any:
            return components_type(strategy=strategy, config=config)

        client_app = client_app_type(client_fn=client_fn)
        server_app = server_app_type(server_fn=server_fn)
        if run_simulation is not None and "server_app" in inspect.signature(
            run_simulation
        ).parameters:
            run_simulation(
                server_app=server_app, client_app=client_app, num_supernodes=client_count
            )
        else:
            start_simulation(
                server_app=server_app, client_app=client_app, num_clients=client_count
            )
    except (ImportError, AttributeError, TypeError):
        start_simulation(
            client_fn=lambda cid: make_client(_client_index(cid)).to_client(),
            num_clients=client_count,
            config=config,
            strategy=strategy,
        )


def run_flower_simulation(experiment: FlowerExperiment) -> FlowerSimulationResult:
    """Run a real Flower 1.x simulation; raises when Flower cannot be used."""
    support = flower_support()
    if not support.available:
        raise FlowerUnavailable(support.reason or "Flower 1.x is unavailable")

    np = importlib.import_module("numpy")
    numpy_client_base = _import_first((("flwr.client", "NumPyClient"),))
    fedavg_type = _import_first((("flwr.server.strategy", "FedAvg"),))
    common = importlib.import_module("flwr.common")
    parameters_to_ndarrays = common.parameters_to_ndarrays
    ndarrays_to_parameters = common.ndarrays_to_parameters
    simulation = importlib.import_module("flwr.simulation")
    start_simulation = getattr(simulation, "start_simulation", None)
    run_simulation = getattr(simulation, "run_simulation", None)
    if start_simulation is None and run_simulation is None:
        raise FlowerUnavailable("installed Flower has no simulation entry point")
    if start_simulation is None:
        start_simulation = run_simulation

    rounds: list[RoundMetrics] = []
    state: dict[str, Any] = {}
    make_client = _build_numpy_client_class(np, numpy_client_base, experiment)
    strategy = _build_strategy(
        fedavg_type,
        parameters_to_ndarrays,
        ndarrays_to_parameters,
        experiment,
        rounds,
        state,
        np,
    )
    _start_flower(experiment, strategy, make_client, start_simulation, run_simulation)
    if not rounds or "final_parameters" not in state:
        raise RuntimeError("Flower simulation did not record any FedAvg round")
    return FlowerSimulationResult(
        rounds=rounds,
        final_parameters=list(state["final_parameters"]),
        flower_version=support.version or "1.x",
    )
