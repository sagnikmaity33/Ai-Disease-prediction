"""Federated FedAvg simulation for three simulated hospitals."""

from backend.app.federated.aggregation import fedavg, parameters_hash
from backend.app.federated.client import FederatedClient, FitOutcome, LocalDataset
from backend.app.federated.evaluation import HoldoutEvaluator, mean_binary_loss
from backend.app.federated.flower import (
    FlowerExperiment,
    FlowerSimulationResult,
    FlowerSupport,
    FlowerUnavailable,
    flower_support,
    run_flower_simulation,
)
from backend.app.federated.model import FederatedModel, FixedFeatureScaler
from backend.app.federated.persistence import (
    load_federated_result,
    persist_federated_result,
    resolve_federated_artifact_path,
)
from backend.app.federated.result import FederatedExperimentResult
from backend.app.federated.seeding import derived_seed
from backend.app.federated.simulation import SimulationBackend, run_federated_experiment

__all__ = [
    "FederatedClient",
    "FederatedExperimentResult",
    "FederatedModel",
    "FitOutcome",
    "FixedFeatureScaler",
    "FlowerExperiment",
    "FlowerSimulationResult",
    "FlowerSupport",
    "FlowerUnavailable",
    "HoldoutEvaluator",
    "LocalDataset",
    "SimulationBackend",
    "fedavg",
    "flower_support",
    "derived_seed",
    "load_federated_result",
    "mean_binary_loss",
    "parameters_hash",
    "persist_federated_result",
    "resolve_federated_artifact_path",
    "run_federated_experiment",
    "run_flower_simulation",
]
