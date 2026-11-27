"""Static Phase 9 experiment definitions."""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.research.schemas import ExperimentId
from backend.app.utils.enums import PartitionStrategy


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: ExperimentId
    name: str
    model: str
    partition_strategy: PartitionStrategy
    family: str
    description: str
    limitations: tuple[str, ...]


COMMON_LIMITATIONS = (
    "Research prototype output; not a clinical claim.",
    "Single holdout split per seed; no external validation cohort.",
    "Exact-match leakage checks only; no near-duplicate analysis.",
)

EXPERIMENT_SPECS: dict[ExperimentId, ExperimentSpec] = {
    "E1": ExperimentSpec(
        experiment_id="E1",
        name="Centralized logistic regression",
        model="logistic_regression",
        partition_strategy=PartitionStrategy.IID,
        family="centralized",
        description="Pure-Python logistic baseline fitted on all training rows.",
        limitations=(
            *COMMON_LIMITATIONS,
            "Uses baseline-specific z-score preprocessing, not the FL fixed-bounds scaler.",
        ),
    ),
    "E2": ExperimentSpec(
        experiment_id="E2",
        name="Centralized random forest",
        model="random_forest",
        partition_strategy=PartitionStrategy.IID,
        family="centralized",
        description="Pure-Python random forest fitted on all training rows.",
        limitations=(
            *COMMON_LIMITATIONS,
            "Tree preprocessing differs from the neural models; compare cautiously.",
        ),
    ),
    "E3": ExperimentSpec(
        experiment_id="E3",
        name="Centralized MLP",
        model="mlp",
        partition_strategy=PartitionStrategy.IID,
        family="centralized",
        description="FederatedModel MLP trained centrally on all training rows.",
        limitations=COMMON_LIMITATIONS,
    ),
    "E4": ExperimentSpec(
        experiment_id="E4",
        name="Three local-only MLP clients",
        model="mlp",
        partition_strategy=PartitionStrategy.IID,
        family="local",
        description="Each hospital MLP trains only on its own IID partition.",
        limitations=(
            *COMMON_LIMITATIONS,
            "Client models are evaluated on the shared holdout; no aggregation is performed.",
        ),
    ),
    "E5": ExperimentSpec(
        experiment_id="E5",
        name="Federated MLP with IID partitions",
        model="mlp",
        partition_strategy=PartitionStrategy.IID,
        family="federated",
        description="FedAvg over three clients with deterministic IID label-balanced partitions.",
        limitations=(
            *COMMON_LIMITATIONS,
            "Execution mode must be read from result metadata; fallback is not Flower.",
        ),
    ),
    "E6": ExperimentSpec(
        experiment_id="E6",
        name="Federated MLP with non-IID partitions",
        model="mlp",
        partition_strategy=PartitionStrategy.NON_IID,
        family="federated",
        description="FedAvg over three clients with deterministic label-skew partitions.",
        limitations=(
            *COMMON_LIMITATIONS,
            "Non-IID is label skew only, not feature, temporal or site distribution shift.",
        ),
    ),
}

VALID_COMPARISONS = (
    "E3 vs E5: centralized MLP versus federated MLP under IID partitioning.",
    "E5 vs E6: federated MLP under IID versus label-skew non-IID partitioning.",
    "E4 vs E5: local-only client models versus aggregated federated model.",
    "E1/E2 vs E3: baseline families with different preprocessing; directional only.",
)


def spec_for(experiment_id: ExperimentId) -> ExperimentSpec:
    return EXPERIMENT_SPECS[experiment_id]


__all__ = ["EXPERIMENT_SPECS", "VALID_COMPARISONS", "ExperimentSpec", "spec_for"]
