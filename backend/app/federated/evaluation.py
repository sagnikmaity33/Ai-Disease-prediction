"""Coordinator-side evaluation on the shared holdout set (never used for training)."""

from __future__ import annotations

from collections.abc import Sequence
from math import log

from backend.app.federated.model import FederatedModel
from backend.app.ml.metrics import compute_metrics
from backend.app.schemas.model import Metrics
from backend.app.schemas.training import TrainingConfiguration


def mean_binary_loss(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Return mean binary cross-entropy with probability clipping for stability."""
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    if not labels:
        return 0.0
    total = 0.0
    for raw_probability, label in zip(probabilities, labels, strict=True):
        probability = min(max(raw_probability, 1e-12), 1.0 - 1e-12)
        total += -(label * log(probability) + (1 - label) * log(1.0 - probability))
    return total / len(labels)


class HoldoutEvaluator:
    """Evaluate global parameters only on rows excluded from partitioning and fitting."""

    def __init__(
        self,
        features: list[list[float]],
        labels: list[int],
        configuration: TrainingConfiguration,
        feature_names: list[str],
    ) -> None:
        if not features or len(features) != len(labels):
            raise ValueError("holdout evaluation requires matching non-empty rows and labels")
        self.features = features
        self.labels = labels
        self.configuration = configuration
        self.feature_names = feature_names

    def evaluate(self, parameters: Sequence[float]) -> tuple[float, Metrics]:
        """Return holdout loss and metrics for one global parameter vector."""
        model = FederatedModel.from_vector(
            parameters,
            n_features=len(self.features[0]),
            hidden_dims=self.configuration.hidden_dims,
            dropout=self.configuration.dropout,
            seed=self.configuration.seed,
            feature_names=self.feature_names,
        )
        probabilities = model.predict_proba(self.features)
        return mean_binary_loss(probabilities, self.labels), compute_metrics(
            self.labels, probabilities
        )
