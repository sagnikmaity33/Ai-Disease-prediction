"""Hospital client state: each client trains only on its own partition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from backend.app.data import Row
from backend.app.federated.evaluation import mean_binary_loss
from backend.app.federated.model import FederatedModel, FixedFeatureScaler
from backend.app.federated.seeding import derived_seed
from backend.app.ml.metrics import compute_metrics
from backend.app.schemas.model import Metrics
from backend.app.schemas.training import ClientMetrics, TrainingConfiguration
from backend.app.utils.enums import ClientId


@dataclass(frozen=True)
class LocalDataset:
    """One hospital's scaled training rows; held-out rows are never attached."""

    client_id: ClientId
    features: list[list[float]]
    labels: list[int]

    @classmethod
    def from_rows(
        cls,
        client_id: ClientId,
        rows: Sequence[Row],
        scaler: FixedFeatureScaler | None = None,
    ) -> LocalDataset:
        """Convert one client partition without reading any other partition."""
        feature_scaler = scaler or FixedFeatureScaler()
        features = feature_scaler.transform_rows(rows)
        labels = [int(row["target"]) for row in rows]
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")
        if not features:
            raise ValueError(f"client {client_id.value} has no training rows")
        return cls(client_id=client_id, features=features, labels=labels)

    @property
    def samples(self) -> int:
        return len(self.labels)

    @property
    def width(self) -> int:
        return len(self.features[0])


@dataclass(frozen=True)
class FitOutcome:
    """Client update and deterministic metrics produced by one local fit."""

    parameters: list[float]
    metrics: ClientMetrics


@dataclass(frozen=True)
class FederatedClient:
    """NumPyClient-compatible training logic with no framework import at module load."""

    client_id: ClientId
    dataset: LocalDataset
    configuration: TrainingConfiguration
    feature_names: list[str]

    def _model(self, parameters: Sequence[float]) -> FederatedModel:
        return FederatedModel.from_vector(
            parameters,
            n_features=self.dataset.width,
            hidden_dims=self.configuration.hidden_dims,
            dropout=self.configuration.dropout,
            seed=self.configuration.seed,
            feature_names=self.feature_names,
        )

    def fit(self, parameters: Sequence[float], *, round_number: int) -> FitOutcome:
        """Train on local rows only and report metrics computed on the same rows."""
        model = self._model(parameters)
        if round_number < 1:
            raise ValueError("round_number must be positive")
        shuffle_rng = Random(
            derived_seed(self.configuration.seed, self.client_id.value, round_number, "shuffle")
        )
        dropout_rng = Random(
            derived_seed(self.configuration.seed, self.client_id.value, round_number, "dropout")
        )
        indices = list(range(self.dataset.samples))
        for _ in range(self.configuration.local_epochs):
            shuffle_rng.shuffle(indices)
            for start in range(0, len(indices), self.configuration.batch_size):
                batch = indices[start : start + self.configuration.batch_size]
                model.train_batch(
                    [self.dataset.features[index] for index in batch],
                    [self.dataset.labels[index] for index in batch],
                    self.configuration.learning_rate,
                    dropout_rng,
                )

        probabilities = model.predict_proba(self.dataset.features)
        metrics = ClientMetrics(
            client_id=self.client_id,
            samples=self.dataset.samples,
            loss=mean_binary_loss(probabilities, self.dataset.labels),
            metrics=compute_metrics(self.dataset.labels, probabilities),
            round_number=round_number,
        )
        return FitOutcome(parameters=model.to_vector(), metrics=metrics)

    def evaluate(self, parameters: Sequence[float]) -> tuple[float, Metrics]:
        """Evaluate received global parameters; this result never drives tuning."""
        model = self._model(parameters)
        probabilities = model.predict_proba(self.dataset.features)
        return mean_binary_loss(probabilities, self.dataset.labels), compute_metrics(
            self.dataset.labels, probabilities
        )
