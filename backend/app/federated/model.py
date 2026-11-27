"""Flat-parameter classifier and fixed feature scaling for federated training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp, sqrt
from random import Random
from typing import Any

from backend.app.data import FEATURE_NAMES, FEATURE_SCHEMAS, Row

MAX_LOGIT = 50.0
MAX_WEIGHT = 10.0


def _sigmoid(value: float) -> float:
    clipped = max(-MAX_LOGIT, min(MAX_LOGIT, value))
    if clipped >= 0.0:
        return 1.0 / (1.0 + exp(-clipped))
    exponent = exp(clipped)
    return exponent / (1.0 + exponent)


def _safe_log(value: float) -> float:
    from math import log

    return log(max(value, 1e-12))


def _clip(value: float) -> float:
    return max(-MAX_WEIGHT, min(MAX_WEIGHT, value))


def _schema_bounds() -> tuple[tuple[float, float], ...]:
    return tuple((float(schema.minimum), float(schema.maximum)) for schema in FEATURE_SCHEMAS)


@dataclass(frozen=True)
class FixedFeatureScaler:
    """Scale rows to ``[0, 1]`` using published schema bounds only.

    No statistic is estimated from client or holdout rows, so clients never need to
    exchange preprocessing state and test rows cannot influence training.
    """

    names: tuple[str, ...] = FEATURE_NAMES
    bounds: tuple[tuple[float, float], ...] = field(default_factory=_schema_bounds)

    @property
    def width(self) -> int:
        return len(self.names)

    def transform_rows(self, rows: Sequence[Row]) -> list[list[float]]:
        """Return schema-scaled feature rows in canonical feature order."""
        if len(self.names) != len(self.bounds):
            raise ValueError("feature names and bounds have different lengths")
        transformed: list[list[float]] = []
        for row_number, row in enumerate(rows):
            values: list[float] = []
            for name, (lower, upper) in zip(self.names, self.bounds, strict=True):
                raw = row.get(name)
                if raw is None:
                    raise ValueError(f"row {row_number} has no value for feature {name}")
                value = float(raw)
                span = upper - lower
                values.append(0.5 if span <= 0.0 else (value - lower) / span)
            transformed.append(values)
        return transformed


def _parameter_length(n_features: int, hidden_dims: Sequence[int]) -> int:
    layer_sizes = [n_features, *hidden_dims, 1]
    return sum(
        fan_out * fan_in + fan_out
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True)
    )


@dataclass
class FederatedModel:
    """Deterministic ReLU MLP with a sigmoid output and a flat parameter vector."""

    weights: list[list[list[float]]]
    biases: list[list[float]]
    feature_names: list[str]
    hidden_dims: list[int]
    dropout: float
    seed: int

    @classmethod
    def initialize(
        cls,
        *,
        n_features: int,
        hidden_dims: Sequence[int],
        dropout: float,
        seed: int,
        feature_names: Sequence[str] | None = None,
    ) -> FederatedModel:
        """Create the single global initialization shared with every client."""
        dims = [int(dim) for dim in hidden_dims]
        if n_features < 1 or any(dim < 1 for dim in dims):
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        layer_sizes = [n_features, *dims, 1]
        rng = Random(seed)
        weights: list[list[list[float]]] = []
        biases: list[list[float]] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            scale = sqrt(2.0 / fan_in) if fan_out > 1 else sqrt(1.0 / fan_in)
            weights.append(
                [[rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            biases.append([0.0 for _ in range(fan_out)])
        names = [str(name) for name in feature_names] if feature_names else [
            f"feature_{index}" for index in range(n_features)
        ]
        return cls(
            weights=weights,
            biases=biases,
            feature_names=names,
            hidden_dims=dims,
            dropout=dropout,
            seed=seed,
        )

    @classmethod
    def from_vector(
        cls,
        vector: Sequence[float],
        *,
        n_features: int,
        hidden_dims: Sequence[int],
        dropout: float,
        seed: int,
        feature_names: Sequence[str] | None = None,
    ) -> FederatedModel:
        """Restore a model from the flat parameter vector exchanged during FL rounds."""
        values = [float(value) for value in vector]
        dims = [int(dim) for dim in hidden_dims]
        expected = _parameter_length(n_features, dims)
        if len(values) != expected:
            raise ValueError(f"expected {expected} parameters, got {len(values)}")
        layer_sizes = [n_features, *dims, 1]
        weights: list[list[list[float]]] = []
        biases: list[list[float]] = []
        cursor = 0
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            layer: list[list[float]] = []
            for _ in range(fan_out):
                layer.append(values[cursor : cursor + fan_in])
                cursor += fan_in
            weights.append(layer)
            biases.append(values[cursor : cursor + fan_out])
            cursor += fan_out
        names = [str(name) for name in feature_names] if feature_names else [
            f"feature_{index}" for index in range(n_features)
        ]
        return cls(
            weights=weights,
            biases=biases,
            feature_names=names,
            hidden_dims=dims,
            dropout=dropout,
            seed=seed,
        )

    def to_vector(self) -> list[float]:
        """Return parameters in a stable byte-independent order for FedAvg."""
        vector: list[float] = []
        for layer, bias_layer in zip(self.weights, self.biases, strict=True):
            for row in layer:
                vector.extend(float(value) for value in row)
            vector.extend(float(value) for value in bias_layer)
        return vector

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the global model."""
        return {
            "format_version": 1,
            "feature_names": list(self.feature_names),
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "seed": self.seed,
            "weights": self.weights,
            "biases": self.biases,
            "parameters": len(self.to_vector()),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> FederatedModel:
        """Restore a global model from a persisted state mapping."""
        return cls(
            weights=[
                [[float(value) for value in row] for row in layer]
                for layer in state["weights"]
            ],
            biases=[[float(value) for value in row] for row in state["biases"]],
            feature_names=[str(name) for name in state["feature_names"]],
            hidden_dims=[int(dim) for dim in state["hidden_dims"]],
            dropout=float(state["dropout"]),
            seed=int(state["seed"]),
        )

    def _forward(
        self,
        row: Sequence[float],
        rng: Random | None,
    ) -> tuple[float, list[list[float]], list[list[float]]]:
        activations: list[list[float]] = [list(row)]
        derivatives: list[list[float]] = []
        last_layer = len(self.weights) - 1
        for layer_index, (layer, bias_layer) in enumerate(
            zip(self.weights, self.biases, strict=True)
        ):
            previous = activations[layer_index]
            pre_activation = [
                _clip(
                    sum(
                        weight * value
                        for weight, value in zip(row_weights, previous, strict=True)
                    )
                    + bias
                )
                for row_weights, bias in zip(layer, bias_layer, strict=True)
            ]
            if layer_index == last_layer:
                return _sigmoid(pre_activation[0]), activations, derivatives
            activated = [max(0.0, value) for value in pre_activation]
            derivative = [1.0 if value > 0.0 else 0.0 for value in pre_activation]
            if rng is not None and self.dropout > 0.0:
                scale = 1.0 / (1.0 - self.dropout)
                masks = [1.0 if rng.random() >= self.dropout else 0.0 for _ in activated]
                activated = [
                    value * mask * scale for value, mask in zip(activated, masks, strict=True)
                ]
                derivative = [
                    value * mask * scale for value, mask in zip(derivative, masks, strict=True)
                ]
            activations.append(activated)
            derivatives.append(derivative)
        raise ValueError("model must contain at least one output layer")

    def predict_proba(self, rows: Sequence[Sequence[float]]) -> list[float]:
        """Return positive-class probabilities without applying dropout."""
        return [self._forward(row, None)[0] for row in rows]

    def loss(self, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
        """Return mean binary cross-entropy for already scaled rows."""
        if len(rows) != len(labels):
            raise ValueError("rows and labels must have the same length")
        if not rows:
            return 0.0
        total = 0.0
        for probability, label in zip(self.predict_proba(rows), labels, strict=True):
            total += -(label * _safe_log(probability) + (1 - label) * _safe_log(1 - probability))
        return total / len(rows)

    def train_batch(
        self,
        rows: Sequence[Sequence[float]],
        labels: Sequence[int],
        learning_rate: float,
        rng: Random,
    ) -> None:
        """Run one deterministic mini-batch SGD step on local rows only."""
        if not rows:
            return
        if len(rows) != len(labels):
            raise ValueError("rows and labels must have the same length")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        weight_gradients = [
            [[0.0 for _ in row_weights] for row_weights in layer] for layer in self.weights
        ]
        bias_gradients = [[0.0 for _ in biases] for biases in self.biases]

        for row, label in zip(rows, labels, strict=True):
            probability, activations, derivatives = self._forward(row, rng)
            delta = [probability - float(label)]
            for layer_index in range(len(self.weights) - 1, -1, -1):
                previous = activations[layer_index]
                for output_index, delta_value in enumerate(delta):
                    for input_index, activation in enumerate(previous):
                        weight_gradients[layer_index][output_index][input_index] += (
                            delta_value * activation
                        )
                    bias_gradients[layer_index][output_index] += delta_value
                if layer_index > 0:
                    delta = [
                        sum(
                            self.weights[layer_index][output_index][input_index]
                            * delta[output_index]
                            for output_index in range(len(delta))
                        )
                        * derivatives[layer_index - 1][input_index]
                        for input_index in range(len(previous))
                    ]

        batch_size = len(rows)
        for layer_index, layer in enumerate(self.weights):
            for output_index, row_weights in enumerate(layer):
                for input_index, weight in enumerate(row_weights):
                    gradient = weight_gradients[layer_index][output_index][input_index]
                    layer[output_index][input_index] = _clip(
                        weight - learning_rate * gradient / batch_size
                    )
                bias = self.biases[layer_index][output_index]
                gradient_bias = bias_gradients[layer_index][output_index]
                self.biases[layer_index][output_index] = _clip(
                    bias - learning_rate * gradient_bias / batch_size
                )
