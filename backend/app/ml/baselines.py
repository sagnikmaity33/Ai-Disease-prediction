"""Centralized binary-classification baselines implemented without external ML runtimes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import ceil, exp, sqrt
from random import Random
from typing import Any, ClassVar, Self

from backend.app.ml._arrays import (
    as_labels,
    as_rows,
    require_binary_labels,
    resolve_feature_names,
    standardize_rows,
)
from backend.app.utils.enums import ModelType

DEFAULT_THRESHOLD = 0.5


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-value))
    exponent = exp(value)
    return exponent / (1.0 + exponent)


def _clip(value: float, limit: float = 50.0) -> float:
    return max(-limit, min(limit, value))


class BaselineModel(ABC):
    """Common interface for centralized baseline classifiers."""

    model_type: ClassVar[ModelType]
    model_name: ClassVar[str]

    def __init__(self) -> None:
        self.feature_names_: list[str] | None = None
        self.is_fitted_: bool = False

    @abstractmethod
    def fit(
        self,
        features: Any,
        labels: Any,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> Self:
        """Fit the model on one training population."""

    @abstractmethod
    def predict_proba(self, features: Any) -> list[float]:
        """Return positive-class probabilities in row order."""

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return JSON-serializable hyperparameters."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the fitted model."""

    @classmethod
    @abstractmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        """Restore a model previously written by :meth:`state_dict`."""

    @property
    def name(self) -> str:
        return self.model_name

    def predict(self, features: Any, threshold: float = DEFAULT_THRESHOLD) -> list[int]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        return [int(probability >= threshold) for probability in self.predict_proba(features)]

    def _prepare_fit(
        self,
        features: Any,
        labels: Any,
        feature_names: list[str] | tuple[str, ...] | None,
    ) -> tuple[list[list[float]], list[int], list[str]]:
        rows, inferred_names = as_rows(features, feature_names)
        y = as_labels(labels)
        if not rows:
            raise ValueError("training features must not be empty")
        if len(rows) != len(y):
            raise ValueError("features and labels must have the same number of rows")
        require_binary_labels(y)
        names = resolve_feature_names(inferred_names, len(rows[0]))
        self.feature_names_ = names
        return rows, y, names

    def _prepare_predict(self, features: Any) -> list[list[float]]:
        if not self.is_fitted_:
            raise ValueError("model must be fitted before prediction")
        rows, _ = as_rows(features, self.feature_names_)
        if not rows:
            return []
        if len(rows[0]) != len(self.feature_names_ or []):
            raise ValueError("prediction features do not match the fitted feature width")
        return rows


class LogisticRegressionBaseline(BaselineModel):
    """Full-batch logistic regression with z-score standardization."""

    model_type = ModelType.LOGISTIC_REGRESSION
    model_name = "centralized_logistic_regression"

    def __init__(
        self,
        epochs: int = 200,
        learning_rate: float = 0.1,
        l2: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be non-negative")
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.seed = seed
        self.weights_: list[float] = []
        self.bias_: float = 0.0
        self.mean_: list[float] = []
        self.std_: list[float] = []
        self.loss_history_: list[float] = []

    def fit(
        self,
        features: Any,
        labels: Any,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> Self:
        rows, y, names = self._prepare_fit(features, labels, feature_names)
        scaled, mean, std = standardize_rows(rows)
        weights = [0.0 for _ in names]
        bias = 0.0
        self.loss_history_ = []
        sample_count = len(scaled)

        for _ in range(self.epochs):
            gradients = [0.0 for _ in names]
            gradient_bias = 0.0
            loss = 0.0
            for row, label in zip(scaled, y, strict=True):
                linear = _clip(sum(w * value for w, value in zip(weights, row, strict=True)) + bias)
                probability = _sigmoid(linear)
                error = probability - label
                loss += -(
                    label * _safe_log(probability) + (1 - label) * _safe_log(1 - probability)
                )
                for index, value in enumerate(row):
                    gradients[index] += error * value
                gradient_bias += error
            weights = [
                weight
                - self.learning_rate
                * (gradient / sample_count + self.l2 * weight)
                for weight, gradient in zip(weights, gradients, strict=True)
            ]
            bias -= self.learning_rate * gradient_bias / sample_count
            self.loss_history_.append(loss / sample_count)

        self.weights_ = weights
        self.bias_ = bias
        self.mean_ = mean
        self.std_ = std
        self.is_fitted_ = True
        return self

    def predict_proba(self, features: Any) -> list[float]:
        rows = self._prepare_predict(features)
        if not rows:
            return []
        scaled, _, _ = standardize_rows(rows, self.mean_, self.std_)
        probabilities: list[float] = []
        for row in scaled:
            linear = sum(
                weight * value
                for weight, value in zip(self.weights_, row, strict=True)
            ) + self.bias_
            probabilities.append(_sigmoid(_clip(linear)))
        return probabilities

    def get_params(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "seed": self.seed,
            "n_features": len(self.weights_),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "model_type": self.model_type.value,
            "params": {
                "epochs": self.epochs,
                "learning_rate": self.learning_rate,
                "l2": self.l2,
                "seed": self.seed,
            },
            "feature_names": self.feature_names_,
            "weights": self.weights_,
            "bias": self.bias_,
            "mean": self.mean_,
            "std": self.std_,
            "loss_history": self.loss_history_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        model = cls(**state["params"])
        model.feature_names_ = state.get("feature_names")
        model.weights_ = [float(value) for value in state["weights"]]
        model.bias_ = float(state["bias"])
        model.mean_ = [float(value) for value in state["mean"]]
        model.std_ = [float(value) for value in state["std"]]
        model.loss_history_ = [float(value) for value in state.get("loss_history", [])]
        model.is_fitted_ = True
        return model


def _safe_log(value: float) -> float:
    from math import log

    return log(max(value, 1e-12))


def _gini(labels: list[int]) -> float:
    if not labels:
        return 0.0
    positives = sum(labels) / len(labels)
    return 2.0 * positives * (1.0 - positives)


class RandomForestBaseline(BaselineModel):
    """Small deterministic bagged CART forest for tabular binary targets."""

    model_type = ModelType.RANDOM_FOREST
    model_name = "centralized_random_forest"

    def __init__(
        self,
        n_estimators: int = 20,
        max_depth: int = 5,
        min_samples_split: int = 2,
        max_features: int | float | str = "sqrt",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[dict[str, Any]] = []

    def fit(
        self,
        features: Any,
        labels: Any,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> Self:
        rows, y, names = self._prepare_fit(features, labels, feature_names)
        self.trees_ = []
        for tree_index in range(self.n_estimators):
            rng = Random(self.seed + tree_index)
            bootstrap_indices = [rng.randrange(len(rows)) for _ in rows]
            tree_rows = [rows[index] for index in bootstrap_indices]
            tree_labels = [y[index] for index in bootstrap_indices]
            self.trees_.append(self._build_tree(tree_rows, tree_labels, 0, rng))
        self.is_fitted_ = True
        return self

    def _candidate_features(self, n_features: int, rng: Random) -> list[int]:
        setting = self.max_features
        if setting == "sqrt":
            count = max(1, int(sqrt(n_features)))
        elif setting == "all":
            count = n_features
        elif isinstance(setting, int):
            count = setting
        elif isinstance(setting, float):
            count = max(1, int(ceil(setting * n_features)))
        else:
            raise ValueError("max_features must be 'sqrt', 'all', an int or a float")
        count = max(1, min(count, n_features))
        if count == n_features:
            return list(range(n_features))
        return sorted(rng.sample(range(n_features), count))

    def _build_tree(
        self,
        rows: list[list[float]],
        labels: list[int],
        depth: int,
        rng: Random,
    ) -> dict[str, Any]:
        sample_count = len(labels)
        positive_ratio = sum(labels) / sample_count
        leaf = {
            "leaf": True,
            "value": positive_ratio,
            "samples": sample_count,
        }
        if (
            depth >= self.max_depth
            or sample_count < self.min_samples_split
            or positive_ratio in (0.0, 1.0)
        ):
            return leaf

        candidates = self._candidate_features(len(rows[0]), rng)
        parent_gini = _gini(labels)
        best_gain = 0.0
        best_split: tuple[int, float] | None = None

        for feature in candidates:
            ordered = sorted(
                ((row[feature], label) for row, label in zip(rows, labels, strict=True)),
                key=lambda pair: pair[0],
            )
            for index in range(len(ordered) - 1):
                if ordered[index][0] == ordered[index + 1][0]:
                    continue
                threshold = (ordered[index][0] + ordered[index + 1][0]) / 2.0
                left_labels = [label for value, label in ordered if value <= threshold]
                right_labels = [label for value, label in ordered if value > threshold]
                if not left_labels or not right_labels:
                    continue
                weighted_gini = (
                    len(left_labels) * _gini(left_labels)
                    + len(right_labels) * _gini(right_labels)
                ) / sample_count
                gain = parent_gini - weighted_gini
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_split = (feature, threshold)

        if best_split is None:
            return leaf
        feature, threshold = best_split
        left_rows: list[list[float]] = []
        left_labels: list[int] = []
        right_rows: list[list[float]] = []
        right_labels: list[int] = []
        for row, label in zip(rows, labels, strict=True):
            if row[feature] <= threshold:
                left_rows.append(row)
                left_labels.append(label)
            else:
                right_rows.append(row)
                right_labels.append(label)
        return {
            "leaf": False,
            "value": positive_ratio,
            "samples": sample_count,
            "feature": feature,
            "threshold": threshold,
            "gain": best_gain,
            "left": self._build_tree(left_rows, left_labels, depth + 1, rng),
            "right": self._build_tree(right_rows, right_labels, depth + 1, rng),
        }

    def predict_proba(self, features: Any) -> list[float]:
        rows = self._prepare_predict(features)
        if not self.is_fitted_ or not self.trees_:
            raise ValueError("random forest must be fitted before prediction")
        return [
            sum(_predict_tree(tree, row) for tree in self.trees_) / len(self.trees_)
            for row in rows
        ]

    def feature_importances(self) -> list[float]:
        """Return normalized Gini-gain importance accumulated over all trees."""
        if not self.is_fitted_:
            raise ValueError("random forest must be fitted before computing importance")
        scores = [0.0 for _ in self.feature_names_ or []]

        def collect(node: dict[str, Any]) -> None:
            if node.get("leaf", True):
                return
            feature = int(node["feature"])
            scores[feature] += float(node.get("gain", 0.0)) * float(node.get("samples", 0))
            collect(node["left"])
            collect(node["right"])

        for tree in self.trees_:
            collect(tree)
        total = sum(scores)
        return [score / total for score in scores] if total > 0.0 else scores

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "max_features": self.max_features,
            "seed": self.seed,
            "n_features": len(self.feature_names_ or []),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "model_type": self.model_type.value,
            "params": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "max_features": self.max_features,
                "seed": self.seed,
            },
            "feature_names": self.feature_names_,
            "trees": self.trees_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        model = cls(**state["params"])
        model.feature_names_ = state.get("feature_names")
        model.trees_ = state["trees"]
        model.is_fitted_ = True
        return model


def _predict_tree(node: dict[str, Any], row: list[float]) -> float:
    current = node
    while not current["leaf"]:
        if row[current["feature"]] <= current["threshold"]:
            current = current["left"]
        else:
            current = current["right"]
    return float(current["value"])


def _make_matrix(fan_in: int, fan_out: int, scale: float, rng: Random) -> list[list[float]]:
    return [[rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]


class MLPBaseline(BaselineModel):
    """Deterministic feed-forward MLP with ReLU hidden layers and sigmoid output."""

    model_type = ModelType.MLP
    model_name = "centralized_mlp"

    def __init__(
        self,
        hidden_dims: list[int] | tuple[int, ...] | None = None,
        epochs: int = 100,
        learning_rate: float = 0.05,
        batch_size: int = 16,
        dropout: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dims = list(hidden_dims) if hidden_dims is not None else [8]
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if any(dim < 1 for dim in dims):
            raise ValueError("hidden_dims must contain positive integers")
        self.hidden_dims = dims
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.dropout = dropout
        self.seed = seed
        self.weights_: list[list[list[float]]] = []
        self.biases_: list[list[float]] = []
        self.mean_: list[float] = []
        self.std_: list[float] = []
        self.loss_history_: list[float] = []

    def fit(
        self,
        features: Any,
        labels: Any,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> Self:
        rows, y, names = self._prepare_fit(features, labels, feature_names)
        scaled, mean, std = standardize_rows(rows)
        rng = Random(self.seed)
        layer_sizes = [len(names), *self.hidden_dims, 1]
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            scale = sqrt(2.0 / fan_in) if fan_out > 1 else sqrt(1.0 / fan_in)
            self.weights_.append(_make_matrix(fan_in, fan_out, scale, rng))
            self.biases_.append([0.0 for _ in range(fan_out)])
        self.mean_ = mean
        self.std_ = std
        self.loss_history_ = []

        indices = list(range(len(scaled)))
        for _ in range(self.epochs):
            rng.shuffle(indices)
            epoch_loss = 0.0
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                weight_gradients = [
                    [[0.0 for _ in row] for row in layer] for layer in self.weights_
                ]
                bias_gradients = [[0.0 for _ in biases] for biases in self.biases_]
                batch_loss = 0.0
                for sample_index in batch:
                    probability, activations, derivative_masks = self._forward(
                        scaled[sample_index], rng, training=True
                    )
                    label = y[sample_index]
                    batch_loss += -(
                        label * _safe_log(probability)
                        + (1 - label) * _safe_log(1 - probability)
                    )
                    delta = [probability - label]
                    for layer_index in range(len(self.weights_) - 1, -1, -1):
                        previous_activation = activations[layer_index]
                        for output_index, delta_value in enumerate(delta):
                            for input_index, activation in enumerate(previous_activation):
                                weight_gradients[layer_index][output_index][input_index] += (
                                    delta_value * activation
                                )
                            bias_gradients[layer_index][output_index] += delta_value
                        if layer_index > 0:
                            propagated = [
                                sum(
                                    self.weights_[layer_index][output_index][input_index]
                                    * delta[output_index]
                                    for output_index in range(len(delta))
                                )
                                * derivative_masks[layer_index][input_index]
                                for input_index in range(len(previous_activation))
                            ]
                            delta = propagated
                self._apply_gradients(weight_gradients, bias_gradients, len(batch))
                epoch_loss += batch_loss
            self.loss_history_.append(epoch_loss / len(indices))
        self.is_fitted_ = True
        return self

    def _forward(
        self,
        row: list[float],
        rng: Random | None,
        training: bool,
    ) -> tuple[float, list[list[float]], dict[int, list[float]]]:
        activations: list[list[float]] = [list(row)]
        derivative_masks: dict[int, list[float]] = {}
        for layer_index in range(len(self.weights_) - 1):
            pre_activation = [
                _clip(
                    sum(
                        weight * activation
                        for weight, activation in zip(
                            self.weights_[layer_index][output_index],
                            activations[layer_index],
                            strict=True,
                        )
                    )
                    + self.biases_[layer_index][output_index]
                )
                for output_index in range(len(self.biases_[layer_index]))
            ]
            relu = [max(0.0, value) for value in pre_activation]
            derivative = [1.0 if value > 0.0 else 0.0 for value in pre_activation]
            if training and rng is not None and self.dropout > 0.0:
                scale = 1.0 / (1.0 - self.dropout)
                masks = [1.0 if rng.random() >= self.dropout else 0.0 for _ in relu]
                activated = [value * mask * scale for value, mask in zip(relu, masks, strict=True)]
                derivative = [
                    value * mask * scale
                    for value, mask in zip(derivative, masks, strict=True)
                ]
            else:
                activated = relu
            activations.append(activated)
            derivative_masks[layer_index + 1] = derivative

        output_layer = len(self.weights_) - 1
        output_logit = _clip(
            sum(
                weight * activation
                for weight, activation in zip(
                    self.weights_[output_layer][0], activations[output_layer], strict=True
                )
            )
            + self.biases_[output_layer][0]
        )
        return _sigmoid(output_logit), activations, derivative_masks

    def _apply_gradients(
        self,
        weight_gradients: list[list[list[float]]],
        bias_gradients: list[list[float]],
        batch_size: int,
    ) -> None:
        for layer_index, layer in enumerate(self.weights_):
            for output_index, weights in enumerate(layer):
                for input_index, weight in enumerate(weights):
                    gradient = weight_gradients[layer_index][output_index][input_index]
                    update = self.learning_rate * gradient / batch_size
                    layer[output_index][input_index] = _clip(weight - update, 10.0)
                bias = self.biases_[layer_index][output_index]
                bias_update = self.learning_rate * bias_gradients[layer_index][output_index]
                self.biases_[layer_index][output_index] = _clip(
                    bias - bias_update / batch_size, 10.0
                )

    def predict_proba(self, features: Any) -> list[float]:
        rows = self._prepare_predict(features)
        if not self.is_fitted_:
            raise ValueError("MLP must be fitted before prediction")
        scaled, _, _ = standardize_rows(rows, self.mean_, self.std_)
        rng = Random(self.seed)
        return [self._forward(row, rng, training=False)[0] for row in scaled]

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden_dims": list(self.hidden_dims),
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "dropout": self.dropout,
            "seed": self.seed,
            "n_features": len(self.mean_),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "model_type": self.model_type.value,
            "params": {
                "hidden_dims": list(self.hidden_dims),
                "epochs": self.epochs,
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "dropout": self.dropout,
                "seed": self.seed,
            },
            "feature_names": self.feature_names_,
            "weights": self.weights_,
            "biases": self.biases_,
            "mean": self.mean_,
            "std": self.std_,
            "loss_history": self.loss_history_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        model = cls(**state["params"])
        model.feature_names_ = state.get("feature_names")
        model.weights_ = [
            [[float(value) for value in row] for row in layer] for layer in state["weights"]
        ]
        model.biases_ = [[float(value) for value in row] for row in state["biases"]]
        model.mean_ = [float(value) for value in state["mean"]]
        model.std_ = [float(value) for value in state["std"]]
        model.loss_history_ = [float(value) for value in state.get("loss_history", [])]
        model.is_fitted_ = True
        return model


MODEL_REGISTRY: dict[str, type[BaselineModel]] = {
    ModelType.LOGISTIC_REGRESSION.value: LogisticRegressionBaseline,
    "logreg": LogisticRegressionBaseline,
    ModelType.RANDOM_FOREST.value: RandomForestBaseline,
    "rf": RandomForestBaseline,
    ModelType.MLP.value: MLPBaseline,
}


def build_baseline(model_type: ModelType | str, **kwargs: Any) -> BaselineModel:
    """Create an unfitted baseline by model type."""
    key = model_type.value if isinstance(model_type, ModelType) else str(model_type).lower()
    try:
        model_class = MODEL_REGISTRY[key]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"unknown model type {model_type!r}; supported: {supported}") from exc
    return model_class(**kwargs)


def train_baseline(
    model_type: ModelType | str,
    features: Any,
    labels: Any,
    feature_names: list[str] | tuple[str, ...] | None = None,
    **kwargs: Any,
) -> BaselineModel:
    """Build and fit one centralized baseline."""
    return build_baseline(model_type, **kwargs).fit(features, labels, feature_names)


def model_from_state(state: dict[str, Any]) -> BaselineModel:
    """Restore any baseline from a persisted state mapping."""
    model_type = state.get("model_type")
    key = str(model_type)
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unsupported persisted model type: {model_type!r}")
    return MODEL_REGISTRY[key].from_state(state)
