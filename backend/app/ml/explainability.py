"""Explainability wrapper with SHAP support and a deterministic fallback."""

from __future__ import annotations

from math import isfinite
from random import Random
from typing import Any

from backend.app.ml._arrays import as_probabilities, as_rows, resolve_feature_names
from backend.app.ml.baselines import RandomForestBaseline
from backend.app.schemas.model import ExplanationContribution, ModelExplanation

MAX_SAMPLES = 32
MAX_BACKGROUND = 64


def _load_shap() -> Any | None:
    try:
        import shap  # noqa: PLC0415
    except ImportError:
        return None
    return shap


def _to_lists(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_lists(item) for item in value]
    return value


def _dimension(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return 1 + max((_dimension(item) for item in value), default=0)
    return 0


def _select_positive_values(raw_values: Any) -> list[list[float]] | None:
    """Convert SHAP output to a ``n_samples x n_features`` matrix."""
    values = getattr(raw_values, "values", raw_values)
    if isinstance(values, (list, tuple)) and values and _dimension(values[0]) >= 2:
        values = values[-1]
    matrix = _to_lists(values)
    dimension = _dimension(matrix)
    if dimension == 1:
        matrix = [matrix]
    elif dimension == 3:
        matrix = [sample[-1] if isinstance(sample, (list, tuple)) else sample for sample in matrix]
    if _dimension(matrix) != 2:
        return None
    try:
        converted = [
            [float(value) for value in row]
            for row in matrix
            if isinstance(row, (list, tuple))
        ]
    except (TypeError, ValueError, OverflowError):
        return None
    if not converted or any(not isfinite(value) for row in converted for value in row):
        return None
    return converted


def _try_shap(
    model: Any,
    rows: list[list[float]],
    background_rows: list[list[float]],
    feature_names: list[str],
) -> tuple[list[float], list[str]] | None:
    shap = _load_shap()
    if shap is None:
        return None

    native_model = getattr(model, "shap_model_", None) or getattr(model, "native_model", None)
    if native_model is None and type(model).__module__.startswith("sklearn."):
        native_model = model
    if native_model is None:
        return None

    try:
        explainer = shap.Explainer(native_model, background_rows)
        raw_values = explainer(rows)
        matrix = _select_positive_values(raw_values)
    except Exception:
        return None
    if matrix is None or len(matrix) != len(rows):
        return None
    if any(len(row) != len(feature_names) for row in matrix):
        return None

    contributions = [
        sum(abs(row[index]) for row in matrix) / len(matrix)
        for index in range(len(feature_names))
    ]
    return contributions, ["SHAP values were computed by the compatible native model."]


def _try_rf_importance(
    model: Any,
    feature_names: list[str],
) -> tuple[list[float], list[str]] | None:
    if not isinstance(model, RandomForestBaseline):
        return None
    try:
        contributions = model.feature_importances()
    except Exception:
        return None
    if len(contributions) != len(feature_names):
        return None
    return contributions, [
        "Random forest importance uses Gini gain accumulated from the fitted trees."
    ]


def _permutation_fallback(
    model: Any,
    rows: list[list[float]],
    background_rows: list[list[float]],
    feature_names: list[str],
    seed: int,
) -> list[float]:
    baseline = as_probabilities(model.predict_proba(rows))
    rng = Random(seed)
    contributions: list[float] = []

    for column in range(len(feature_names)):
        background_values = [row[column] for row in background_rows]
        deltas: list[float] = []
        for row_index, row in enumerate(rows):
            perturbed = [list(row)]
            perturbed[0][column] = background_values[rng.randrange(len(background_values))]
            replacement_probability = as_probabilities(model.predict_proba(perturbed))[0]
            deltas.append(abs(replacement_probability - baseline[row_index]))
        contributions.append(sum(deltas) / len(deltas))
    return contributions


def _aggregate_feature_values(rows: list[list[float]]) -> list[float]:
    return [
        sum(abs(row[index]) for row in rows) / len(rows)
        for index in range(len(rows[0]))
    ]


def explain_model(
    model: Any,
    features: Any,
    *,
    model_id: str | None = None,
    feature_names: list[str] | tuple[str, ...] | None = None,
    background_features: Any | None = None,
    max_samples: int = MAX_SAMPLES,
    max_background: int = MAX_BACKGROUND,
    seed: int = 42,
) -> ModelExplanation:
    """Explain global model behavior without exposing patient inputs to agents.

    SHAP is used for compatible native models, Gini importance for the in-repo random
    forest and deterministic permutation importance otherwise.
    ``ExplanationContribution.value`` is an aggregate mean absolute feature magnitude.
    Local contributions are intentionally empty: they would contain input-derived values
    that must not be forwarded to agent or LLM layers.
    """
    if max_samples < 1 or max_background < 1:
        raise ValueError("max_samples and max_background must be positive")

    rows, inferred_names = as_rows(features, feature_names)
    if not rows:
        raise ValueError("features must contain at least one row")
    names = resolve_feature_names(inferred_names, len(rows[0]))
    sampled_rows = rows[:max_samples]

    if background_features is None:
        background_rows = sampled_rows[:max_background]
    else:
        background_rows, _ = as_rows(background_features, feature_names)
        if not background_rows:
            raise ValueError("background features must contain at least one row")
        background_rows = background_rows[:max_background]
        if len(background_rows[0]) != len(names):
            raise ValueError("background features do not match the model feature width")

    shap_result = _try_shap(model, sampled_rows, background_rows, names)
    rf_result = None if shap_result is not None else _try_rf_importance(model, names)
    limitations = [
        "Contributions are associational and must not be interpreted as causal effects.",
        "Global importance is computed from the supplied held-out population only.",
        "Local contributions are omitted so patient inputs are not exposed to agents.",
    ]
    if shap_result is not None:
        contributions, notes = shap_result
        limitations.extend(notes)
        method = "shap"
    elif rf_result is not None:
        contributions, notes = rf_result
        limitations.extend(notes)
        limitations.append("SHAP was unavailable or incompatible for this forest model.")
        method = "rf_impurity_importance"
    else:
        try:
            contributions = _permutation_fallback(
                model, sampled_rows, background_rows, names, seed
            )
        except Exception as exc:
            raise ValueError(f"model could not produce an explanation: {exc}") from exc
        limitations.append(
            "SHAP was unavailable or incompatible; deterministic permutation importance "
            "was used instead because no compatible native explainer was available."
        )
        method = "permutation_fallback"

    aggregate_values = _aggregate_feature_values(sampled_rows)
    global_importance = [
        ExplanationContribution(feature=name, value=value, contribution=contribution)
        for name, value, contribution in zip(names, aggregate_values, contributions, strict=True)
    ]
    global_importance.sort(key=lambda item: item.contribution, reverse=True)
    return ModelExplanation(
        model_id=model_id or str(getattr(model, "name", "unknown_model")),
        method=method,
        global_importance=global_importance,
        local_contributions=[],
        limitations=limitations,
        causal_claim=False,
    )
