"""Dependency-free conversion helpers for array-like training data.

The model lane accepts plain Python sequences, mappings of columns and objects that
expose ``to_numpy`` (for example pandas DataFrames when pandas is installed).  The
converters intentionally do not import numpy or pandas so the core ML code works in
a minimal CPU-only environment.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

NumberSequence = list[float]


def _to_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must contain numeric values") from exc
    if not isfinite(number):
        raise ValueError(f"{field} must contain finite values")
    return number


def _is_sequence(value: Any) -> bool:
    return (
        not isinstance(value, (str, bytes))
        and hasattr(value, "__len__")
        and hasattr(value, "__getitem__")
    )


def _is_scalar(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _as_flat_values(values: Any, field: str) -> NumberSequence:
    if _is_scalar(values):
        raise ValueError(f"{field} must be a one-dimensional sequence")
    if not _is_sequence(values):
        raise ValueError(f"{field} must be a one-dimensional sequence")
    if len(values) == 0:
        return []

    flattened: NumberSequence = []
    for index, item in enumerate(values):
        if _is_scalar(item):
            flattened.append(_to_float(item, f"{field}[{index}]"))
            continue
        if _is_sequence(item) and len(item) == 1:
            flattened.append(_to_float(item[0], f"{field}[{index}][0]"))
            continue
        raise ValueError(f"{field} must be a one-dimensional sequence")
    return flattened


def as_rows(features: Any, feature_names: list[str] | tuple[str, ...] | None = None) -> tuple[
    list[list[float]], list[str] | None
]:
    """Convert supported feature containers to finite float rows."""
    if features is None:
        raise ValueError("features must not be None")

    provided_names = list(feature_names) if feature_names is not None else None

    if isinstance(features, Mapping):
        if not features:
            raise ValueError("features must contain at least one column")
        names = [str(name) for name in features.keys()]
        columns = [
            _as_flat_values(column, f"features[{name!r}]") for name, column in features.items()
        ]
        row_count = len(columns[0])
        if any(len(column) != row_count for column in columns):
            raise ValueError("all feature columns must have the same length")
        rows = [[column[index] for column in columns] for index in range(row_count)]
        return rows, names

    columns_attr = getattr(features, "columns", None)
    inferred_names = provided_names
    if inferred_names is None and columns_attr is not None and _is_sequence(columns_attr):
        inferred_names = [str(name) for name in columns_attr]

    to_numpy = getattr(features, "to_numpy", None)
    if callable(to_numpy):
        raw = to_numpy()
        return as_rows(raw, inferred_names)

    if not _is_sequence(features):
        raise ValueError("features must be a sequence of rows or a mapping of columns")
    if len(features) == 0:
        return [], inferred_names

    rows: list[list[float]] = []
    expected_width: int | None = None
    for row_index, row in enumerate(features):
        if _is_scalar(row):
            width = 1
            converted = [_to_float(row, f"features[{row_index}]")]
        elif _is_sequence(row):
            converted = [
                _to_float(value, f"features[{row_index}][{column_index}]")
                for column_index, value in enumerate(row)
            ]
            width = len(converted)
        else:
            raise ValueError("features must contain numeric rows")
        if width == 0:
            raise ValueError("each feature row must contain at least one value")
        if expected_width is None:
            expected_width = width
        elif width != expected_width:
            raise ValueError("all feature rows must have the same width")
        rows.append(converted)

    return rows, inferred_names


def as_labels(labels: Any) -> list[int]:
    """Convert binary targets to ``0``/``1`` integers."""
    values = _as_flat_values(labels, "labels")
    converted: list[int] = []
    for index, value in enumerate(values):
        if value not in (0.0, 1.0):
            raise ValueError(f"labels[{index}] must be binary (0 or 1)")
        converted.append(int(value))
    return converted


def as_probabilities(probabilities: Any) -> list[float]:
    """Validate a sequence of probabilities in the closed ``[0, 1]`` interval."""
    values = _as_flat_values(probabilities, "probabilities")
    for index, value in enumerate(values):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"probabilities[{index}] must be between 0 and 1")
    return values


def resolve_feature_names(
    feature_names: list[str] | tuple[str, ...] | None,
    n_features: int,
) -> list[str]:
    """Return stable names for ``n_features`` columns."""
    if feature_names is None:
        return [f"feature_{index}" for index in range(n_features)]
    names = [str(name) for name in feature_names]
    if len(names) != n_features:
        raise ValueError(f"expected {n_features} feature names, got {len(names)}")
    return names


def require_binary_labels(labels: list[int], *, require_both_classes: bool = False) -> None:
    """Validate labels after conversion."""
    if not labels:
        raise ValueError("labels must not be empty")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary (0 or 1)")
    if require_both_classes and len(set(labels)) != 2:
        raise ValueError("training labels must contain both classes")


def standardize_rows(
    rows: list[list[float]],
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> tuple[list[list[float]], list[float], list[float]]:
    """Fit or apply z-score standardization with zero-variance columns left intact."""
    if not rows:
        if mean is None or std is None:
            raise ValueError("cannot standardize an empty dataset")
        return [], list(mean), list(std)
    n_features = len(rows[0])
    if mean is None or std is None:
        mean = [
            sum(row[column] for row in rows) / len(rows) for column in range(n_features)
        ]
        std = [
            (
                sum((row[column] - mean[column]) ** 2 for row in rows) / len(rows)
            )
            ** 0.5
            for column in range(n_features)
        ]
        std = [value if value > 0.0 else 1.0 for value in std]
    if len(mean) != n_features or len(std) != n_features:
        raise ValueError("standardization parameters do not match the feature width")
    transformed = [
        [
            (row[column] - mean[column]) / std[column]
            for column in range(n_features)
        ]
        for row in rows
    ]
    return transformed, list(mean), list(std)
