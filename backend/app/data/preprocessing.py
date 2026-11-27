"""Train-only feature scaling helpers for downstream model lanes."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from backend.app.data.schema import (
    FEATURE_NAMES,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    Dataset,
    Row,
    validate_dataset,
)


@dataclass(frozen=True)
class FeatureStandardizer:
    """Deterministic mean/std scaler fitted exclusively on training rows."""

    means: dict[str, float]
    scales: dict[str, float]
    fitted_on_rows: int

    def transform(self, rows: Dataset) -> Dataset:
        """Return copies of rows with scaled feature values; label and row_id are preserved."""
        transformed: Dataset = []
        for row in rows:
            scaled: Row = dict(row)
            for name in FEATURE_NAMES:
                scaled[name] = (float(row[name]) - self.means[name]) / self.scales[name]
            transformed.append(scaled)
        return transformed


def fit_feature_standardizer(train_rows: Dataset) -> FeatureStandardizer:
    """Fit scaling statistics from training rows only, never from holdout or client test rows."""
    validate_dataset(train_rows, raise_on_error=True)
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for name in FEATURE_NAMES:
        values = [float(row[name]) for row in train_rows]
        mean = statistics.fmean(values)
        std = statistics.pstdev(values) if len(values) > 1 else 0.0
        means[name] = round(mean, 12)
        scales[name] = round(std, 12) if std > 0 else 1.0
    return FeatureStandardizer(means=means, scales=scales, fitted_on_rows=len(train_rows))


def feature_matrix(
    rows: Dataset,
    standardizer: FeatureStandardizer | None = None,
) -> tuple[list[list[float]], list[int]]:
    """Return X/y arrays in canonical feature order without fitting anything."""
    source = standardizer.transform(rows) if standardizer is not None else rows
    features = [[float(row[name]) for name in FEATURE_NAMES] for row in source]
    labels = [int(row[TARGET_COLUMN]) for row in source]
    return features, labels


def with_row_ids(features: list[list[float]], row_ids: list[int]) -> list[dict[str, float | int]]:
    """Attach stable row identifiers to an externally produced feature matrix."""
    return [
        {ROW_ID_COLUMN: row_id, **dict(zip(FEATURE_NAMES, values, strict=True))}
        for row_id, values in zip(row_ids, features, strict=True)
    ]
