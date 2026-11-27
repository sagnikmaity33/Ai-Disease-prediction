"""Data quality checks and shared-schema report construction."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from backend.app.data.generator import GENERATOR_NOTES, GENERATOR_VERSION
from backend.app.data.schema import (
    CONTINUOUS_FEATURES,
    DATA_COLUMNS,
    FEATURE_NAMES,
    SCHEMA_HASH,
    TARGET_COLUMN,
    Dataset,
    class_counts,
    observed_dtype,
    validate_dataset,
)
from backend.app.schemas.common import Finding
from backend.app.schemas.dataset import (
    ColumnProfile,
    DataQualityReport,
    DatasetMetadata,
)
from backend.app.utils.enums import DatasetStatus, Severity

SYNTHETIC_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
OUTLIER_IQR_MULTIPLIER = 1.5
IMBALANCE_WARNING_RATIO = 0.2


@dataclass(frozen=True)
class OutlierReport:
    """IQR-based outlier counts for continuous features only."""

    counts: dict[str, int]
    bounds: dict[str, tuple[float, float]]

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def detect_outliers(rows: Dataset) -> OutlierReport:
    """Flag continuous-feature outliers using the 1.5*IQR rule.

    Categorical UCI codes are deliberately excluded: a rare code is not an outlier.
    """
    counts: dict[str, int] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name in CONTINUOUS_FEATURES:
        values = [
            float(row[name])
            for row in rows
            if isinstance(row.get(name), (int, float))
            and not isinstance(row.get(name), bool)
            and math.isfinite(float(row[name]))
        ]
        if not values:
            counts[name] = 0
            bounds[name] = (0.0, 0.0)
            continue
        q1 = _quantile(values, 0.25)
        q3 = _quantile(values, 0.75)
        iqr = q3 - q1
        lower_bound = q1 - OUTLIER_IQR_MULTIPLIER * iqr
        upper_bound = q3 + OUTLIER_IQR_MULTIPLIER * iqr
        bounds[name] = (round(lower_bound, 4), round(upper_bound, 4))
        counts[name] = sum(1 for value in values if value < lower_bound or value > upper_bound)
    return OutlierReport(counts=counts, bounds=bounds)


def duplicate_row_count(rows: Dataset) -> int:
    """Count exact duplicate data rows, ignoring the synthetic row identifier."""
    keys = [tuple(row.get(name) for name in DATA_COLUMNS) for row in rows]
    return len(keys) - len(set(keys))


def _rounded_statistic(
    values: list[float],
    statistic: Callable[[list[float]], float],
) -> float | None:
    if not values:
        return None
    return round(float(statistic(values)), 6)


def _column_profiles(rows: Dataset) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    validation = validate_dataset(rows)
    row_count = len(rows)
    for name in DATA_COLUMNS:
        present = [row.get(name) for row in rows if row.get(name) is not None]
        numeric = [
            float(value)
            for value in present
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ]
        profiles.append(
            ColumnProfile(
                name=name,
                dtype=observed_dtype(rows, name),
                missing_count=validation.missing_counts.get(name, 0),
                missing_ratio=(
                    validation.missing_counts.get(name, 0) / row_count if row_count else 0.0
                ),
                unique_count=len({str(value) for value in present}),
                invalid_count=(
                    validation.invalid_counts.get(name, 0) + validation.type_errors.get(name, 0)
                ),
                minimum=_rounded_statistic(numeric, min),
                maximum=_rounded_statistic(numeric, max),
                mean=_rounded_statistic(numeric, statistics.fmean),
                std=_rounded_statistic(numeric, statistics.stdev) if len(numeric) > 1 else None,
            )
        )
    return profiles


def _build_findings(
    rows: Dataset,
    *,
    missing_total: int,
    missing_counts: dict[str, int],
    invalid_total: int,
    invalid_counts: dict[str, int],
    type_errors: dict[str, int],
    duplicates: int,
    outliers: OutlierReport,
    schema_valid: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    row_count = len(rows)

    if not schema_valid:
        findings.append(
            Finding(
                title="Schema validation failed",
                severity=Severity.HIGH,
                detail=(
                    "Required columns, dtypes, ranges or row identifiers "
                    "do not match the contract."
                ),
                evidence={
                    "invalid_counts": invalid_counts,
                    "type_errors": type_errors,
                    "missing_counts": missing_counts,
                },
                recommendation="Regenerate the dataset or repair rows before any experiment.",
            )
        )
    if missing_total:
        findings.append(
            Finding(
                title="Missing values detected",
                severity=Severity.HIGH,
                detail="Missing cells are not permitted by the synthetic dataset contract.",
                evidence={"total": missing_total, "by_column": missing_counts},
                recommendation="Impute only on training partitions after the held-out split.",
            )
        )
    if invalid_total:
        findings.append(
            Finding(
                title="Invalid values detected",
                severity=Severity.HIGH,
                detail="Values outside declared ranges or with invalid dtypes were found.",
                evidence={"total": invalid_total, "by_column": invalid_counts},
                recommendation="Drop or correct invalid rows before partitioning.",
            )
        )
    if duplicates:
        findings.append(
            Finding(
                title="Exact duplicate rows detected",
                severity=Severity.MEDIUM,
                detail="Duplicate feature/label rows can leak across train and test partitions.",
                evidence={"duplicates": duplicates, "row_count": row_count},
                recommendation="Deduplicate before splitting.",
            )
        )
    if outliers.total:
        severity = (
            Severity.MEDIUM
            if row_count and outliers.total / row_count > 0.05
            else Severity.LOW
        )
        findings.append(
            Finding(
                title="Potential outliers in continuous features",
                severity=severity,
                detail=(
                    "IQR rule (1.5x) applied to continuous features; "
                    "categorical codes excluded."
                ),
                evidence={
                    "counts": outliers.counts,
                    "bounds": {name: list(bounds) for name, bounds in outliers.bounds.items()},
                    "total": outliers.total,
                },
            )
        )

    class_distribution = class_counts(rows)
    total_labels = sum(class_distribution.values())
    if total_labels:
        minority_ratio = min(class_distribution.values()) / total_labels
        if minority_ratio < IMBALANCE_WARNING_RATIO:
            findings.append(
                Finding(
                    title="Class imbalance",
                    severity=Severity.MEDIUM,
                    detail="The minority class is below 20% of labelled rows.",
                    evidence={"class_distribution": class_distribution},
                    recommendation="Stratify splits and report class-sensitive metrics.",
                )
            )

    if schema_valid:
        findings.append(
            Finding(
                title="Schema validation passed",
                severity=Severity.INFO,
                detail=(
                    "All required columns have permitted dtypes, ranges "
                    "and unique row identifiers."
                ),
                evidence={"row_count": row_count, "column_count": len(DATA_COLUMNS)},
                recommendation=None,
            )
        )
    return findings


def build_data_quality_report(rows: Dataset, dataset_id: str) -> DataQualityReport:
    """Build a deterministic DataQualityReport from the shared schema."""
    validation = validate_dataset(rows)
    duplicates = duplicate_row_count(rows)
    outliers = detect_outliers(rows)
    missing_total = sum(validation.missing_counts.values())
    invalid_total = validation.invalid_total
    findings = _build_findings(
        rows,
        missing_total=missing_total,
        missing_counts=validation.missing_counts,
        invalid_total=invalid_total,
        invalid_counts=validation.invalid_counts,
        type_errors=validation.type_errors,
        duplicates=duplicates,
        outliers=outliers,
        schema_valid=validation.valid,
    )
    return DataQualityReport(
        dataset_id=dataset_id,
        row_count=len(rows),
        column_count=len(DATA_COLUMNS),
        feature_names=list(FEATURE_NAMES),
        target_column=TARGET_COLUMN,
        class_distribution=class_counts(rows),
        duplicates=duplicates,
        missing_values_total=missing_total,
        invalid_values_total=invalid_total,
        schema_valid=validation.valid,
        columns=_column_profiles(rows),
        findings=findings,
        created_at=SYNTHETIC_EPOCH,
    )


def build_dataset_metadata(rows: Dataset, dataset_id: str) -> DatasetMetadata:
    """Build deterministic dataset metadata using the shared schema."""
    schema_valid = validate_dataset(rows).valid
    return DatasetMetadata(
        id=dataset_id,
        name="Synthetic Heart Disease (UCI schema)",
        source="synthetic",
        version=GENERATOR_VERSION,
        schema_hash=SCHEMA_HASH,
        row_count=len(rows),
        feature_count=len(FEATURE_NAMES),
        target_column=TARGET_COLUMN,
        status=DatasetStatus.VALIDATED if schema_valid else DatasetStatus.FAILED,
        notes=GENERATOR_NOTES,
        created_at=SYNTHETIC_EPOCH,
    )
