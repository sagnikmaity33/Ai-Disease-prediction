"""Column contracts and validation for the synthetic heart-disease dataset."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

from backend.app.schemas.dataset import FeatureSchema
from backend.app.utils.exceptions import DataQualityError

type RowValue = int | float | str | None
type Row = dict[str, RowValue]
type Dataset = list[Row]

ROW_ID_COLUMN = "row_id"
TARGET_COLUMN = "target"
DEFAULT_ROW_COUNT = 3000
DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.2

FEATURE_SCHEMAS: tuple[FeatureSchema, ...] = (
    FeatureSchema(
        name="age",
        dtype="int64",
        role="numerical",
        minimum=29,
        maximum=77,
        description="Simulated age in years, following the UCI Cleveland value range.",
    ),
    FeatureSchema(
        name="sex",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=1,
        description="Simulated binary sex code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="cp",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=3,
        description="Simulated chest-pain category code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="trestbps",
        dtype="int64",
        role="numerical",
        minimum=94,
        maximum=200,
        description="Simulated resting blood pressure value, in the UCI value range.",
    ),
    FeatureSchema(
        name="chol",
        dtype="int64",
        role="numerical",
        minimum=126,
        maximum=564,
        description="Simulated serum cholesterol value, in the UCI value range.",
    ),
    FeatureSchema(
        name="fbs",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=1,
        description="Simulated fasting blood sugar code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="restecg",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=2,
        description="Simulated resting ECG category code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="thalach",
        dtype="int64",
        role="numerical",
        minimum=71,
        maximum=202,
        description="Simulated maximum heart rate value, in the UCI value range.",
    ),
    FeatureSchema(
        name="exang",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=1,
        description="Simulated exercise-induced angina code from the UCI schema.",
    ),
    FeatureSchema(
        name="oldpeak",
        dtype="float64",
        role="numerical",
        minimum=0,
        maximum=6.2,
        description="Simulated ST depression value, rounded to one decimal place.",
    ),
    FeatureSchema(
        name="slope",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=2,
        description="Simulated slope category code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="ca",
        dtype="int64",
        role="categorical",
        minimum=0,
        maximum=4,
        description="Simulated vessel-count code from the UCI Cleveland schema.",
    ),
    FeatureSchema(
        name="thal",
        dtype="int64",
        role="categorical",
        minimum=1,
        maximum=3,
        description="Simulated thalassemia category code from the UCI Cleveland schema.",
    ),
)

TARGET_SCHEMA = FeatureSchema(
    name=TARGET_COLUMN,
    dtype="int64",
    role="target",
    minimum=0,
    maximum=1,
    description="Simulated binary label; 1 indicates the synthetic positive class.",
)

DATA_SCHEMAS: tuple[FeatureSchema, ...] = FEATURE_SCHEMAS + (TARGET_SCHEMA,)
FEATURE_NAMES: tuple[str, ...] = tuple(schema.name for schema in FEATURE_SCHEMAS)
DATA_COLUMNS: tuple[str, ...] = tuple(schema.name for schema in DATA_SCHEMAS)
CSV_COLUMNS: tuple[str, ...] = (ROW_ID_COLUMN, *DATA_COLUMNS)
INT_COLUMNS: frozenset[str] = frozenset(
    (ROW_ID_COLUMN, *(schema.name for schema in DATA_SCHEMAS if schema.dtype == "int64"))
)
FLOAT_COLUMNS: frozenset[str] = frozenset(
    schema.name for schema in DATA_SCHEMAS if schema.dtype == "float64"
)
CONTINUOUS_FEATURES: tuple[str, ...] = ("age", "trestbps", "chol", "thalach", "oldpeak")

_SCHEMA_PAYLOAD = json.dumps(
    [schema.model_dump(mode="json") for schema in DATA_SCHEMAS],
    sort_keys=True,
    separators=(",", ":"),
)
SCHEMA_HASH = hashlib.sha256(_SCHEMA_PAYLOAD.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ValidationResult:
    """Deterministic validation outcome; counts are keyed by column name."""

    missing_columns: tuple[str, ...]
    unexpected_columns: tuple[str, ...]
    type_errors: dict[str, int]
    invalid_counts: dict[str, int]
    missing_counts: dict[str, int]
    row_id_error: str | None = None

    @property
    def valid(self) -> bool:
        return (
            not self.missing_columns
            and not self.unexpected_columns
            and not any(self.type_errors.values())
            and not any(self.invalid_counts.values())
            and self.row_id_error is None
        )

    @property
    def invalid_total(self) -> int:
        return sum(self.invalid_counts.values()) + sum(self.type_errors.values())


def _is_finite_number(value: RowValue) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_dataset(rows: Dataset, *, raise_on_error: bool = False) -> ValidationResult:
    """Validate required columns, dtypes, ranges, missing cells and row identifiers."""
    row_count = len(rows)
    missing_columns: list[str] = []
    missing_counts: dict[str, int] = {}
    invalid_counts: dict[str, int] = {}
    type_errors: dict[str, int] = {}

    observed_columns = set()
    for row in rows:
        observed_columns.update(row.keys())

    allowed_columns = set(CSV_COLUMNS)
    unexpected_columns = tuple(sorted(observed_columns - allowed_columns))

    for schema in DATA_SCHEMAS:
        name = schema.name
        missing_counts[name] = 0
        invalid_counts[name] = 0
        if name not in observed_columns:
            missing_columns.append(name)
            missing_counts[name] = row_count
            invalid_counts[name] = row_count
            continue

        for row in rows:
            value = row.get(name)
            if value is None:
                missing_counts[name] += 1
                if not schema.missing_allowed:
                    invalid_counts[name] += 1
                continue
            if not _is_finite_number(value):
                type_errors[name] = type_errors.get(name, 0) + 1
                continue

            numeric = float(value)
            if schema.dtype == "int64" and not numeric.is_integer():
                type_errors[name] = type_errors.get(name, 0) + 1
                continue
            out_of_range = (
                schema.minimum is not None and numeric < schema.minimum
            ) or (schema.maximum is not None and numeric > schema.maximum)
            if out_of_range:
                invalid_counts[name] += 1

    row_id_error = _validate_row_ids(rows)
    result = ValidationResult(
        missing_columns=tuple(missing_columns),
        unexpected_columns=unexpected_columns,
        type_errors=dict(sorted(type_errors.items())),
        invalid_counts=dict(sorted(invalid_counts.items())),
        missing_counts=dict(sorted(missing_counts.items())),
        row_id_error=row_id_error,
    )
    if raise_on_error and not result.valid:
        error = DataQualityError("Dataset failed schema validation")
        error.details = {
            "missing_columns": list(result.missing_columns),
            "unexpected_columns": list(result.unexpected_columns),
            "type_errors": result.type_errors,
            "invalid_counts": result.invalid_counts,
            "missing_counts": result.missing_counts,
            "row_id_error": result.row_id_error,
        }
        raise error
    return result


def _validate_row_ids(rows: Dataset) -> str | None:
    present = [ROW_ID_COLUMN in row for row in rows]
    if any(present) and not all(present):
        return "row_id is present on only some rows"
    if not any(present):
        return None

    values = [row[ROW_ID_COLUMN] for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        return "row_id values must be integers"
    if len(set(values)) != len(values):
        return "row_id values must be unique"
    return None


def row_ids(rows: Dataset) -> list[int]:
    """Return row identifiers in dataset order."""
    values = [row.get(ROW_ID_COLUMN) for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise DataQualityError("row_id must be an integer on every row")
    return [
        int(value)
        for value in values
        if isinstance(value, int) and not isinstance(value, bool)
    ]


def sort_by_row_id(rows: Dataset) -> Dataset:
    """Return a copy of rows sorted by stable synthetic row identifier."""
    return sorted(rows, key=lambda row: int(row[ROW_ID_COLUMN]))


def feature_key(row: Row) -> tuple[RowValue, ...]:
    """Return the tuple used for exact-duplicate and split-leakage checks."""
    return tuple(row.get(name) for name in FEATURE_NAMES)


def class_counts(rows: Dataset) -> dict[str, int]:
    """Return JSON-safe binary class counts with both keys always present."""
    counts = {"0": 0, "1": 0}
    for row in rows:
        label = row.get(TARGET_COLUMN)
        key = str(label)
        counts[key] = counts.get(key, 0) + 1
    return counts


def dataset_id_for(seed: int, row_count: int) -> str:
    """Build a deterministic dataset identifier for a generator configuration."""
    return f"ds_synheart_{seed}_{row_count}_{SCHEMA_HASH[:12]}"


def observed_dtype(rows: Dataset, column: str) -> Literal["int64", "float64", "object"]:
    """Infer a simple dtype label from observed values."""
    values = [row.get(column) for row in rows if row.get(column) is not None]
    if not values:
        return "object"
    if all(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        return "object"
    if any(isinstance(value, float) and not float(value).is_integer() for value in values):
        return "float64"
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return "int64"
    return "float64"
