"""Persistence and loading for deterministic dataset artifacts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from backend.app.data.generator import generate_synthetic_dataset
from backend.app.data.partitioning import (
    PartitionResult,
    assert_no_split_leakage,
    partition_dataset,
)
from backend.app.data.quality import build_data_quality_report, build_dataset_metadata
from backend.app.data.schema import (
    CSV_COLUMNS,
    DATA_SCHEMAS,
    DEFAULT_ROW_COUNT,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    FLOAT_COLUMNS,
    INT_COLUMNS,
    ROW_ID_COLUMN,
    Row,
    dataset_id_for,
    sort_by_row_id,
    validate_dataset,
)
from backend.app.schemas.dataset import DataQualityReport, DatasetMetadata, PartitionMetadata
from backend.app.utils.enums import ClientId, PartitionStrategy
from backend.app.utils.exceptions import DataQualityError, InputValidationError

DEFAULT_DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets"
DATASET_BASENAME = "heart_disease_synthetic"


@dataclass(frozen=True)
class DatasetArtifactPaths:
    """All files emitted by the data pipeline for one generator configuration."""

    root: Path
    dataset_csv: Path
    train_csv: Path
    test_csv: Path
    quality_report_json: Path
    metadata_json: Path
    schema_json: Path
    partitions: dict[PartitionStrategy, dict[ClientId, Path]]
    partition_metadata: dict[PartitionStrategy, Path]

    def expected_files(self) -> tuple[Path, ...]:
        files = [
            self.dataset_csv,
            self.train_csv,
            self.test_csv,
            self.quality_report_json,
            self.metadata_json,
            self.schema_json,
        ]
        for strategy in PartitionStrategy:
            files.append(self.partition_metadata[strategy])
            files.extend(self.partitions[strategy].values())
        return tuple(files)


def artifact_paths(root: Path = DEFAULT_DATASETS_DIR) -> DatasetArtifactPaths:
    """Return the fixed artifact layout under a datasets directory."""
    partitions: dict[PartitionStrategy, dict[ClientId, Path]] = {}
    partition_metadata: dict[PartitionStrategy, Path] = {}
    for strategy in PartitionStrategy:
        strategy_dir = root / "partitions" / strategy.value
        partitions[strategy] = {
            client_id: strategy_dir / f"{client_id.value}.csv" for client_id in ClientId
        }
        partition_metadata[strategy] = strategy_dir / "partition_metadata.json"
    return DatasetArtifactPaths(
        root=root,
        dataset_csv=root / f"{DATASET_BASENAME}.csv",
        train_csv=root / f"{DATASET_BASENAME}_train.csv",
        test_csv=root / f"{DATASET_BASENAME}_test.csv",
        quality_report_json=root / "data_quality_report.json",
        metadata_json=root / "dataset_metadata.json",
        schema_json=root / "feature_schema.json",
        partitions=partitions,
        partition_metadata=partition_metadata,
    )


def write_rows_csv(path: Path, rows: list[Row]) -> None:
    """Write rows with stable row identifiers as the first column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {name: "" if row.get(name) is None else row.get(name) for name in CSV_COLUMNS}
            )


def read_rows_csv(path: Path) -> list[Row]:
    """Read generated CSV rows, restoring declared dtypes and empty cells as None."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[Row] = []
        for raw in reader:
            row: Row = {}
            for name, value in raw.items():
                if name is None or value is None:
                    continue
                if value == "":
                    row[name] = None
                elif name in INT_COLUMNS:
                    try:
                        row[name] = int(value)
                    except ValueError:
                        row[name] = value
                elif name in FLOAT_COLUMNS:
                    try:
                        row[name] = float(value)
                    except ValueError:
                        row[name] = value
                else:
                    row[name] = value
            rows.append(row)
    return rows


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_model_json(path: Path, model: BaseModel) -> None:
    """Serialize a Pydantic model deterministically for agent-safe metadata."""
    _write_json(path, model.model_dump(mode="json"))


def generate_dataset_artifacts(
    output_dir: Path = DEFAULT_DATASETS_DIR,
    *,
    seed: int = DEFAULT_SEED,
    row_count: int = DEFAULT_ROW_COUNT,
    test_size: float = DEFAULT_TEST_SIZE,
) -> DatasetArtifactPaths:
    """Generate, validate, split and persist the full synthetic dataset artifact set."""
    if not 0.0 < test_size < 1.0:
        raise InputValidationError("test_size must be between 0 and 1")

    dataset_id = dataset_id_for(seed, row_count)
    rows = generate_synthetic_dataset(row_count=row_count, seed=seed)
    report = build_data_quality_report(rows, dataset_id)
    if not report.schema_valid:
        raise DataQualityError("Generated dataset failed schema validation")
    metadata = build_dataset_metadata(rows, dataset_id)
    paths = artifact_paths(output_dir)
    paths.root.mkdir(parents=True, exist_ok=True)

    iid_result = partition_dataset(rows, PartitionStrategy.IID, seed=seed, test_size=test_size)
    write_rows_csv(paths.dataset_csv, rows)
    write_rows_csv(paths.train_csv, iid_result.train_rows())
    write_rows_csv(paths.test_csv, iid_result.test)
    write_model_json(paths.quality_report_json, report)
    write_model_json(paths.metadata_json, metadata)
    _write_json(
        paths.schema_json,
        [schema.model_dump(mode="json") for schema in DATA_SCHEMAS],
    )

    for strategy in PartitionStrategy:
        result = (
            iid_result
            if strategy is PartitionStrategy.IID
            else partition_dataset(rows, strategy, seed=seed, test_size=test_size)
        )
        assert_no_split_leakage(result.train_rows(), result.test, result.train)
        for client_id in ClientId:
            write_rows_csv(paths.partitions[strategy][client_id], result.train[client_id])
        write_model_json(paths.partition_metadata[strategy], result.metadata)
    return paths


def ensure_dataset_artifacts(
    output_dir: Path = DEFAULT_DATASETS_DIR,
    *,
    seed: int = DEFAULT_SEED,
    row_count: int = DEFAULT_ROW_COUNT,
    test_size: float = DEFAULT_TEST_SIZE,
) -> DatasetArtifactPaths:
    """Reuse matching artifacts; regenerate if files are missing or stale."""
    paths = artifact_paths(output_dir)
    if all(path.is_file() for path in paths.expected_files()):
        try:
            metadata = DatasetMetadata.model_validate_json(
                paths.metadata_json.read_text(encoding="utf-8")
            )
            partition = PartitionMetadata.model_validate_json(
                paths.partition_metadata[PartitionStrategy.IID].read_text(encoding="utf-8")
            )
        except (OSError, ValueError, ValidationError):
            pass
        else:
            if (
                metadata.id == dataset_id_for(seed, row_count)
                and partition.seed == seed
                and partition.test_size == test_size
                and partition.strategy is PartitionStrategy.IID
            ):
                return paths
    return generate_dataset_artifacts(
        output_dir, seed=seed, row_count=row_count, test_size=test_size
    )


def load_dataset_rows(output_dir: Path = DEFAULT_DATASETS_DIR) -> list[Row]:
    """Load the full generated dataset."""
    rows = read_rows_csv(artifact_paths(output_dir).dataset_csv)
    validate_dataset(rows, raise_on_error=True)
    return rows


def load_quality_report(output_dir: Path = DEFAULT_DATASETS_DIR) -> DataQualityReport:
    """Load the agent-safe DataQualityReport."""
    return DataQualityReport.model_validate_json(
        artifact_paths(output_dir).quality_report_json.read_text(encoding="utf-8")
    )


def load_dataset_metadata(output_dir: Path = DEFAULT_DATASETS_DIR) -> DatasetMetadata:
    """Load dataset metadata for experiment registration."""
    return DatasetMetadata.model_validate_json(
        artifact_paths(output_dir).metadata_json.read_text(encoding="utf-8")
    )


def load_partition_artifacts(
    output_dir: Path = DEFAULT_DATASETS_DIR,
    strategy: PartitionStrategy | str = PartitionStrategy.IID,
) -> PartitionResult:
    """Load one strategy's client partitions plus the shared holdout set."""
    resolved = PartitionStrategy(strategy) if isinstance(strategy, str) else strategy
    paths = artifact_paths(output_dir)
    metadata = PartitionMetadata.model_validate_json(
        paths.partition_metadata[resolved].read_text(encoding="utf-8")
    )
    test = read_rows_csv(paths.test_csv)
    train = {
        client_id: read_rows_csv(paths.partitions[resolved][client_id]) for client_id in ClientId
    }
    all_train = sort_by_row_id([row for client_rows in train.values() for row in client_rows])
    assert_no_split_leakage(all_train, test, train)
    validate_dataset(all_train, raise_on_error=True)
    validate_dataset(test, raise_on_error=True)
    return PartitionResult(train=train, test=test, metadata=metadata)


def row_id_values(rows: list[Row]) -> list[int]:
    """Return row identifiers after loading CSV artifacts."""
    return [int(row[ROW_ID_COLUMN]) for row in rows]
