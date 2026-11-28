"""Research dataset contracts and loading utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from backend.app.data import (
    FEATURE_NAMES,
    FEATURE_SCHEMAS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    Row,
    generate_synthetic_dataset,
)
from backend.app.data.generator import GENERATOR_VERSION
from backend.app.federated.seeding import derived_seed
from backend.app.utils.enums import ClientId, PartitionStrategy
from backend.app.utils.exceptions import DataQualityError





DatasetKind = Literal["synthetic", "pima"]

PIMA_FEATURE_NAMES: tuple[str, ...] = (
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
)

PIMA_FEATURE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.0, 17.0),
    (0.0, 200.0),
    (0.0, 122.0),
    (0.0, 99.0),
    (0.0, 846.0),
    (0.0, 67.1),
    (0.078, 2.42),
    (21.0, 81.0),
)

PIMA_SENTINEL_COLUMNS: frozenset[str] = frozenset(
    {"glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"}
)

PIMA_VERSION = "pima-indians-diabetes-uci-v1"
PIMA_SOURCE = "UCI Pima Indians Diabetes; local CSV supplied by caller"

_PIMA_ALIASES = {
    "pregnancies": "pregnancies",
    "numberoftimespregnant": "pregnancies",
    "glucose": "glucose",
    "bloodpressure": "blood_pressure",
    "skinthickness": "skin_thickness",
    "insulin": "insulin",
    "bmi": "bmi",
    "diabetespedigreefunction": "diabetes_pedigree",
    "age": "age",
    "outcome": TARGET_COLUMN,
    "class": TARGET_COLUMN,
    "target": TARGET_COLUMN,
    "diabetes": TARGET_COLUMN,
}

_PIMA_PREFIXES = (
    ("plasmaglucose", "glucose"),
    ("diastolicbloodpressure", "blood_pressure"),
    ("tricepsskinthickness", "skin_thickness"),
    ("tricepsskinfold", "skin_thickness"),
    ("2hourseruminsulin", "insulin"),
    ("bodymassindex", "bmi"),
    ("diabetespedigreefunction", "diabetes_pedigree"),
    ("numberoftimespregnant", "pregnancies"),
    ("ageyears", "age"),
)


@dataclass(frozen=True)
class ResearchDataset:
    """Loaded rows with provenance but no split or preprocessing applied."""

    kind: DatasetKind
    name: str
    source: str
    version: str
    content_hash: str
    rows: list[Row]
    feature_names: tuple[str, ...]
    feature_bounds: tuple[tuple[float, float], ...]
    target_column: str
    notes: str

    def info(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "source": self.source,
            "version": self.version,
            "content_hash": self.content_hash,
            "row_count": len(self.rows),
            "feature_names": list(self.feature_names),
            "target_column": self.target_column,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PreparedResearchDataset:
    """Train-only prepared rows, shared holdout and deterministic clients."""

    dataset: ResearchDataset
    train: list[Row]
    test: list[Row]
    clients: dict[ClientId, list[Row]]
    partition_strategy: PartitionStrategy
    split_seed: int
    partition_seed: int
    test_size: float
    imputation_values: dict[str, float]
    preprocessing: str
    prepared_hash: str

    def info(self) -> dict[str, Any]:
        return {
            **self.dataset.info(),
            "prepared_hash": self.prepared_hash,
            "split_seed": self.split_seed,
            "partition_seed": self.partition_seed,
            "test_size": self.test_size,
            "partition_strategy": self.partition_strategy.value,
            "preprocessing": self.preprocessing,
            "imputation_values": dict(self.imputation_values),
            "train_rows": len(self.train),
            "test_rows": len(self.test),
            "client_samples": {
                client_id.value: len(rows) for client_id, rows in self.clients.items()
            },
            "client_class_distributions": {
                client_id.value: _class_distribution(rows)
                for client_id, rows in self.clients.items()
            },
        }


def _normalized_header(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _canonical_header(value: str) -> str | None:
    token = _normalized_header(value)
    if token in _PIMA_ALIASES:
        return _PIMA_ALIASES[token]
    for prefix, canonical in _PIMA_PREFIXES:
        if token.startswith(prefix):
            return canonical
    return None


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_hash(rows: list[Row]) -> str:
    """Return a stable digest of canonical row content."""
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _class_distribution(rows: list[Row]) -> dict[str, int]:
    counts = {"0": 0, "1": 0}
    for row in rows:
        counts[str(int(row[TARGET_COLUMN]))] += 1
    return counts


def _parse_number(value: str | None) -> float | None:
    if value is None or not value.strip() or value.strip() == "?":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise DataQualityError(f"non-numeric dataset value: {value!r}") from exc


def load_synthetic_research_dataset(
    *,
    seed: int,
    row_count: int,
) -> ResearchDataset:
    """Create a synthetic dataset without writing or reusing prototype artifacts."""
    rows = generate_synthetic_dataset(row_count=row_count, seed=seed)
    return ResearchDataset(
        kind="synthetic",
        name="Synthetic Heart Disease",
        source="FedMed-AI deterministic synthetic generator",
        version=GENERATOR_VERSION,
        content_hash=rows_hash(rows),
        rows=rows,
        feature_names=FEATURE_NAMES,
        feature_bounds=tuple(
            (float(schema.minimum), float(schema.maximum)) for schema in FEATURE_SCHEMAS
        ),
        target_column=TARGET_COLUMN,
        notes="Synthetic rows for development and pipeline validation; not clinical data.",
    )


def load_pima_csv(path: str | Path) -> ResearchDataset:
    """Load a Pima Indians Diabetes CSV with explicit schema aliases and sentinel handling."""
    csv_path = Path(path)
    raw_bytes = csv_path.read_bytes()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataQualityError("Pima CSV has no header row")
        aliases: dict[str, str] = {}
        for header in reader.fieldnames:
            canonical = _canonical_header(header)
            if canonical is not None:
                aliases[header] = canonical
        resolved = set(aliases.values())
        missing = (set(PIMA_FEATURE_NAMES) | {TARGET_COLUMN}) - resolved
        if missing:
            raise DataQualityError(f"Pima CSV is missing columns: {sorted(missing)}")

        rows: list[Row] = []
        for row_number, raw in enumerate(reader, start=2):
            row: Row = {ROW_ID_COLUMN: row_number - 1}
            for header, canonical in aliases.items():
                if canonical == TARGET_COLUMN:
                    target = _parse_number(raw.get(header))
                    if target not in (0.0, 1.0):
                        raise DataQualityError(
                            f"Pima CSV row {row_number} has invalid target {raw.get(header)!r}"
                        )
                    row[TARGET_COLUMN] = int(target)
                    continue
                value = _parse_number(raw.get(header))
                if value is not None and canonical in PIMA_SENTINEL_COLUMNS and value == 0.0:
                    value = None
                row[canonical] = value
            rows.append(row)

    if not rows:
        raise DataQualityError("Pima CSV contains no rows")
    return ResearchDataset(
        kind="pima",
        name="Pima Indians Diabetes",
        source=PIMA_SOURCE,
        version=f"{PIMA_VERSION}:sha256:{hashlib.sha256(raw_bytes).hexdigest()[:12]}",
        content_hash=hashlib.sha256(raw_bytes).hexdigest(),
        rows=rows,
        feature_names=PIMA_FEATURE_NAMES,
        feature_bounds=PIMA_FEATURE_BOUNDS,
        target_column=TARGET_COLUMN,
        notes=(
            "Real public dataset supplied as a local CSV. Zeros in glucose, blood_pressure, "
            "skin_thickness, insulin and bmi are treated as missing sentinels. Phase 9 does "
            "not download data or make clinical claims."
        ),
    )


def _largest_remainder(total: int, weights: list[float]) -> list[int]:
    if total <= 0:
        return [0 for _ in weights]
    weight_sum = sum(weights)
    if weight_sum <= 0:
        weights = [1.0 for _ in weights]
        weight_sum = float(len(weights))
    raw = [total * weight / weight_sum for weight in weights]
    counts = [math.floor(value) for value in raw]
    remaining = total - sum(counts)
    order = sorted(range(len(weights)), key=lambda index: (-(raw[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1
    return counts


def _balanced_sizes(total: int, parts: int) -> list[int]:
    base, remainder = divmod(total, parts)
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def _split_rows(
    rows: list[Row], *, test_size: float, seed: int
) -> tuple[list[Row], list[Row]]:
    if not 0.0 < test_size < 1.0:
        raise DataQualityError("test_size must be between 0 and 1")
    if any(ROW_ID_COLUMN not in row or TARGET_COLUMN not in row for row in rows):
        raise DataQualityError("research rows require row_id and target")
    by_label: dict[str, list[int]] = {"0": [], "1": []}
    for row in rows:
        by_label[str(int(row[TARGET_COLUMN]))].append(int(row[ROW_ID_COLUMN]))
    if any(len(ids) < 2 for ids in by_label.values()):
        raise DataQualityError("stratified split requires at least two rows per class")

    rng = random.Random(derived_seed(seed, "research_split"))
    holdout: set[int] = set()
    for label in ("0", "1"):
        ids = by_label[label]
        rng.shuffle(ids)
        count = min(max(1, round(len(ids) * test_size)), len(ids) - 1)
        holdout.update(ids[:count])
    train = [dict(row) for row in rows if int(row[ROW_ID_COLUMN]) not in holdout]
    test = [dict(row) for row in rows if int(row[ROW_ID_COLUMN]) in holdout]
    return _sorted(train), _sorted(test)


def _sorted(rows: list[Row]) -> list[Row]:
    return sorted(rows, key=lambda row: int(row[ROW_ID_COLUMN]))


def _impute(
    train: list[Row], test: list[Row], feature_names: tuple[str, ...]
) -> tuple[list[Row], list[Row], dict[str, float]]:
    values: dict[str, float] = {}
    for name in feature_names:
        observed = [
            float(row[name])
            for row in train
            if isinstance(row.get(name), (int, float)) and not isinstance(row.get(name), bool)
        ]
        if not observed:
            raise DataQualityError(f"training rows have no observed values for {name}")
        ordered = sorted(observed)
        middle = len(ordered) // 2
        values[name] = (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )

    def apply(rows: list[Row]) -> list[Row]:
        result: list[Row] = []
        for row in rows:
            prepared = dict(row)
            for name in feature_names:
                value = prepared.get(name)
                prepared[name] = values[name] if value is None else float(value)
            result.append(prepared)
        return result

    return apply(train), apply(test), values


def _partition(
    train: list[Row],
    strategy: PartitionStrategy,
    *,
    seed: int,
    feature_names: tuple[str, ...],
) -> dict[ClientId, list[Row]]:
    clients = list(ClientId)
    by_id = {int(row[ROW_ID_COLUMN]): dict(row) for row in train}
    positives = [int(row[ROW_ID_COLUMN]) for row in train if int(row[TARGET_COLUMN]) == 1]
    negatives = [int(row[ROW_ID_COLUMN]) for row in train if int(row[TARGET_COLUMN]) == 0]
    rng = random.Random(derived_seed(seed, strategy.value, feature_names))

    if strategy is PartitionStrategy.IID:
        per_class: dict[int, list[list[int]]] = {}
        for label, ids in ((1, positives), (0, negatives)):
            rng.shuffle(ids)
            per_class[label] = [[] for _ in clients]
            for position, row_id in enumerate(ids):
                per_class[label][position % len(clients)].append(row_id)
        partitioned: dict[ClientId, list[Row]] = {client_id: [] for client_id in clients}
        for index, client_id in enumerate(clients):
            selected = per_class[1][index] + per_class[0][index]
            partitioned[client_id] = _sorted([by_id[row_id] for row_id in selected])
        return partitioned

    sizes = _balanced_sizes(len(train), len(clients))
    rate = len(positives) / len(train)
    rates = [min(0.9, rate + 0.22), rate, max(0.1, rate - 0.22)]
    weights = [size * target_rate for size, target_rate in zip(sizes, rates, strict=True)]
    remainder_counts = _largest_remainder(len(positives), weights)
    positive_counts = [
        min(count, size) for count, size in zip(remainder_counts, sizes, strict=True)
    ]
    while sum(positive_counts) < len(positives):
        candidates = [index for index, count in enumerate(positive_counts) if count < sizes[index]]
        if not candidates:
            raise DataQualityError("unable to allocate non-IID positive rows")
        index = max(
            candidates,
            key=lambda candidate: (weights[candidate] - positive_counts[candidate], -candidate),
        )
        positive_counts[index] += 1
    negative_counts = [size - count for size, count in zip(sizes, positive_counts, strict=True)]
    if sum(negative_counts) != len(negatives):
        raise DataQualityError("unable to allocate non-IID negative rows")

    rng.shuffle(positives)
    rng.shuffle(negatives)
    partitioned = {client_id: [] for client_id in clients}
    positive_offset = 0
    negative_offset = 0
    for index, client_id in enumerate(clients):
        selected = positives[positive_offset : positive_offset + positive_counts[index]]
        selected += negatives[negative_offset : negative_offset + negative_counts[index]]
        positive_offset += positive_counts[index]
        negative_offset += negative_counts[index]
        partitioned[client_id] = _sorted([by_id[row_id] for row_id in selected])
    return partitioned


def _assert_no_research_leakage(
    train: list[Row],
    test: list[Row],
    clients: dict[ClientId, list[Row]],
    feature_names: tuple[str, ...],
) -> None:
    train_ids = {int(row[ROW_ID_COLUMN]) for row in train}
    test_ids = {int(row[ROW_ID_COLUMN]) for row in test}
    if train_ids & test_ids:
        raise DataQualityError("train and test rows share row identifiers")
    client_ids: set[int] = set()
    for client_rows in clients.values():
        ids = {int(row[ROW_ID_COLUMN]) for row in client_rows}
        if ids & client_ids:
            raise DataQualityError("client partitions overlap")
        client_ids |= ids
    if clients and client_ids != train_ids:
        raise DataQualityError("client partitions do not cover training rows exactly")

    def key(row: Row) -> tuple[Any, ...]:
        return tuple(row.get(name) for name in feature_names)

    train_keys = {key(row) for row in train}
    if train_keys & {key(row) for row in test}:
        raise DataQualityError("train and test rows share identical feature values")
    seen: dict[ClientId, set[tuple[Any, ...]]] = {}
    for client_id, client_rows in clients.items():
        keys = {key(row) for row in client_rows}
        for other_id, other_keys in seen.items():
            if keys & other_keys:
                raise DataQualityError(
                    f"clients {other_id.value} and {client_id.value} share identical rows"
                )
        seen[client_id] = keys


def prepare_research_dataset(
    dataset: ResearchDataset,
    *,
    seed: int,
    test_size: float,
    partition_strategy: PartitionStrategy,
    partition_seed: int | None = None,
) -> PreparedResearchDataset:
    """Split once, impute from train only, then partition training rows into three clients."""
    split_seed = derived_seed(seed, "split", dataset.kind)
    resolved_partition_seed = split_seed if partition_seed is None else partition_seed
    train, test = _split_rows(dataset.rows, test_size=test_size, seed=split_seed)
    train, test, imputation_values = _impute(train, test, dataset.feature_names)
    _assert_no_research_leakage(train, test, {}, dataset.feature_names)
    clients = _partition(
        train,
        partition_strategy,
        seed=resolved_partition_seed,
        feature_names=dataset.feature_names,
    )
    _assert_no_research_leakage(train, test, clients, dataset.feature_names)
    return PreparedResearchDataset(
        dataset=dataset,
        train=train,
        test=test,
        clients=clients,
        partition_strategy=partition_strategy,
        split_seed=split_seed,
        partition_seed=resolved_partition_seed,
        test_size=test_size,
        imputation_values=imputation_values,
        preprocessing=(
            "train-median-imputation;fixed-published-bounds-scaling"
            if dataset.kind == "pima"
            else "no-missing-values;fixed-published-bounds-scaling"
        ),
        prepared_hash=rows_hash(train + test),
    )


def feature_matrix(rows: list[Row], feature_names: tuple[str, ...]) -> list[list[float]]:
    """Return numeric feature rows in a fixed order."""
    return [[float(row[name]) for name in feature_names] for row in rows]


def labels(rows: list[Row]) -> list[int]:
    """Return binary labels from prepared rows."""
    return [int(row[TARGET_COLUMN]) for row in rows]


__all__ = [
    "DatasetKind",
    "PIMA_FEATURE_BOUNDS",
    "PIMA_FEATURE_NAMES",
    "PIMA_VERSION",
    "PreparedResearchDataset",
    "ResearchDataset",
    "feature_matrix",
    "labels",
    "load_pima_csv",
    "load_synthetic_research_dataset",
    "prepare_research_dataset",
    "rows_hash",
]
