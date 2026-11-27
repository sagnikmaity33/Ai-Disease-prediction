"""Deterministic train/test splitting and Hospital A/B/C partitioning."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from dataclasses import dataclass

from backend.app.data.quality import SYNTHETIC_EPOCH
from backend.app.data.schema import (
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    FEATURE_NAMES,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    Dataset,
    class_counts,
    feature_key,
    row_ids,
    sort_by_row_id,
    validate_dataset,
)
from backend.app.schemas.dataset import HospitalClient, PartitionMetadata
from backend.app.utils.enums import ClientId, PartitionStrategy
from backend.app.utils.exceptions import DataQualityError, InputValidationError

NON_IID_LABEL_SKEW = 0.22
MIN_NON_IID_RATE = 0.10
MAX_NON_IID_RATE = 0.90

HOSPITAL_NAMES = {
    ClientId.HOSPITAL_A: "Hospital A (simulated)",
    ClientId.HOSPITAL_B: "Hospital B (simulated)",
    ClientId.HOSPITAL_C: "Hospital C (simulated)",
}
ALGORITHMS = {
    PartitionStrategy.IID: "stratified-round-robin",
    PartitionStrategy.NON_IID: "label-skew-quota-allocation",
}


@dataclass(frozen=True)
class DatasetSplit:
    """A stratified holdout split; test rows are never used for partitioning."""

    train: Dataset
    test: Dataset


@dataclass(frozen=True)
class PartitionResult:
    """Client partitions plus the immutable holdout set and metadata."""

    train: dict[ClientId, Dataset]
    test: Dataset
    metadata: PartitionMetadata

    def train_rows(self) -> Dataset:
        """Return all client rows in stable row-id order."""
        rows = [row for client_id in ClientId for row in self.train[client_id]]
        return sort_by_row_id(rows)


def _derived_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()
    return int(digest[:16], 16)


def _coerce_strategy(strategy: PartitionStrategy | str) -> PartitionStrategy:
    if isinstance(strategy, PartitionStrategy):
        return strategy
    try:
        return PartitionStrategy(strategy)
    except ValueError as error:
        raise InputValidationError(f"Unknown partition strategy: {strategy}") from error


def split_train_test(
    rows: Dataset,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> DatasetSplit:
    """Create a deterministic, target-stratified train/test split."""
    if not 0.0 < test_size < 1.0:
        raise InputValidationError("test_size must be between 0 and 1")
    validate_dataset(rows, raise_on_error=True)

    by_label: dict[str, list[int]] = {"0": [], "1": []}
    for row in rows:
        by_label[str(row[TARGET_COLUMN])].append(int(row[ROW_ID_COLUMN]))
    if any(len(ids) < 2 for ids in by_label.values()):
        raise DataQualityError("Stratified split requires at least two rows per class")

    rng = random.Random(_derived_seed(seed, "train_test_split"))
    holdout_ids: set[int] = set()
    for label in ("0", "1"):
        ids = by_label[label]
        rng.shuffle(ids)
        n_test = min(max(1, round(len(ids) * test_size)), len(ids) - 1)
        holdout_ids.update(ids[:n_test])

    train = [dict(row) for row in rows if int(row[ROW_ID_COLUMN]) not in holdout_ids]
    test = [dict(row) for row in rows if int(row[ROW_ID_COLUMN]) in holdout_ids]
    return DatasetSplit(train=sort_by_row_id(train), test=sort_by_row_id(test))


def _balanced_sizes(total: int, parts: int) -> list[int]:
    base, remainder = divmod(total, parts)
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def _partition_iid(rows: Dataset, seed: int) -> dict[ClientId, Dataset]:
    rng = random.Random(_derived_seed(seed, "iid"))
    clients = list(ClientId)
    partitioned: dict[ClientId, Dataset] = {client_id: [] for client_id in clients}
    by_id = {int(row[ROW_ID_COLUMN]): dict(row) for row in rows}
    by_label: dict[str, list[int]] = {"0": [], "1": []}
    for row in rows:
        by_label[str(row[TARGET_COLUMN])].append(int(row[ROW_ID_COLUMN]))

    for label in ("0", "1"):
        ids = by_label[label]
        rng.shuffle(ids)
        for position, row_id in enumerate(ids):
            client_id = clients[position % len(clients)]
            partitioned[client_id].append(by_id[row_id])

    return {
        client_id: sort_by_row_id(client_rows)
        for client_id, client_rows in partitioned.items()
    }


def _largest_remainder(total: int, weights: list[float]) -> list[int]:
    weight_sum = sum(weights)
    if total <= 0:
        return [0 for _ in weights]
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


def _partition_non_iid(rows: Dataset, seed: int) -> dict[ClientId, Dataset]:
    clients = list(ClientId)
    sizes = _balanced_sizes(len(rows), len(clients))
    positives = [int(row[ROW_ID_COLUMN]) for row in rows if row[TARGET_COLUMN] == 1]
    negatives = [int(row[ROW_ID_COLUMN]) for row in rows if row[TARGET_COLUMN] == 0]
    positive_rate = len(positives) / len(rows)
    rates = [
        min(MAX_NON_IID_RATE, positive_rate + NON_IID_LABEL_SKEW),
        positive_rate,
        max(MIN_NON_IID_RATE, positive_rate - NON_IID_LABEL_SKEW),
    ]
    weights = [size * rate for size, rate in zip(sizes, rates, strict=True)]
    positive_counts = _largest_remainder(len(positives), weights)

    for index, count in enumerate(positive_counts):
        positive_counts[index] = min(count, sizes[index])
    remaining = len(positives) - sum(positive_counts)
    weight_sum = sum(weights) or float(len(weights))
    while remaining > 0:
        candidates = [index for index, count in enumerate(positive_counts) if count < sizes[index]]
        if not candidates:
            raise DataQualityError("Unable to allocate non-IID positive rows")
        index = max(
            candidates,
            key=lambda candidate: (
                weights[candidate] / weight_sum * len(positives) - positive_counts[candidate],
                -candidate,
            ),
        )
        positive_counts[index] += 1
        remaining -= 1

    negative_counts = [size - count for size, count in zip(sizes, positive_counts, strict=True)]
    if sum(negative_counts) != len(negatives) or any(count < 0 for count in negative_counts):
        raise DataQualityError("Unable to allocate non-IID negative rows")

    rng = random.Random(_derived_seed(seed, "non_iid"))
    rng.shuffle(positives)
    rng.shuffle(negatives)
    by_id = {int(row[ROW_ID_COLUMN]): dict(row) for row in rows}
    partitioned: dict[ClientId, Dataset] = {client_id: [] for client_id in clients}

    positive_offset = 0
    negative_offset = 0
    for index, client_id in enumerate(clients):
        positive_ids = positives[positive_offset : positive_offset + positive_counts[index]]
        negative_ids = negatives[negative_offset : negative_offset + negative_counts[index]]
        positive_offset += positive_counts[index]
        negative_offset += negative_counts[index]
        selected_ids = {*positive_ids, *negative_ids}
        partitioned[client_id] = sort_by_row_id([by_id[row_id] for row_id in selected_ids])
    return partitioned


def _assert_partition_coverage(train: Dataset, clients: dict[ClientId, Dataset]) -> None:
    train_ids = set(row_ids(train))
    seen: set[int] = set()
    for client_id in ClientId:
        if client_id not in clients:
            raise DataQualityError(f"Missing client partition: {client_id.value}")
        client_ids = set(row_ids(clients[client_id]))
        if len(client_ids) != len(clients[client_id]):
            raise DataQualityError(f"Duplicate row_id in client partition: {client_id.value}")
        if client_ids & seen:
            raise DataQualityError(f"Overlapping client partitions: {client_id.value}")
        seen.update(client_ids)
    if seen != train_ids:
        raise DataQualityError("Client partitions do not exactly cover the training rows")


def assert_no_split_leakage(
    train: Dataset,
    test: Dataset,
    clients: dict[ClientId, Dataset],
) -> None:
    """Verify index disjointness, complete coverage and no cross-split duplicate rows."""
    _assert_partition_coverage(train, clients)
    train_ids = set(row_ids(train))
    test_ids = set(row_ids(test))
    if len(test_ids) != len(test):
        raise DataQualityError("Duplicate row_id in held-out test rows")
    if train_ids & test_ids:
        raise DataQualityError("Train and test row identifiers overlap")

    train_keys = {feature_key(row) for row in train}
    test_keys = {feature_key(row) for row in test}
    if train_keys & test_keys:
        raise DataQualityError("Train and test rows share identical feature values")

    seen_keys: dict[ClientId, set[tuple[object, ...]]] = {}
    for client_id in ClientId:
        keys = {feature_key(row) for row in clients[client_id]}
        for other_client_id, other_keys in seen_keys.items():
            if keys & other_keys:
                raise DataQualityError(
                    f"Clients {other_client_id.value} and {client_id.value} share identical rows"
                )
        seen_keys[client_id] = keys


def partition_train(
    train: Dataset,
    strategy: PartitionStrategy | str = PartitionStrategy.IID,
    seed: int = DEFAULT_SEED,
) -> dict[ClientId, Dataset]:
    """Partition already-split training rows; never pass held-out test rows here."""
    validate_dataset(train, raise_on_error=True)
    resolved = _coerce_strategy(strategy)
    if resolved is PartitionStrategy.IID:
        clients = _partition_iid(train, seed)
    else:
        clients = _partition_non_iid(train, seed)
    _assert_partition_coverage(train, clients)
    return clients


def _feature_summary(rows: Dataset) -> dict[str, float]:
    summary: dict[str, float] = {}
    for name in FEATURE_NAMES:
        values = [
            float(row[name])
            for row in rows
            if isinstance(row.get(name), (int, float)) and not isinstance(row.get(name), bool)
        ]
        summary[name] = round(statistics.fmean(values), 6) if values else 0.0
    return summary


def build_partition_metadata(
    strategy: PartitionStrategy,
    seed: int,
    test_size: float,
    test_rows: Dataset,
    clients: dict[ClientId, Dataset],
) -> PartitionMetadata:
    """Build HospitalClient summaries using the shared PartitionMetadata schema."""
    resolved = _coerce_strategy(strategy)
    return PartitionMetadata(
        strategy=resolved,
        seed=seed,
        test_size=test_size,
        held_out_samples=len(test_rows),
        clients=[
            HospitalClient(
                client_id=client_id,
                name=HOSPITAL_NAMES[client_id],
                samples=len(client_rows),
                class_distribution=class_counts(client_rows),
                feature_summary=_feature_summary(client_rows),
                partition_strategy=resolved,
            )
            for client_id in ClientId
            for client_rows in (clients[client_id],)
        ],
        algorithm=ALGORITHMS[resolved],
        created_at=SYNTHETIC_EPOCH,
    )


def partition_dataset(
    rows: Dataset,
    strategy: PartitionStrategy | str = PartitionStrategy.IID,
    *,
    seed: int = DEFAULT_SEED,
    test_size: float = DEFAULT_TEST_SIZE,
) -> PartitionResult:
    """Split once, then partition only the training rows with leakage checks."""
    validate_dataset(rows, raise_on_error=True)
    resolved = _coerce_strategy(strategy)
    split = split_train_test(rows, test_size=test_size, seed=seed)
    clients = partition_train(split.train, resolved, seed)
    assert_no_split_leakage(split.train, split.test, clients)
    metadata = build_partition_metadata(resolved, seed, test_size, split.test, clients)
    return PartitionResult(train=clients, test=split.test, metadata=metadata)
