import hashlib

import pytest

from backend.app.research import (
    PIMA_FEATURE_NAMES,
    load_pima_csv,
    load_synthetic_research_dataset,
    prepare_research_dataset,
)
from backend.app.utils.enums import ClientId, PartitionStrategy
from backend.app.utils.exceptions import DataQualityError

_HEADER = [
    "Number of times pregnant",
    "Plasma glucose concentration a 2 hour in oral glucose tolerance test",
    "Diastolic blood pressure (mm Hg)",
    "Triceps skin fold thickness (mm)",
    "2-Hour serum insulin (mu U/ml)",
    "Body mass index (weight in kg/(height in m)^2)",
    "Diabetes pedigree function",
    "Age (years)",
    "Outcome",
]


def _write_pima_csv(tmp_path, *, rows: int = 18):
    path = tmp_path / "pima.csv"
    lines = [",".join(_HEADER)]
    for index in range(rows):
        values = [
            index % 5,
            120 + (index * 3) % 60 if index % 4 else 0,
            70 + index % 10 if index % 5 else 0,
            20 + index % 8 if index % 6 else 0,
            80 + index % 30 if index % 7 else 0,
            25.0 + (index % 9) * 0.5 if index % 8 else 0,
            round(0.2 + (index % 7) * 0.1, 3),
            25 + index % 30,
            index % 2,
        ]
        lines.append(",".join(str(value) for value in values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_pima_loader_maps_headers_and_sentinel_missing_values(tmp_path):
    path = _write_pima_csv(tmp_path)

    dataset = load_pima_csv(path)

    assert dataset.kind == "pima"
    assert dataset.feature_names == PIMA_FEATURE_NAMES
    assert dataset.content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert dataset.rows[0]["row_id"] == 1
    assert dataset.rows[0]["glucose"] is None
    assert dataset.rows[0]["blood_pressure"] is None
    assert dataset.rows[1]["glucose"] == 123
    assert dataset.rows[1]["target"] == 1


def test_pima_loader_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("pregnancies,glucose,outcome\n1,120,1\n", encoding="utf-8")

    with pytest.raises(DataQualityError, match="missing columns"):
        load_pima_csv(path)


def test_prepare_real_dataset_imputes_from_train_only(tmp_path):
    dataset = load_pima_csv(_write_pima_csv(tmp_path))
    prepared = prepare_research_dataset(
        dataset,
        seed=42,
        test_size=0.25,
        partition_strategy=PartitionStrategy.IID,
    )

    assert prepared.dataset.kind == "pima"
    assert prepared.split_seed != 42
    assert prepared.imputation_values["glucose"] > 0
    assert all(row["glucose"] is not None for row in prepared.train + prepared.test)
    assert set(prepared.clients) == set(ClientId)
    assert len(prepared.train) + len(prepared.test) == len(dataset.rows)
    assert not {row["row_id"] for row in prepared.train} & {
        row["row_id"] for row in prepared.test
    }
    assert prepared.info()["client_samples"] == {
        client_id.value: len(rows) for client_id, rows in prepared.clients.items()
    }


def test_research_preparation_is_deterministic(tmp_path):
    dataset = load_pima_csv(_write_pima_csv(tmp_path))
    first = prepare_research_dataset(
        dataset, seed=7, test_size=0.25, partition_strategy=PartitionStrategy.IID
    )
    second = prepare_research_dataset(
        dataset, seed=7, test_size=0.25, partition_strategy=PartitionStrategy.IID
    )

    assert first.prepared_hash == second.prepared_hash
    for client_id in ClientId:
        assert [row["row_id"] for row in first.clients[client_id]] == [
            row["row_id"] for row in second.clients[client_id]
        ]


def test_non_iid_research_partition_is_skewed(tmp_path):
    dataset = load_pima_csv(_write_pima_csv(tmp_path, rows=60))
    prepared = prepare_research_dataset(
        dataset,
        seed=11,
        test_size=0.2,
        partition_strategy=PartitionStrategy.NON_IID,
    )

    def rate(rows):
        return sum(int(row["target"]) for row in rows) / len(rows)

    assert rate(prepared.clients[ClientId.HOSPITAL_A]) > rate(
        prepared.clients[ClientId.HOSPITAL_C]
    )
    assert prepared.partition_strategy is PartitionStrategy.NON_IID


def test_synthetic_research_dataset_stays_explicitly_synthetic():
    dataset = load_synthetic_research_dataset(seed=3, row_count=60)
    prepared = prepare_research_dataset(
        dataset, seed=3, test_size=0.2, partition_strategy=PartitionStrategy.IID
    )

    assert dataset.kind == "synthetic"
    assert "synthetic" in dataset.notes.lower()
    assert prepared.preprocessing == "no-missing-values;fixed-published-bounds-scaling"
