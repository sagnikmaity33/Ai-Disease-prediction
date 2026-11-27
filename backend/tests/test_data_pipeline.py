import hashlib
import statistics
from copy import deepcopy

import pytest

from backend.app.data import (
    DATA_SCHEMAS,
    DEFAULT_ROW_COUNT,
    FEATURE_NAMES,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    assert_no_split_leakage,
    build_data_quality_report,
    class_counts,
    dataset_id_for,
    detect_outliers,
    duplicate_row_count,
    ensure_dataset_artifacts,
    feature_matrix,
    fit_feature_standardizer,
    generate_dataset_artifacts,
    generate_synthetic_dataset,
    load_dataset_metadata,
    load_dataset_rows,
    load_partition_artifacts,
    load_quality_report,
    partition_dataset,
    partition_train,
    read_rows_csv,
    split_train_test,
    validate_dataset,
    write_rows_csv,
)
from backend.app.schemas.dataset import DataQualityReport, DatasetMetadata, PartitionMetadata
from backend.app.utils.enums import ClientId, PartitionStrategy
from backend.app.utils.exceptions import DataQualityError, InputValidationError


def _positive_rate(rows) -> float:
    counts = class_counts(rows)
    total = sum(counts.values())
    return counts["1"] / total if total else 0.0


def _hash_files(paths) -> dict[str, str]:
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.expected_files()
    }


def test_generator_is_deterministic_and_schema_valid():
    first = generate_synthetic_dataset()
    second = generate_synthetic_dataset()

    assert first == second
    assert len(first) == DEFAULT_ROW_COUNT
    assert {ROW_ID_COLUMN, *FEATURE_NAMES, TARGET_COLUMN} == set(first[0])
    assert validate_dataset(first).valid
    assert duplicate_row_count(first) == 0

    counts = class_counts(first)
    assert counts["0"] > 0 and counts["1"] > 0
    assert 0.35 < counts["1"] / DEFAULT_ROW_COUNT < 0.55


def test_feature_values_match_shared_column_contract():
    rows = generate_synthetic_dataset(seed=7)

    for schema in DATA_SCHEMAS:
        values = [row[schema.name] for row in rows]
        assert all(schema.minimum <= value <= schema.maximum for value in values)
        if schema.dtype == "int64":
            assert all(isinstance(value, int) and not isinstance(value, bool) for value in values)
        else:
            assert all(isinstance(value, float) for value in values)


def test_validation_detects_missing_range_and_extra_column_errors():
    rows = deepcopy(generate_synthetic_dataset(row_count=50, seed=3))
    rows[0]["age"] = None
    rows[1]["chol"] = 999
    rows[2]["unexpected_column"] = 1

    result = validate_dataset(rows)
    assert not result.valid
    assert result.missing_counts["age"] == 1
    assert result.invalid_counts["chol"] >= 1
    assert result.unexpected_columns == ("unexpected_column",)

    report = build_data_quality_report(rows, dataset_id_for(3, 50))
    assert not report.schema_valid
    assert report.missing_values_total == 1
    assert report.invalid_values_total >= 2
    assert "Schema validation failed" in {finding.title for finding in report.findings}
    assert "Missing values detected" in {finding.title for finding in report.findings}


def test_quality_report_uses_shared_schema_and_flags_outlier_bounds():
    rows = generate_synthetic_dataset(row_count=200, seed=11)
    report = build_data_quality_report(rows, dataset_id_for(11, 200))

    assert isinstance(report, DataQualityReport)
    assert report.schema_valid
    assert report.row_count == 200
    assert report.column_count == len(FEATURE_NAMES) + 1
    assert report.feature_names == list(FEATURE_NAMES)
    assert report.target_column == TARGET_COLUMN
    assert set(report.class_distribution) == {"0", "1"}
    assert len(report.columns) == len(FEATURE_NAMES) + 1
    assert "Schema validation passed" in {finding.title for finding in report.findings}
    assert detect_outliers(rows).bounds["oldpeak"][0] < detect_outliers(rows).bounds["oldpeak"][1]
    report.model_dump(mode="json")


def test_train_test_split_is_deterministic_and_stratified():
    rows = generate_synthetic_dataset(row_count=600, seed=5)
    first = split_train_test(rows, seed=5)
    second = split_train_test(rows, seed=5)

    assert [row[ROW_ID_COLUMN] for row in first.train] == [
        row[ROW_ID_COLUMN] for row in second.train
    ]
    assert [row[ROW_ID_COLUMN] for row in first.test] == [
        row[ROW_ID_COLUMN] for row in second.test
    ]
    assert len(first.test) == pytest.approx(120, abs=2)
    assert not {row[ROW_ID_COLUMN] for row in first.train} & {
        row[ROW_ID_COLUMN] for row in first.test
    }
    assert abs(_positive_rate(first.train) - _positive_rate(first.test)) < 0.05


def test_iid_partitions_cover_train_and_have_similar_class_rates():
    rows = generate_synthetic_dataset(row_count=600, seed=9)
    result = partition_dataset(rows, PartitionStrategy.IID, seed=9)

    split = split_train_test(rows, seed=9)
    assert set(result.train) == set(ClientId)
    assert {row[ROW_ID_COLUMN] for row in result.train_rows()} == {
        row[ROW_ID_COLUMN] for row in split.train
    }
    assert abs(len(result.train[ClientId.HOSPITAL_A]) - len(result.train[ClientId.HOSPITAL_C])) <= 2
    rates = [_positive_rate(client_rows) for client_rows in result.train.values()]
    assert max(rates) - min(rates) < 0.08
    assert result.metadata.strategy is PartitionStrategy.IID
    assert result.metadata.algorithm == "stratified-round-robin"
    assert result.metadata.held_out_samples == len(result.test)
    assert [client.client_id for client in result.metadata.clients] == list(ClientId)
    assert all(
        client.partition_strategy is PartitionStrategy.IID
        for client in result.metadata.clients
    )


def test_non_iid_partitions_are_skewed_and_reproducible():
    rows = generate_synthetic_dataset(row_count=900, seed=13)
    first = partition_dataset(rows, PartitionStrategy.NON_IID, seed=13)
    second = partition_dataset(rows, PartitionStrategy.NON_IID, seed=13)

    for client_id in ClientId:
        assert [row[ROW_ID_COLUMN] for row in first.train[client_id]] == [
            row[ROW_ID_COLUMN] for row in second.train[client_id]
        ]
    assert first.metadata == second.metadata
    assert first.metadata.strategy is PartitionStrategy.NON_IID
    assert first.metadata.algorithm == "label-skew-quota-allocation"

    hospital_a_rate = _positive_rate(first.train[ClientId.HOSPITAL_A])
    hospital_c_rate = _positive_rate(first.train[ClientId.HOSPITAL_C])
    assert hospital_a_rate - hospital_c_rate > 0.20

    split = split_train_test(rows, seed=13)
    assert {row[ROW_ID_COLUMN] for row in first.train_rows()} == {
        row[ROW_ID_COLUMN] for row in split.train
    }
    assert all(
        len(first.train[client_id]) > 0 for client_id in ClientId
    )


def test_leakage_check_rejects_test_row_added_to_client():
    rows = generate_synthetic_dataset(row_count=120, seed=17)
    result = partition_dataset(rows, PartitionStrategy.IID, seed=17)
    clients = deepcopy(result.train)
    clients[ClientId.HOSPITAL_A].append(dict(result.test[0]))

    with pytest.raises(DataQualityError):
        assert_no_split_leakage(result.train_rows(), result.test, clients)


def test_leakage_check_rejects_duplicate_feature_row_across_split():
    rows = generate_synthetic_dataset(row_count=120, seed=19)
    result = partition_dataset(rows, PartitionStrategy.IID, seed=19)
    duplicated = dict(result.train[ClientId.HOSPITAL_A][0])
    duplicated[ROW_ID_COLUMN] = max(row[ROW_ID_COLUMN] for row in rows) + 1
    tampered_test = [*result.test, duplicated]

    with pytest.raises(DataQualityError, match="identical feature values"):
        assert_no_split_leakage(result.train_rows(), tampered_test, result.train)


def test_partition_train_rejects_invalid_strategy():
    rows = split_train_test(generate_synthetic_dataset(row_count=60, seed=23)).train
    with pytest.raises(InputValidationError):
        partition_train(rows, "unknown_strategy")


def test_artifacts_round_trip_and_ensure_is_idempotent(tmp_path):
    paths = generate_dataset_artifacts(tmp_path, seed=29, row_count=300, test_size=0.25)

    assert all(path.is_file() for path in paths.expected_files())
    assert load_dataset_rows(tmp_path) == generate_synthetic_dataset(300, 29)
    assert isinstance(load_quality_report(tmp_path), DataQualityReport)
    assert isinstance(load_dataset_metadata(tmp_path), DatasetMetadata)

    for strategy in PartitionStrategy:
        loaded = load_partition_artifacts(tmp_path, strategy)
        assert isinstance(loaded.metadata, PartitionMetadata)
        assert loaded.metadata.strategy is strategy
        assert len(loaded.test) == loaded.metadata.held_out_samples

    before = _hash_files(paths)
    ensured = ensure_dataset_artifacts(tmp_path, seed=29, row_count=300, test_size=0.25)
    assert ensured == paths
    assert _hash_files(ensured) == before


def test_csv_round_trip_preserves_declared_dtypes(tmp_path):
    rows = deepcopy(generate_synthetic_dataset(row_count=4, seed=31))
    rows[0]["chol"] = None
    path = tmp_path / "rows.csv"

    write_rows_csv(path, rows)
    loaded = read_rows_csv(path)

    assert loaded[0]["chol"] is None
    assert isinstance(loaded[0]["age"], int)
    assert isinstance(loaded[0]["oldpeak"], float)
    assert loaded == rows


def test_standardizer_is_fit_on_train_only():
    rows = generate_synthetic_dataset(row_count=180, seed=37)
    split = split_train_test(rows, seed=37)
    scaler = fit_feature_standardizer(split.train)

    assert scaler.fitted_on_rows == len(split.train)
    assert scaler.means["age"] == pytest.approx(
        statistics.fmean(row["age"] for row in split.train), abs=1e-9
    )

    transformed_test = scaler.transform(split.test)
    features, labels = feature_matrix(transformed_test)
    assert len(features) == len(split.test)
    assert all(len(values) == len(FEATURE_NAMES) for values in features)
    assert labels == [row[TARGET_COLUMN] for row in split.test]

    original_means = dict(scaler.means)
    split.test[0]["age"] = -999
    assert scaler.means == original_means
