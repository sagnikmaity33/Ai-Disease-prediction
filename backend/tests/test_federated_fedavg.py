"""Unit tests for FedAvg, parameter hashing and the dependency-free FL model."""

from __future__ import annotations

from random import Random

import pytest

from backend.app.data import FEATURE_NAMES, FEATURE_SCHEMAS
from backend.app.federated import (
    FederatedModel,
    FixedFeatureScaler,
    derived_seed,
    fedavg,
    parameters_hash,
)


def test_fedavg_is_weighted_by_local_sample_counts():
    assert fedavg([(2, [0.0, 0.0]), (8, [10.0, 20.0])]) == [8.0, 16.0]
    assert fedavg([(5, [3.0, -1.0])]) == [3.0, -1.0]


def test_fedavg_rejects_invalid_updates():
    with pytest.raises(ValueError, match="same length"):
        fedavg([(1, [1.0, 2.0]), (1, [3.0])])
    with pytest.raises(ValueError, match="positive"):
        fedavg([(0, [1.0])])
    with pytest.raises(ValueError, match="at least one"):
        fedavg([])


def test_parameters_hash_is_stable_and_sensitive():
    values = [0.1234567890123, -0.5, 0.0]
    assert parameters_hash(values) == parameters_hash(list(values))
    assert parameters_hash(values) != parameters_hash([0.1235, -0.5, 0.0])
    assert len(parameters_hash(values)) == 64


def test_model_vector_round_trip_and_training_are_deterministic():
    first = FederatedModel.initialize(
        n_features=3, hidden_dims=[4], dropout=0.0, seed=7, feature_names=["a", "b", "c"]
    )
    restored = FederatedModel.from_vector(
        first.to_vector(),
        n_features=3,
        hidden_dims=[4],
        dropout=0.0,
        seed=7,
        feature_names=["a", "b", "c"],
    )
    rows = [[0.1, 0.2, 0.3], [0.9, 0.1, 0.4]]
    assert restored.to_vector() == first.to_vector()
    assert restored.predict_proba(rows) == first.predict_proba(rows)
    assert FederatedModel.from_state(first.state_dict()).to_vector() == first.to_vector()

    left = FederatedModel.from_vector(
        first.to_vector(), n_features=3, hidden_dims=[4], dropout=0.0, seed=7
    )
    right = FederatedModel.from_vector(
        first.to_vector(), n_features=3, hidden_dims=[4], dropout=0.0, seed=7
    )
    labels = [0, 1]
    left.train_batch(rows, labels, 0.1, Random(3))
    right.train_batch(rows, labels, 0.1, Random(3))
    assert left.to_vector() == right.to_vector()
    assert left.to_vector() != first.to_vector()


def test_model_rejects_wrong_vector_width():
    with pytest.raises(ValueError, match="expected"):
        FederatedModel.from_vector(
            [0.0], n_features=3, hidden_dims=[2], dropout=0.0, seed=1
        )


def test_fixed_scaler_uses_published_bounds_without_fitting():
    scaler = FixedFeatureScaler()
    assert scaler.width == len(FEATURE_NAMES)
    lower = {schema.name: schema.minimum for schema in FEATURE_SCHEMAS}
    upper = {schema.name: schema.maximum for schema in FEATURE_SCHEMAS}
    scaled = scaler.transform_rows([lower, upper])
    assert scaled[0] == [0.0] * len(FEATURE_NAMES)
    assert scaled[1] == [1.0] * len(FEATURE_NAMES)


def test_derived_seed_is_deterministic_and_labelled():
    assert derived_seed(42, "hospital_a", 1) == derived_seed(42, "hospital_a", 1)
    assert derived_seed(42, "hospital_a", 1) != derived_seed(42, "hospital_b", 1)
