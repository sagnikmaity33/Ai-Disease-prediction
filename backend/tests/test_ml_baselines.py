from collections.abc import Iterator
from random import Random

import pytest

from backend.app.ml.baselines import build_baseline, train_baseline
from backend.app.ml.metrics import evaluate_model
from backend.app.schemas.model import ModelEvaluation
from backend.app.utils.enums import ModelRole

FEATURE_NAMES = ["feature_a", "feature_b", "feature_c"]


@pytest.fixture
def synthetic_data() -> Iterator[
    tuple[list[list[float]], list[int], list[list[float]], list[int]]
]:
    rng = Random(11)
    features: list[list[float]] = []
    labels: list[int] = []
    for index in range(48):
        label = index % 2
        first = rng.uniform(-2.0, 2.0) + label
        second = rng.uniform(-2.0, 2.0)
        third = rng.uniform(0.0, 1.0)
        features.append([first, second, third])
        labels.append(label)
    yield features[:36], labels[:36], features[36:], labels[36:]


BASELINE_CASES = [
    (
        "logistic_regression",
        {"epochs": 80, "learning_rate": 0.2},
    ),
    (
        "random_forest",
        {"n_estimators": 8, "max_depth": 4},
    ),
    (
        "mlp",
        {"hidden_dims": [4], "epochs": 25, "learning_rate": 0.1, "batch_size": 16},
    ),
]


@pytest.mark.parametrize(("model_type", "parameters"), BASELINE_CASES)
def test_baselines_fit_are_deterministic_and_evaluable(
    synthetic_data: tuple[list[list[float]], list[int], list[list[float]], list[int]],
    model_type: str,
    parameters: dict[str, object],
):
    train_features, train_labels, test_features, test_labels = synthetic_data
    first = train_baseline(
        model_type,
        train_features,
        train_labels,
        FEATURE_NAMES,
        seed=17,
        **parameters,
    )
    second = train_baseline(
        model_type,
        train_features,
        train_labels,
        FEATURE_NAMES,
        seed=17,
        **parameters,
    )

    probabilities = first.predict_proba(test_features)
    assert len(probabilities) == len(test_labels)
    assert all(0.0 <= probability <= 1.0 for probability in probabilities)
    assert probabilities == second.predict_proba(test_features)
    assert first.predict(test_features) == second.predict(test_features)

    evaluation = evaluate_model(
        first,
        test_features,
        test_labels,
        model_id="centralized_example",
        model_version="1.0.0",
        role=ModelRole.CENTRALIZED,
        population="held_out",
    )
    assert isinstance(evaluation, ModelEvaluation)
    assert evaluation.metrics.support == len(test_labels)
    assert evaluation.metrics.confusion_matrix is not None
    assert evaluation.metrics.accuracy is not None
    assert 0.0 <= evaluation.metrics.accuracy <= 1.0


def test_baseline_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="binary"):
        train_baseline(
            "logistic_regression",
            [[0.0], [1.0], [2.0]],
            [0, 1, 2],
            epochs=1,
        )


def test_build_baseline_rejects_unknown_model_type():
    with pytest.raises(ValueError, match="unknown model type"):
        build_baseline("unsupported")
