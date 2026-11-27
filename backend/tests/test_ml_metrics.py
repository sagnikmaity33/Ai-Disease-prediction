import pytest

from backend.app.ml.metrics import (
    compute_confusion_matrix,
    compute_metrics,
    flatten_metrics,
    metrics_from_mapping,
)
from backend.app.schemas.model import Metrics


def test_metrics_match_hand_computed_example():
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.35, 0.9]

    metrics = compute_metrics(labels, probabilities)

    assert metrics.support == 4
    assert metrics.confusion_matrix == compute_confusion_matrix(labels, probabilities)
    assert metrics.confusion_matrix is not None
    assert (
        metrics.confusion_matrix.true_negative,
        metrics.confusion_matrix.false_positive,
        metrics.confusion_matrix.false_negative,
        metrics.confusion_matrix.true_positive,
    ) == (2, 0, 1, 1)
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.specificity == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.roc_auc == pytest.approx(0.75)
    assert metrics.pr_auc == pytest.approx(5 / 6)
    assert metrics.brier_score == pytest.approx(0.150625)
    assert metrics.undefined_reason is None


def test_roc_auc_handles_probability_ties():
    metrics = compute_metrics([0, 1], [0.5, 0.5])
    assert metrics.roc_auc == pytest.approx(0.5)


def test_single_class_metrics_are_undefined_with_reason():
    metrics = compute_metrics([1, 1, 1], [0.2, 0.5, 0.9])

    assert metrics.roc_auc is None
    assert metrics.specificity is None
    assert metrics.undefined_reason is not None
    assert "ROC-AUC undefined" in metrics.undefined_reason


def test_empty_evaluation_set_has_zero_support():
    metrics = compute_metrics([], [])
    assert metrics.support == 0
    assert metrics.confusion_matrix is None
    assert metrics.undefined_reason == "empty evaluation set"


def test_metric_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        compute_metrics([0, 1], [0.1])


def test_flatten_and_rebuild_metrics():
    metrics = compute_metrics([0, 1], [0.2, 0.8])
    flattened = flatten_metrics(metrics)
    assert flattened["accuracy"] == pytest.approx(1.0)
    assert flattened["confusion_matrix.true_positive"] == pytest.approx(1.0)
    assert "undefined_reason" not in flattened
    assert "confusion_matrix" not in flattened

    rebuilt = metrics_from_mapping(metrics.model_dump())
    assert isinstance(rebuilt, Metrics)
    assert rebuilt.accuracy == metrics.accuracy
