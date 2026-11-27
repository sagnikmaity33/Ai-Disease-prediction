"""Binary classification metrics for centralized and federated experiments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from backend.app.ml._arrays import as_labels, as_probabilities
from backend.app.schemas.model import ConfusionMatrix, Metrics, ModelEvaluation
from backend.app.utils.enums import ModelRole
from backend.app.utils.ids import new_id
from backend.app.utils.timestamps import utc_now

DEFAULT_THRESHOLD = 0.5


class ProbabilisticClassifier(Protocol):
    """Minimal model interface needed for evaluation."""

    def predict_proba(self, features: Any) -> Any:
        """Return one positive-class probability per row."""


def compute_confusion_matrix(
    labels: Any,
    probabilities: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> ConfusionMatrix:
    """Compute the binary confusion matrix at ``threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y_true = as_labels(labels)
    y_prob = as_probabilities(probabilities)
    if len(y_true) != len(y_prob):
        raise ValueError("labels and probabilities must have the same length")

    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for actual, probability in zip(y_true, y_prob, strict=True):
        predicted = int(probability >= threshold)
        if actual == 1 and predicted == 1:
            counts["tp"] += 1
        elif actual == 1 and predicted == 0:
            counts["fn"] += 1
        elif actual == 0 and predicted == 1:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return ConfusionMatrix(
        true_negative=counts["tn"],
        false_positive=counts["fp"],
        false_negative=counts["fn"],
        true_positive=counts["tp"],
    )


def _roc_auc(y_true: list[int], y_prob: list[float]) -> float | None:
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return None

    ordered = sorted(zip(y_prob, y_true, strict=True), key=lambda pair: pair[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        group_positives = ordered[index][1]
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            group_positives += ordered[end][1]
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * group_positives
        index = end

    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(y_true: list[int], y_prob: list[float]) -> float | None:
    positives = sum(y_true)
    if positives == 0:
        return None

    order = sorted(range(len(y_true)), key=lambda index: y_prob[index], reverse=True)
    true_positives = 0
    false_positives = 0
    previous_true_positives = 0
    average_precision = 0.0
    index = 0
    while index < len(order):
        score = y_prob[order[index]]
        group_true_positives = 0
        group_false_positives = 0
        while index < len(order) and y_prob[order[index]] == score:
            if y_true[order[index]] == 1:
                group_true_positives += 1
            else:
                group_false_positives += 1
            index += 1
        true_positives += group_true_positives
        false_positives += group_false_positives
        precision = true_positives / (true_positives + false_positives)
        recall_delta = (true_positives - previous_true_positives) / positives
        average_precision += precision * recall_delta
        previous_true_positives = true_positives
    return average_precision


def compute_metrics(
    labels: Any,
    probabilities: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> Metrics:
    """Compute all required binary metrics, leaving undefined values as ``None``."""
    y_true = as_labels(labels)
    y_prob = as_probabilities(probabilities)
    if len(y_true) != len(y_prob):
        raise ValueError("labels and probabilities must have the same length")
    if not y_true:
        return Metrics(support=0, undefined_reason="empty evaluation set")

    matrix = compute_confusion_matrix(y_true, y_prob, threshold)
    positives = sum(y_true)
    negatives = len(y_true) - positives
    predicted_positives = matrix.true_positive + matrix.false_positive

    accuracy = (matrix.true_positive + matrix.true_negative) / len(y_true)
    precision = (
        matrix.true_positive / predicted_positives if predicted_positives > 0 else None
    )
    recall = matrix.true_positive / positives if positives > 0 else None
    specificity = matrix.true_negative / negatives if negatives > 0 else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )
    roc_auc = _roc_auc(y_true, y_prob)
    pr_auc = _average_precision(y_true, y_prob)
    squared_errors = [
        (actual - probability) ** 2
        for actual, probability in zip(y_true, y_prob, strict=True)
    ]
    brier_score = sum(squared_errors) / len(y_true)

    reasons: list[str] = []
    if positives == 0 or negatives == 0:
        reasons.append("ROC-AUC undefined because only one class is present")
    if positives == 0:
        reasons.append("recall and PR-AUC undefined because no positive samples are present")
    if negatives == 0:
        reasons.append("specificity undefined because no negative samples are present")
    if predicted_positives == 0:
        reasons.append("precision undefined because no samples were predicted positive")
    if f1 is None and precision is not None and recall is not None:
        reasons.append("F1 undefined because precision and recall are both zero")

    return Metrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        specificity=specificity,
        brier_score=brier_score,
        confusion_matrix=matrix,
        support=len(y_true),
        undefined_reason="; ".join(reasons) or None,
    )


def flatten_metrics(metrics: Metrics) -> dict[str, float]:
    """Flatten metrics to scalar key/value pairs for tracking systems."""
    values: dict[str, float] = {}
    for name, value in metrics.model_dump(
        exclude={"undefined_reason", "confusion_matrix"}, exclude_none=True
    ).items():
        values[name] = float(value)
    if metrics.confusion_matrix is not None:
        for name, value in metrics.confusion_matrix.model_dump().items():
            values[f"confusion_matrix.{name}"] = float(value)
    return values


def evaluate_model(
    model: ProbabilisticClassifier,
    features: Any,
    labels: Any,
    *,
    model_id: str,
    model_version: str,
    role: ModelRole | str,
    population: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> ModelEvaluation:
    """Evaluate a fitted model on one held-out population."""
    y_true = as_labels(labels)
    y_prob = as_probabilities(model.predict_proba(features))
    metrics = compute_metrics(y_true, y_prob, threshold)
    return ModelEvaluation(
        id=new_id("eval"),
        model_id=model_id,
        model_version=model_version,
        role=role,
        population=population,
        metrics=metrics,
        created_at=utc_now(),
    )


def metrics_from_mapping(values: Mapping[str, Any]) -> Metrics:
    """Build ``Metrics`` from a deterministic report mapping."""
    return Metrics.model_validate(dict(values))
