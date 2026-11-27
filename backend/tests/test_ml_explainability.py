from math import isfinite

from backend.app.ml.baselines import train_baseline
from backend.app.ml.explainability import explain_model
from backend.app.schemas.model import ModelExplanation

FEATURE_NAMES = ["signal", "noise"]


class LinearModelStub:
    name = "linear_stub"

    def predict_proba(self, features):
        probabilities = []
        for row in features:
            raw = 0.1 + 0.3 * row[0] + 0.02 * row[1]
            probabilities.append(min(1.0, max(0.0, raw)))
        return probabilities


def test_explanation_falls_back_to_permutation_importance():
    features = [
        [0.0, 0.0],
        [1.0, 0.2],
        [2.0, 0.1],
        [0.5, 2.0],
    ]
    model = LinearModelStub()

    explanation = explain_model(
        model,
        features,
        model_id="stub_model",
        feature_names=FEATURE_NAMES,
        background_features=features[:2],
        seed=5,
    )

    assert isinstance(explanation, ModelExplanation)
    assert explanation.model_id == "stub_model"
    assert explanation.method == "permutation_fallback"
    assert explanation.causal_claim is False
    assert explanation.local_contributions == []
    assert {item.feature for item in explanation.global_importance} == set(FEATURE_NAMES)
    assert all(item.contribution >= 0.0 for item in explanation.global_importance)
    assert all(isfinite(item.contribution) for item in explanation.global_importance)
    assert all(isfinite(item.value) for item in explanation.global_importance)
    assert any("SHAP" in limitation for limitation in explanation.limitations)


def test_random_forest_explanation_uses_impurity_importance():
    features = [
        [0.0, 0.0],
        [0.2, 1.0],
        [2.0, 0.1],
        [1.8, 1.1],
        [0.1, 0.2],
        [2.2, 0.8],
    ]
    labels = [0, 0, 1, 1, 0, 1]
    model = train_baseline(
        "random_forest",
        features,
        labels,
        FEATURE_NAMES,
        n_estimators=4,
        max_depth=2,
    )

    explanation = explain_model(model, features, feature_names=FEATURE_NAMES)

    assert explanation.method == "rf_impurity_importance"
    assert len(explanation.global_importance) == len(FEATURE_NAMES)
    assert all(item.contribution >= 0.0 for item in explanation.global_importance)
