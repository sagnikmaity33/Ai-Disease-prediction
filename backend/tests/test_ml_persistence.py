from pathlib import Path

from backend.app.ml.baselines import train_baseline
from backend.app.ml.persistence import load_model, load_model_metadata, persist_model
from backend.app.utils.enums import ModelRole, ModelType


def test_model_artifact_round_trip(tmp_path: Path):
    features = [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [0.5, 2.0]]
    labels = [0, 0, 1, 1]
    model = train_baseline(
        "logistic_regression",
        features,
        labels,
        ["feature_a", "feature_b"],
        epochs=40,
        learning_rate=0.2,
    )

    metadata = persist_model(
        model,
        "model_round_trip",
        version="0.1.0",
        role=ModelRole.CENTRALIZED,
        artifacts_dir=tmp_path,
    )

    assert metadata.id == "model_round_trip"
    assert metadata.model_type == ModelType.LOGISTIC_REGRESSION
    assert metadata.role == ModelRole.CENTRALIZED
    assert Path(metadata.artifact_path).exists()

    restored = load_model(metadata.artifact_path)
    assert restored.predict_proba(features) == model.predict_proba(features)

    restored_metadata = load_model_metadata(metadata.artifact_path)
    assert restored_metadata.name == metadata.name
    assert restored_metadata.parameters == metadata.parameters
