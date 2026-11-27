"""JSON persistence for federated experiment results and global model state."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.config import Settings, get_settings
from backend.app.federated.result import FederatedExperimentResult
from backend.app.ml.persistence import resolve_artifacts_dir


def _safe_part(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )


def resolve_federated_artifact_path(
    experiment_name: str,
    run_id: str,
    artifacts_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Return the unique artifact file used by one federated run."""
    directory = resolve_artifacts_dir(artifacts_dir, settings)
    return directory / f"federated_{_safe_part(experiment_name)}_{_safe_part(run_id)}.json"


def persist_federated_result(
    result: FederatedExperimentResult,
    artifacts_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Write rounds, parameters and global model state as deterministic JSON."""
    destination = resolve_federated_artifact_path(
        result.experiment_name,
        result.tracking_run_id,
        artifacts_dir,
        settings or get_settings(),
    )
    payload = result.model_dump(mode="json")
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def load_federated_result(path: str | Path) -> FederatedExperimentResult:
    """Load a persisted federated result, validating it against the shared schemas."""
    source = Path(path)
    return FederatedExperimentResult.model_validate_json(source.read_text(encoding="utf-8"))
