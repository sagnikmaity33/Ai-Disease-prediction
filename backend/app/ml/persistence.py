"""JSON artifact persistence for centralized baseline models."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.ml.baselines import BaselineModel, model_from_state
from backend.app.schemas.model import ModelMetadata
from backend.app.utils.enums import ModelRole
from backend.app.utils.timestamps import utc_now


def _safe_filename(model_id: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in model_id
    )


def resolve_artifacts_dir(
    artifacts_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Resolve and create the directory used for model artifacts."""
    configured = artifacts_dir or (settings or get_settings()).artifacts_dir
    path = Path(configured).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def persist_model(
    model: BaselineModel,
    model_id: str,
    *,
    name: str | None = None,
    version: str = "1.0.0",
    role: ModelRole | str = ModelRole.CENTRALIZED,
    parameters: dict[str, Any] | None = None,
    artifacts_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> ModelMetadata:
    """Write a baseline artifact and return its shared metadata."""
    if not model.is_fitted_:
        raise ValueError("model must be fitted before persistence")
    directory = resolve_artifacts_dir(artifacts_dir, settings)
    destination = directory / f"{_safe_filename(model_id)}.json"
    created_at = utc_now()
    payload = {
        "model_id": model_id,
        "name": name or model.name,
        "version": version,
        "role": str(role),
        "model_type": model.model_type.value,
        "parameters": parameters if parameters is not None else model.get_params(),
        "created_at": created_at.isoformat(),
        "state": model.state_dict(),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return ModelMetadata(
        id=model_id,
        name=payload["name"],
        version=version,
        model_type=model.model_type,
        role=role,
        parameters=payload["parameters"],
        artifact_path=str(destination),
        created_at=created_at,
    )


def load_model(path: str | Path) -> BaselineModel:
    """Load a baseline artifact written by :func:`persist_model`."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    try:
        state = payload["state"]
    except KeyError as exc:
        raise ValueError(f"artifact has no model state: {source}") from exc
    return model_from_state(state)


def load_model_metadata(path: str | Path) -> ModelMetadata:
    """Load metadata from a persisted baseline artifact."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    return ModelMetadata(
        id=payload["model_id"],
        name=payload["name"],
        version=payload["version"],
        model_type=payload["model_type"],
        role=payload["role"],
        parameters=payload["parameters"],
        artifact_path=str(source.resolve()),
        created_at=datetime.fromisoformat(payload["created_at"]),
    )
