"""Sample-weighted FedAvg aggregation and deterministic parameter hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence


def fedavg(updates: Sequence[tuple[int, Sequence[float]]]) -> list[float]:
    """Average client vectors weighted by their local training sample counts."""
    if not updates:
        raise ValueError("FedAvg requires at least one client update")
    width = len(updates[0][1])
    if width == 0:
        raise ValueError("client parameter vectors must not be empty")
    total_samples = 0
    for samples, vector in updates:
        if samples <= 0:
            raise ValueError("client sample counts must be positive")
        if len(vector) != width:
            raise ValueError("client parameter vectors must have the same length")
        total_samples += samples
    averaged: list[float] = []
    for index in range(width):
        weighted_sum = sum(samples * float(vector[index]) for samples, vector in updates)
        averaged.append(weighted_sum / total_samples)
    return averaged


def parameters_hash(parameters: Sequence[float]) -> str:
    """Return a stable SHA-256 digest of rounded FedAvg parameters."""
    canonical = json.dumps(
        [round(float(value), 12) for value in parameters],
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
