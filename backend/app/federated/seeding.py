"""Deterministic seed derivation shared by clients and aggregation rounds."""

from __future__ import annotations

import hashlib


def derived_seed(base_seed: int, *parts: object) -> int:
    """Derive a stable non-negative seed from a base seed and labelled parts."""
    payload = ":".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)
