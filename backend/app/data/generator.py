"""Deterministic, synthetic UCI-schema heart-disease-like row generation."""

from __future__ import annotations

import math
import random
import statistics

from backend.app.data.schema import (
    DEFAULT_ROW_COUNT,
    DEFAULT_SEED,
    FEATURE_NAMES,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    Dataset,
    Row,
    feature_key,
)
from backend.app.utils.exceptions import DataQualityError, InputValidationError

GENERATOR_VERSION = "1.0.0"
SYNTHETIC_TARGET_PREVALENCE = 0.46
GENERATOR_NOTES = (
    "Synthetic rows using UCI Cleveland feature names and ranges; "
    "experimental prototype data, not clinical or diagnostic data."
)

_IntChoice = tuple[int, float]


def _weighted_choice(rng: random.Random, choices: tuple[_IntChoice, ...]) -> int:
    draw = rng.random()
    cumulative = 0.0
    for value, probability in choices:
        cumulative += probability
        if draw < cumulative:
            return value
    return choices[-1][0]


def _gauss_int(rng: random.Random, mean: float, std: float, low: int, high: int) -> int:
    value = min(max(rng.gauss(mean, std), low), high)
    return int(round(value))


def _latent_risk(row: Row) -> float:
    """Compute a deterministic synthetic log-odds score; not a clinical model."""
    age = float(row["age"])
    cp = int(row["cp"])
    trestbps = float(row["trestbps"])
    chol = float(row["chol"])
    restecg = int(row["restecg"])
    thalach = float(row["thalach"])
    oldpeak = float(row["oldpeak"])
    slope = int(row["slope"])
    ca = int(row["ca"])
    thal = int(row["thal"])
    return (
        0.024 * (age - 52)
        + 0.55 * int(row["sex"])
        + 0.75 * (1 if cp in (2, 3) else 0)
        - 0.35 * (1 if cp == 0 else 0)
        + 0.010 * (trestbps - 130)
        + 0.004 * (chol - 240)
        + 0.40 * int(row["fbs"])
        + 0.30 * (1 if restecg == 1 else 0)
        - 0.018 * (thalach - 150)
        + 0.85 * int(row["exang"])
        + 0.30 * oldpeak
        + 0.35 * (1 if slope == 2 else 0)
        - 0.25 * (1 if slope == 0 else 0)
        + 0.50 * ca
        + 0.50 * (1 if thal == 3 else 0)
        - 0.35 * (1 if thal == 1 else 0)
    )


def generate_synthetic_dataset(
    row_count: int = DEFAULT_ROW_COUNT,
    seed: int = DEFAULT_SEED,
) -> Dataset:
    """Generate reproducible synthetic rows with UCI Cleveland feature names."""
    if row_count < 2:
        raise InputValidationError("row_count must be at least 2")

    rng = random.Random(seed)
    rows: Dataset = []
    risks: list[float] = []

    for index in range(row_count):
        age = rng.randint(29, 77)
        sex = _weighted_choice(rng, ((0, 0.32), (1, 0.68)))
        cp = _weighted_choice(rng, ((0, 0.47), (1, 0.16), (2, 0.29), (3, 0.08)))
        trestbps = _gauss_int(rng, 131, 17, 94, 200)
        chol = _gauss_int(rng, 246, 52, 126, 564)
        fbs = 1 if rng.random() < 0.15 else 0
        restecg = _weighted_choice(rng, ((0, 0.48), (1, 0.49), (2, 0.03)))
        thalach = _gauss_int(rng, 150, 22, 71, 202)
        exang = 1 if rng.random() < 0.33 else 0
        oldpeak = round(min(max(rng.gammavariate(1.6, 0.65), 0.0), 6.2), 1)
        slope = _weighted_choice(rng, ((0, 0.40), (1, 0.49), (2, 0.11)))
        ca = _weighted_choice(rng, ((0, 0.58), (1, 0.21), (2, 0.12), (3, 0.06), (4, 0.03)))
        thal = _weighted_choice(rng, ((1, 0.10), (2, 0.66), (3, 0.24)))

        row: Row = {
            ROW_ID_COLUMN: index,
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
        risks.append(_latent_risk(row) + rng.gauss(0.0, 0.7))
        rows.append(row)

    mean_risk = statistics.fmean(risks)
    intercept = math.log(SYNTHETIC_TARGET_PREVALENCE / (1 - SYNTHETIC_TARGET_PREVALENCE))
    for row, risk in zip(rows, risks, strict=True):
        log_odds = risk - mean_risk + intercept
        probability = 1.0 / (1.0 + math.exp(-log_odds))
        row[TARGET_COLUMN] = 1 if rng.random() < probability else 0

    if len({feature_key(row) for row in rows}) != len(rows):
        raise DataQualityError("Synthetic generator produced duplicate feature rows")
    return rows


def feature_names() -> tuple[str, ...]:
    """Return UCI feature names in canonical order."""
    return FEATURE_NAMES
