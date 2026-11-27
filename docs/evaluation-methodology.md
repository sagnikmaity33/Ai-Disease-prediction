# Evaluation methodology

This document describes how the local prototype produces and interprets results.

## Dataset

- Generator: `backend/app/data/synthetic.py`, exposed through `generate_dataset_artifacts()` and `ensure_dataset_artifacts()`.
- Default rows: 3000.
- Schema: 13 UCI Cleveland heart-disease feature names plus a binary `target`.
- Random seed: `42` by default; changing the seed changes generated rows and partition assignment.
- Validation: schema checks, missing-value checks, range/outlier checks and target balance checks produce a `DataQualityReport`.
- Partitions: `IID` shuffles rows before assigning them to `Hospital A/B/C`; `non_iid` assigns different target/feature mixes to simulate heterogeneity.

## Centralized baselines

`backend/app/ml` evaluates three model families on the same generated holdout:

- Logistic regression.
- Random forest.
- Compact MLP with deterministic fallback when PyTorch is not installed.

Each baseline returns a `ModelEvaluation` with metrics and local feature contributions. Artifacts are stored under the configured artifacts directory; run metadata is written through `MLflowTracker`.

## Federated simulation

`backend/app/federated` implements FedAvg over three hospital clients:

1. Each client trains locally on its own partition; raw rows never leave the client.
2. The server aggregates numeric parameters with FedAvg after each round.
3. A shared holdout evaluator scores the aggregated global model after each round.
4. Per-round client metrics, aggregated parameter hashes and the final model are persisted locally.

Backend selection is `auto`, `simulation` or `flower`. `auto` uses Flower only when Flower 1.x and its local simulation extras are available; otherwise it uses the deterministic stdlib simulation.

## Metrics

Reported metrics live in `backend/app/schemas/model.py`:

- `accuracy`: correct predictions divided by support.
- `precision`, `recall`, `f1`: positive-class metrics.
- `roc_auc`: area under the ROC curve.
- `pr_auc`: area under the precision-recall curve.
- `specificity`: true-negative rate.
- `brier_score`: probability calibration error; lower is better.
- `confusion_matrix`: true/false negatives and positives.

`ExperimentMetrics` compares federated global metrics against centralized and local-only baselines.

## Tracking and reproducibility

- Default tracking URI: `sqlite:///./mlflow.db`, local only.
- Remote tracking URIs are rejected before MLflow import/configuration.
- Run params, metrics and artifact paths are recorded locally.
- Reproduce with fixed config: `rounds=5`, `local_epochs=2`, `seed=42`, IID or non-IID partition strategy.
- Run checks with `pytest` and `ruff check backend`; build the dashboard with `npm run build` in `frontend/`.

## Agent review

The seven-agent workflow consumes structured dataset, experiment, client and risk reports. The reviewer checks schema validity and evidence quality; low aggregate F1 (< 0.700) produces a high-severity finding and `needs_revision`. This is a guardrail outcome, not a system failure.

All agent outputs are experimental, require human review and must stay out of clinical workflows.
