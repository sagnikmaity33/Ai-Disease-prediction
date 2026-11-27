# Experimental design

Phase 9 defines a fixed set of six local research experiments. The runner in
`backend/app/research/runner.py` executes them from one validated configuration.

## Experiment set

| ID | Experiment | Model | Partition | Purpose |
| --- | --- | --- | --- | --- |
| E1 | Centralized logistic regression | Pure-Python logistic baseline | IID | Simple linear reference |
| E2 | Centralized random forest | Pure-Python random forest | IID | Nonlinear tree reference |
| E3 | Centralized MLP | `FederatedModel` MLP | IID | Upper-bound neural reference with FL-compatible architecture |
| E4 | Three local-only MLP clients | `FederatedModel` MLP | IID | No-aggregation reference |
| E5 | Federated MLP, IID | `FederatedModel` MLP + FedAvg | IID | Federated result under balanced labels |
| E6 | Federated MLP, non-IID | `FederatedModel` MLP + FedAvg | Label-skew non-IID | Federated result under heterogeneity |

E3, E4, E5 and E6 share the same model class, hidden dimensions, dropout, learning rate and
fixed-bounds feature scaling. E1 and E2 use their own baseline-specific preprocessing, so
comparisons involving them are directional only.

## Data protocol

- Synthetic data is generated deterministically from the configured seed and row count.
- Pima data is loaded from an explicit local CSV path; no URL or automatic download is used.
- The test split is created before partitioning, imputation, scaling, client assignment
  or fitting.
- Missing values are imputed with training-set medians only.
- Exact train/test and cross-client feature duplicates are rejected before fitting.
- IID partitions are label-balanced round-robin assignments.
- Non-IID partitions are deterministic label-skew quotas, not temporal or feature shift.

## Metrics and aggregation

Final holdout metrics use the shared `Metrics` schema. Multi-seed summaries report the value
for each seed, the arithmetic mean and the sample standard deviation. With one seed the
standard deviation is reported as `0.0`.

Undefined metrics remain `None` with an `undefined_reason`; they are not coerced to zero.
Client metrics in `ClientMetrics` describe fit to local training rows and are not holdout
estimates. For E4, `client_holdout_metrics` contains each local model's shared-holdout result.

## Execution modes

Every result records `execution_mode`, `backend_requested`, `backend_used`, `fallback_reason`,
`flower_version` and runtime versions.

- `stdlib` always uses explicit local FedAvg and is the default.
- `flower` requires usable Flower 1.x with simulation extras; it never silently falls back.
- `auto` attempts Flower and records a fallback only when Flower is unavailable or fails.

The stdlib loop and Flower adapter follow the same client order, derived seeds and
sample-weighted FedAvg arithmetic, but they are separate execution paths. A fallback result
must never be reported as a Flower run.

## Valid comparisons

The generated `comparison_report.json` permits only these interpretations:

- E3 vs E5: central MLP versus federated MLP under IID partitioning.
- E5 vs E6: federated MLP under IID versus label-skew partitioning.
- E4 vs E5: local-only client models versus the aggregated federated model.
- E1/E2 vs E3: baseline families with different preprocessing; directional only.

No result supports clinical validity, real-hospital performance, privacy guarantees or
production readiness.

## Usage

```bash
FEDMED_MLFLOW_TRACKING_URI=sqlite:///./mlflow.db \
.venv/bin/python -m backend.scripts.run_research_experiment \
  --seeds 42 43 44 \
  --rounds 3 \
  --local-epochs 2 \
  --output-dir ./research_results
```

For an explicitly supplied local CSV:

```bash
.venv/bin/python -m backend.scripts.run_research_experiment \
  --dataset-kind pima \
  --pima-csv /absolute/path/to/pima.csv \
  --experiments E3 E4 E5 E6 \
  --no-mlflow \
  --output-dir ./research_results
```
