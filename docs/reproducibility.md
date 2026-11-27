# Reproducibility

Phase 9 results are intended to be rerun locally from a recorded configuration. Every run
writes structured JSON rather than relying on console output.

## What is recorded

`ResearchExperimentConfig` is validated and hashed into `config_hash`. Each result stores:

- dataset kind, name, version and content hash;
- prepared dataset hash, split seed, partition seed and test size;
- feature names, target column, imputation values and preprocessing description;
- client sample counts and class distributions;
- experiment id, model, seed and partition strategy;
- training configuration, rounds, per-round hashes and final metrics;
- execution mode, requested backend, used backend, fallback reason and Flower version;
- Python and installed library versions;
- artifact path and local tracking run id/path;
- explicit limitations.

The top-level `research_run.json` also stores `summary`, `comparison` and the full config.

## Determinism rules

- Synthetic data generation uses `random.Random(seed)` and is stable for a fixed seed.
- Pima data identity is the SHA-256 hash of the supplied CSV bytes; the file is never modified.
- Train/test splitting and non-IID quotas derive from the configured seed.
- Missing-value medians are computed from training rows only.
- Client shuffling and dropout masks derive from `(seed, client_id, round_number, purpose)`.
- FedAvg uses the fixed `Hospital A/B/C` order and sample weighting.
- Results use the same metric implementation as the API/ML layers; undefined values stay `None`.

A rerun with the same `config_hash`, dependency versions and local CSV hash should produce the
same metrics and parameter hashes. Minor library differences can change floating-point output;
the run record includes versions to make that visible.

## Tracking

The default tracking URI is local SQLite: `sqlite:///./mlflow.db`. Remote tracking URIs are
rejected before MLflow import or configuration. Use `--no-mlflow` for JSON-only file tracking.
When MLflow is enabled, runs, params, scalar metrics and result artifacts are written locally.

## Commands

```bash
.venv/bin/pytest -q
.venv/bin/ruff check backend
.venv/bin/python -m backend.scripts.run_research_experiment --help
```

A short reproducible smoke run:

```bash
FEDMED_MLFLOW_TRACKING_URI=sqlite:///./mlflow.db \
.venv/bin/python -m backend.scripts.run_research_experiment \
  --row-count 600 \
  --seeds 42 \
  --experiments E1 E2 E3 E4 E5 E6 \
  --rounds 1 \
  --centralized-epochs 5 \
  --output-dir ./research_results
```

## Artifact layout

The output directory contains one JSON artifact per experiment/seed pair, plus:

- `research_run.json`: full run with summary and comparison report.
- `comparison_report.json`: structured comparisons and explicit limitations.

No raw patient rows, local CSV contents or client training matrices are written to artifacts.
