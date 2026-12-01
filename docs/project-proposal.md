# FedMed-AI — Project Proposal

**Project Title:** FedMed-AI: Disease Prediction using Federated Learning Architecture with Agentic AI — Modeling, Training and Decision Making  
**Type:** Local experimental research prototype  
**Repository:** `sagnikmaity33/Ai-Disease-prediction`  
**Date:** 2026-05-31  

> **Important disclaimer:** FedMed-AI is an experimental local prototype. All outputs, predictions, reports, explanations and agent recommendations are **experimental and not diagnostic**. The system is not clinically validated, not a medical device, and must not be used for clinical decision-making.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Scope and Non-Goals](#4-scope-and-non-goals)
5. [System Architecture](#5-system-architecture)
6. [Data Pipeline and Leakage Controls](#6-data-pipeline-and-leakage-controls)
7. [Federated Learning Design](#7-federated-learning-design)
8. [Machine Learning and Evaluation](#8-machine-learning-and-evaluation)
9. [Agentic AI Workflow](#9-agentic-ai-workflow)
10. [Backend, Persistence and API](#10-backend-persistence-and-api)
11. [Frontend Dashboard](#11-frontend-dashboard)
12. [Privacy, Security and Governance](#12-privacy-security-and-governance)
13. [Experimental Design and Validation](#13-experimental-design-and-validation)
14. [Implementation Status and Roadmap](#14-implementation-status-and-roadmap)
15. [Local Setup and Reproducibility](#15-local-setup-and-reproducibility)
16. [Limitations and Future Work](#16-limitations-and-future-work)
17. [References](#17-references)

---

## 1. Executive Summary

FedMed-AI is a local, CPU-runnable research prototype that explores how **federated learning** and **agentic AI** can be combined for experimental disease-risk prediction workflows. The system simulates three hospitals (Hospital A, B, C) that train models on local partitions without pooling raw patient rows. A coordinator aggregates local updates using **Federated Averaging (FedAvg)**. Model outputs, metrics, explainability artifacts and data-quality reports are then interpreted by a **LangGraph-based agent workflow** that produces structured, human-review-required decision-support reports.

The prototype includes:

- Deterministic synthetic dataset generation and explicit local Pima CSV research loading.
- IID and non-IID partitioning with leakage checks.
- Centralized baselines (Logistic Regression, Random Forest, MLP), local-only training, and Flower/FedAvg federated simulation.
- Evaluation with accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, Brier score and confusion matrix.
- MLflow-compatible local tracking and artifact persistence.
- FastAPI v1 endpoints, SQLite persistence, and a React/TypeScript/Vite dashboard.
- Optional OpenRouter-backed LLM interpretation with deterministic offline fallback.

---

## 2. Problem Statement

Healthcare prediction models often benefit from data across institutions, but centralizing clinical data raises privacy, governance, and operational concerns. Federated learning addresses part of this problem by training models across distributed clients while keeping raw data local. However, federated ML systems still require careful evaluation, transparency, drift awareness, and human-readable interpretation before any research finding can be acted upon.

FedMed-AI investigates a practical local prototype for this setting:

- Can simulated hospitals train useful local and federated models without sharing raw rows?
- Can centralized, local-only, and federated strategies be compared under controlled IID/non-IID conditions?
- Can agentic AI summarize structured experiment outputs safely, without receiving raw patient data or making clinical claims?

---

## 3. Objectives

| ID | Objective | Outcome |
|---|---|---|
| O1 | Build a deterministic local data pipeline | Synthetic generation, validation, quality reports, train/test split, IID/non-IID partitioning |
| O2 | Implement ML baselines and evaluation | LogReg/RF/MLP baselines, full metric suite, explainability, artifacts |
| O3 | Simulate federated learning | 3-client FedAvg simulation with round history, client metrics, checkpointing |
| O4 | Add agentic interpretation | 7-node LangGraph workflow with structured outputs, reviewer, bounded retries |
| O5 | Expose real APIs and UI | FastAPI routes, SQLite persistence, React dashboard consuming real API responses |
| O6 | Ensure research guardrails | No raw-data sharing to agents/LLM, no clinical claims, deterministic fallback, tests/docs |

---

## 4. Scope and Non-Goals

### In Scope

- Local functional prototype running on CPU.
- Three simulated hospitals with separate partitions.
- Centralized, local-only, and federated training/evaluation.
- Deterministic reports, metrics, explainability, and local tracking.
- Agentic analysis over structured reports only.
- SQLite persistence and React dashboard.

### Explicitly Out of Scope

- Cloud deployment, Kubernetes, AWS/Terraform, production infrastructure.
- Real hospital integrations or real patient data ingestion pipelines.
- Clinical validation, diagnosis, treatment recommendation, or automatic model promotion.
- Differential privacy, secure aggregation, or production-grade privacy guarantees.
- Automatic retraining in production.

---

## 5. System Architecture

The system is organized into parent-owned core contracts and three implementation lanes: data, model, and app.

![FedMed-AI System Block Diagram](images/system-block-diagram.png)

### Architectural Boundaries

| Layer | Ownership | Responsibilities | Key Paths |
|---|---|---|---|
| Parent core | Parent | Shared schemas, config, DB session, app assembly, dependency pins, docs | `backend/app/schemas/**`, `backend/app/config.py`, `backend/app/main.py`, `docs/**` |
| Data lane | Data | Ingestion, validation, quality, preprocessing, IID/non-IID partitioning | `backend/app/data/**`, `backend/app/research/datasets.py`, `backend/datasets/**` |
| Model lane | Model | Baselines, metrics, explainability, Flower FedAvg, tracking, research runner | `backend/app/ml/**`, `backend/app/federated/**`, `backend/app/research/**`, `backend/scripts/run_research_experiment.py` |
| App lane | App | FastAPI routes, services, persistence, frontend dashboard | `backend/app/api/**`, `backend/app/services/**`, `frontend/**` |
| Agent layer | Parent/model integration | LangGraph workflow, structured reports, reviewer guardrails | `backend/app/agents/**` |

### End-to-End Data Flow

```text
Raw/Synthetic Dataset
  -> Validation + DataQualityReport
  -> Stratified train/test split (holdout isolated)
  -> Preprocess (fit on train only)
  -> IID / Non-IID partitions (Hospital A/B/C)
  -> Centralized / Local-only / Flower FedAvg training
  -> Metrics + round history + client metrics + explanations
  -> MLflow/local artifacts + SQLite persistence
  -> Deterministic structured reports
  -> LangGraph agents (optional OpenRouter, deterministic fallback)
  -> FastAPI /api/v1
  -> React dashboard
```

---

## 6. Data Pipeline and Leakage Controls

![Data Pipeline and Leakage Controls](images/data-pipeline.png)

### Dataset Contract

The default dataset follows a UCI Cleveland heart-disease-style 13-feature schema plus binary target. The canonical feature contract is defined in `backend/app/data/schema.py` and hashed into `SCHEMA_HASH`.

| Feature | Type | Role | Range/Values |
|---|---|---|---|
| `age` | int64 | numerical | 29-77 |
| `sex` | int64 | categorical | 0-1 |
| `cp` | int64 | categorical | 0-3 |
| `trestbps` | int64 | numerical | 94-200 |
| `chol` | int64 | numerical | 126-564 |
| `fbs` | int64 | categorical | 0-1 |
| `restecg` | int64 | categorical | 0-2 |
| `thalach` | int64 | numerical | 71-202 |
| `exang` | int64 | categorical | 0-1 |
| `oldpeak` | float64 | numerical | 0.0-6.2 |
| `slope` | int64 | categorical | 0-2 |
| `ca` | int64 | categorical | 0-4 |
| `thal` | int64 | categorical | 1-3 |
| `target` | int64 | target | 0-1 |

### Quality and Validation

The data lane produces a `DataQualityReport` containing:

- Schema validity, missing values, invalid values, duplicates.
- Column profiles (dtype, missing/invalid counts, min/max/mean/std where applicable).
- IQR-based outlier detection for continuous features only.
- Class balance findings.
- Deterministic timestamps for reproducible reports.

### Partitioning

| Strategy | Description |
|---|---|
| IID | Stratified train/test split, then round-robin class-balanced assignment of training rows to Hospital A/B/C |
| Non-IID | Stratified train/test split, then deterministic label-skew quotas around global positive rate |

### Leakage Controls

- Holdout test set is created before partitioning or preprocessing.
- Preprocessors/scalers are fit on training data only.
- `assert_no_split_leakage` checks disjoint train/test IDs, disjoint client IDs, full train coverage, and no exact feature duplicates across splits/clients.
- Research loader rejects train/test and cross-client duplicates before fitting.

---

## 7. Federated Learning Design

![Federated Learning Flow](images/federated-learning-flow.png)

### FedAvg Simulation

FedMed-AI simulates three in-process hospital clients and one coordinator. The default configuration is configurable through `TrainingConfiguration` and settings:

| Parameter | Default | Notes |
|---|---:|---|
| Clients | 3 | Hospital A, B, C |
| Rounds | 5 | Configurable |
| Local epochs | 2 | Configurable |
| Batch size | 32 | Configurable |
| Learning rate | 0.001 | Configurable |
| Seed | 42 | Deterministic runs |
| Partition strategy | IID | IID or non-IID |

### Execution Modes

| Mode | Behavior |
|---|---|
| `stdlib` | Deterministic local FedAvg loop; default for research runs |
| `flower` | Requires Flower 1.x simulation support; no silent fallback |
| `auto` | Attempts Flower and records fallback reason if unavailable/fails |

### Privacy Boundary

Only model parameters and permitted metadata cross the client/server boundary in simulation. Raw patient rows are never pooled for federated training and never sent to agents or LLMs. This is a simulation privacy boundary, **not** a formal privacy guarantee: no differential privacy or secure aggregation is claimed.

---

## 8. Machine Learning and Evaluation

### Models

| Family | Role | Notes |
|---|---|---|
| Logistic Regression | Centralized baseline | Interpretable linear baseline |
| Random Forest | Centralized baseline | Nonlinear tree ensemble baseline |
| MLP | Centralized/local/federated | Shared architecture for E3-E6 comparisons in research design |

### Metrics

All metrics are computed by Python code, not by LLMs. The shared `Metrics` schema supports:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC
- PR-AUC
- Specificity
- Brier score
- Confusion matrix
- Support and `undefined_reason` for undefined cases

### Explainability

- Global feature importance for compatible models (e.g., Random Forest importance).
- SHAP/local contribution support where compatible.
- Linear coefficient contribution explanation for prediction service logistic model.
- Explanations are associative/experimental; no causal claims.

### Tracking

- MLflow-compatible local tracking.
- Local `sqlite:///` or file-based tracking URIs accepted; remote tracking rejected by design.
- Artifacts and experiment results persisted locally.

---

## 9. Agentic AI Workflow

![LangGraph Agent Workflow](images/agent-workflow.png)

The agent workflow interprets structured experiment outputs. It is designed to be safe-by-default and useful in offline mode.

### Node Sequence

1. **Orchestrator** — validates request and initializes workflow state.
2. **Data Quality** — reviews `DataQualityReport`.
3. **Research** — summarizes local docs/computed reports; external lookup is opt-in.
4. **Model Analyst** — interprets computed metrics and client metrics.
5. **Risk/Fairness** — produces risk report with limitations.
6. **Decision Support** — produces experimental report with `human_review_required=true`.
7. **Reviewer** — approves, requests bounded revision, or rejects.

### Guardrails

- Agents receive deterministic reports and metadata only — no raw patient rows or patient inputs.
- OpenRouter is optional; `OPENROUTER_API_KEY` is not required.
- If LLM/structured output fails, deterministic Python-generated reports are used.
- Reviewer can trigger bounded retries (`max_retries`, capped by schema).
- No automatic model promotion or clinical decision.

---

## 10. Backend, Persistence and API

### Technology

- **FastAPI** for HTTP API.
- **Pydantic 2.x** for request/response schemas.
- **SQLAlchemy 2.x + SQLite** for local persistence.
- **MLflow** for local experiment tracking.

### Database Records

SQLite stores metadata and outputs for:

- Datasets
- Experiments
- Predictions
- Reports

Raw patient rows are not stored as agent logs. Prediction records store input hash and output, not raw feature payloads.

### Implemented API Surface

Base prefix: `/api/v1`

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/datasets` | List datasets (ensures default dataset) |
| POST | `/datasets/generate` | Generate/register synthetic dataset |
| GET | `/datasets/{dataset_id}/quality` | Data quality report |
| GET | `/datasets/{dataset_id}/partitions` | Partition metadata |
| GET | `/experiments` | List experiments |
| POST | `/experiments` | Create experiment |
| GET | `/experiments/{experiment_id}` | Get experiment |
| POST | `/experiments/{experiment_id}/run` | Run experiment |
| GET | `/experiments/{experiment_id}/metrics` | Metrics/comparisons |
| POST | `/predictions` | Create experimental prediction |
| GET | `/predictions` | List prediction records |
| GET | `/predictions/{prediction_id}` | Get prediction record |
| GET | `/reports` | List reports |
| POST | `/reports/analyze` | Run agent analysis/report workflow |
| GET | `/reports/{report_id}` | Get report |
| POST | `/agents/analyze` | Run agent analysis workflow |
| GET | `/monitoring` | Monitoring/performance history |

---

## 11. Frontend Dashboard

The frontend is a React 19 + TypeScript + Vite dashboard that consumes real backend APIs. It includes views for overview, datasets, experiments, training, predictions, reports, and monitoring.

![FedMed-AI Dashboard Screenshot](images/dashboard-screenshot.png)

### Frontend Responsibilities

- Display dataset and quality information.
- Create and run experiments.
- Visualize metrics, round history and comparisons.
- Submit prediction requests and inspect stored prediction records.
- View agent reports and monitoring state.
- Clearly present experimental/non-diagnostic status.

---

## 12. Privacy, Security and Governance

### Privacy Controls

- Raw hospital training data is never pooled for federated learning.
- Agents receive deterministic reports and metadata only.
- OpenRouter receives permitted structured summaries only; no raw patient rows.
- Prediction storage uses input hash, not raw feature rows.
- Local SQLite/MLflow defaults; remote tracking URIs are rejected.

### Governance Controls

- LLMs do not compute metrics, explanations, or drift.
- ML/FL paths work without LLM availability.
- Reviewer enforces structured report checks and bounded revision.
- All outputs marked experimental; human review required.
- No automatic clinical decisions or model promotion.

### Security Notes

- `.env` contains local secrets/config and should not be committed.
- Default install is local-only; no external cloud dependency required.
- CORS/dev proxy are configured for local development.

---

## 13. Experimental Design and Validation

Phase 9 defines reproducible research experiments E1-E6.

| ID | Experiment | Model | Partition | Purpose |
|---|---|---|---|---|
| E1 | Centralized logistic regression | LogReg | IID | Linear reference |
| E2 | Centralized random forest | RF | IID | Nonlinear tree reference |
| E3 | Centralized MLP | MLP | IID | Neural reference, FL-compatible architecture |
| E4 | Three local-only MLP clients | MLP | IID | No-aggregation reference |
| E5 | Federated MLP | MLP + FedAvg | IID | Federated under balanced labels |
| E6 | Federated MLP | MLP + FedAvg | Non-IID | Federated under label skew |

### Valid Comparison Rules

- E3 vs E5: centralized MLP vs federated MLP under IID.
- E5 vs E6: federated IID vs federated label-skew non-IID.
- E4 vs E5: local-only vs aggregated federated.
- E1/E2 vs E3: directional only due to different model families/preprocessing.

### Verification Evidence

From project roadmap/status documentation:

- Phase 8 acceptance: `pytest -q` passed (63 tests), `ruff check backend` clean, frontend build succeeded, end-to-end API smoke run completed.
- Phase 9 acceptance: research validation audit/docs added, E1-E6 runner added, `pytest -q` passed (79 tests), `ruff check backend` clean.

*These are recorded project verification results; run them locally in your environment to reproduce.*

---

## 14. Implementation Status and Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Architecture, shared schemas, scaffold, health endpoint, basic tests | Complete |
| 2 | Data pipeline, quality report, IID/non-IID partitions | Complete |
| 3 | Baselines, metrics, artifacts, explainability | Complete |
| 4 | Flower FedAvg simulation, rounds, client metrics, checkpointing | Complete |
| 5 | LangGraph agents, OpenRouter factory, structured output, guardrails | Complete |
| 6 | Full API routes, services, persistence, integration tests | Complete |
| 7 | Dashboard consuming real APIs | Complete |
| 8 | End-to-end run and documentation completion | Complete |
| 9 | Research validation, E1-E6 experiments, reproducibility, agent evaluation | Complete |

---

## 15. Local Setup and Reproducibility

### Backend Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional CPU torch extra
pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3.0"
cp .env.example .env
uvicorn backend.app.main:app --reload --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### Tests and Lint

```bash
pytest -q
ruff check backend
cd frontend && npm run build
```

### Research Runner

```bash
.venv/bin/python -m backend.scripts.run_research_experiment \
  --seeds 42 --rounds 1 --output-dir ./research_results
```

### Reproducibility Controls

- Deterministic seeds for generation, splits, partitioning, and training.
- Fixed schema hash and dataset metadata.
- Train-only fitting for preprocessors/imputation.
- Local tracking/artifact paths recorded in outputs.
- Explicit execution mode/fallback reason recorded for federated runs.

---

## 16. Limitations and Future Work

### Current Limitations

- Simulated hospitals on a single local machine; no real distributed deployment.
- No clinical validation, no EHR integration, no regulatory compliance claim.
- No differential privacy or secure aggregation.
- Synthetic/default dataset is not representative of real clinical populations.
- LLM outputs can be useful for summarization but are not authoritative; deterministic fallback is provided.
- Agent/reviewer decisions are quality-control aids, not clinical approvals.

### Future Work

- Add secure aggregation and differential privacy experiments.
- Evaluate on approved real-world datasets under proper governance.
- Add robust drift monitoring, calibration analysis, and fairness audits.
- Support asynchronous/real federated clients.
- Add authenticated multi-user deployment and audit logging.
- Conduct formal user studies for clinician/researcher dashboard usability.

---

## 17. References

### Project Documents

- `docs/SPEC.md` — Project contract and hard rules.
- `docs/architecture.md` — Architecture and boundaries.
- `docs/development-roadmap.md` — Phase status and acceptance evidence.
- `docs/dataset-documentation.md` — Dataset schema, quality, partitioning, leakage controls.
- `docs/federated-learning.md` — FedAvg simulation details.
- `docs/agent-workflow.md` — Agent graph and guardrails.
- `docs/experimental-design.md` — E1-E6 research design.
- `docs/evaluation-methodology.md` — Metrics and evaluation protocol.
- `docs/reproducibility.md` — Reproducibility guidance.
- `docs/privacy-and-security.md` — Privacy/security constraints.
- `docs/limitations.md` — Prototype limitations.
- `docs/local-setup-and-api-guide.md` — Local setup and API smoke tests.

### External Technologies

- Flower (Federated Learning): https://flower.ai/
- LangGraph: https://langchain-ai.github.io/langgraph/
- FastAPI: https://fastapi.tiangolo.com/
- Pydantic: https://docs.pydantic.dev/
- SQLAlchemy: https://www.sqlalchemy.org/
- MLflow: https://mlflow.org/
- React: https://react.dev/
- Vite: https://vite.dev/
