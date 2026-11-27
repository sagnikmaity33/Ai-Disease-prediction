# Architecture

## Boundaries

- **Data lane** (`backend/app/data/**`): ingestion, schema validation, quality checks, preprocessing, deterministic IID/non-IID partitioning. Emits `DataQualityReport` and partition metadata. Never returns raw client rows to other subsystems through service interfaces.
- **Model lane** (`backend/app/ml/**`, `backend/app/federated/**`): model factory, training, metrics, artifacts, explainability, drift, Flower simulation. Independent of FastAPI and LangGraph.
- **App lane** (`backend/app/api/**`, `backend/app/services/**`, `frontend/**`): HTTP contracts, orchestration services, background training status and dashboard. Consumes models/services through interfaces.
- **Parent-owned core**: shared Pydantic schemas, enums, exceptions, config, DB session, application assembly, dependency pins and architecture docs.

## Data flow

```
raw dataset -> validation + quality report -> train/test split
           -> preprocess (fit on train only) -> IID / non-IID partitions -> Hospital A/B/C
           -> centralized baselines / local-only models / Flower FedAvg
           -> metrics + round history + client metrics -> MLflow + artifacts
           -> deterministic reports -> LangGraph agents -> reviewer -> decision-support report
           -> SQLite -> FastAPI -> React dashboard
```

The agent graph never receives raw patient data. OpenRouter receives permitted structured summaries only.

## Federated learning

Flower 1.x, three simulated clients, FedAvg, configurable rounds/epochs/batch/lr/seed. Only model parameters and permitted metadata cross the client/server interface. FL alone is not a privacy guarantee: no differential privacy or secure aggregation is claimed.

## Agentic workflow

LangGraph state graph: Orchestrator -> Data Quality -> quality gate -> Experiment Execution -> Model Analyst -> Risk Analyst -> Research -> Decision Support -> Reviewer -> bounded revision -> report persistence -> END. Quality failure, execution failure and reviewer rejection terminate with recorded errors. Structured output is validated locally with Pydantic; invalid output gets one bounded retry.

## Persistence

SQLite via SQLAlchemy 2.x. Tables for dataset metadata, experiments, training status, models, predictions, reports, agent workflows and audit events. No raw patient data in agent logs.

## Dependency generations

Python 3.12; FastAPI/Pydantic 2.x/SQLAlchemy 2.x; scikit-learn 1.x; pandas 2.x/3.x; Flower 1.x; MLflow 3.x; LangGraph/LangChain 1.x; React 19; Vite 8; Recharts 3. PyTorch 2.x is an optional CPU extra and ML/FL paths have deterministic fallbacks. Verify actual installed APIs before each phase.

## Prototype limitations

Simulated hospitals, single local machine, CPU-only, no clinical validation, no production deployment, no automatic retraining or model promotion.
