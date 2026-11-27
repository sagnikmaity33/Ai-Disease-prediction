# FedMed-AI — Project Contract

Disease Prediction using Federated Learning Architecture with Agentic AI — Modeling, Training and Decision Making.

## Scope

Build a functional **local prototype**. Three simulated hospitals train independently on separate partitions. A coordinator aggregates with FedAvg. Experiments are evaluated, explained, analyzed by LangGraph agents, persisted in SQLite and shown in a React dashboard.

Explicitly out of scope: cloud deployment, Kubernetes, AWS/Terraform, production hospital integrations, production infrastructure, clinical validation, automatic clinical decisions or model promotion.

All outputs are experimental and not diagnostic.

## Hard rules

1. Raw hospital training data is never pooled for federated learning and never sent to agents or OpenRouter.
2. Agents receive deterministic reports and metadata only, never raw patient rows or patient inputs.
3. Python calculates all metrics, explanations and drift; LLMs only interpret structured reports.
4. ML training and federated learning work with no LLM available.
5. Test data is never used for fitting preprocessors, training, tuning or partitioning clients.
6. Flower 1.x API only (`flwr>=1.13,<2.0`); LangChain/LangGraph 1.x only; Pydantic 2.x only. Do not mix API generations.
7. No fabricated metrics, citations or explanations. No clinical claims.
8. Retries are bounded; reviewer allows at most one controlled revision.
9. No push to remote. Parent integrates locally with `git merge --no-ff` and undoes with `git revert`.
10. Commit after each logical step; run tests before committing.

## Deliverables

Data ingestion/validation/quality, IID and non-IID deterministic partitioning into Hospital A/B/C, centralized baselines (LogReg, RF, MLP), local-only client models, Flower FedAvg simulation with 3 clients/5 rounds/2 local epochs/batch 32/lr 0.001 (all configurable), global and client evaluation (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, Brier, confusion matrix), MLflow tracking, explainability (RF importance + SHAP where compatible), 7 LangGraph agents (orchestrator, data quality, research, model analyst, risk/fairness, decision support, reviewer), OpenRouter LLM factory with env config and Pydantic structured output, prediction service, local monitoring/PSI drift, FastAPI v1 routes, SQLite persistence, React/TypeScript/Vite dashboard consuming real APIs, tests and docs.

## Phase order

1. Architecture and scaffold — current phase.
2. Data pipeline and partitioning.
3. ML baselines, evaluation and explainability.
4. Federated learning with Flower.
5. Agentic AI workflow with LangGraph and OpenRouter.
6. Backend integration and persistence.
7. Frontend dashboard.
8. End-to-end integration run.

Do not start a later phase before the current one is verified with tests.

## Acceptance criteria

Backend and frontend start; dataset loads and validates; IID/non-IID partitions work; centralized, local and federated training run; FedAvg rounds are recorded; global/client evaluation and comparisons work; MLflow tracking and artifacts work; explanations work; all agents run against real experiment data; LLM failure does not break ML; prediction, reports, persistence and dashboard work on real API responses; core/integration/E2E tests pass; docs are complete; README run instructions work locally on CPU.

## Ownership

Parent owns `pyproject.toml`, `.env.example`, `backend/app/schemas/**`, `backend/app/utils/**`, `backend/app/config.py`, `backend/app/main.py`, `backend/app/api/router.py`, `.opencode/**`, `AGENTS.md`, `opencode.jsonc` and all architecture/roadmap docs. Lane agents must not edit these files; they report needed changes to the parent instead.
