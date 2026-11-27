# Development roadmap

Status is updated by the parent at the end of each phase. A phase is complete only after its tests are executed and passing.

| Phase | Scope | Status | Verification |
| --- | --- | --- | --- |
| 1 | Architecture, shared schemas, FastAPI scaffold, SQLite init, health endpoint, basic tests, frontend scaffold | complete | `pytest`, `ruff check`, frontend build |
| 2 | Data pipeline, quality report, IID/non-IID partitions, three clients | complete | partition + leakage tests |
| 3 | LogReg/RF/MLP baselines, metrics, artifacts, explainability | complete | ML tests |
| 4 | Flower FedAvg simulation, rounds, client metrics, checkpointing | complete | FL tests + IID/non-IID runs |
| 5 | LangGraph agents, OpenRouter factory, structured output, guardrails | complete | agent tests incl. failure paths |
| 6 | Full API routes, services, persistence, integration tests | complete | API/integration tests |
| 7 | Dashboard pages consuming real APIs | complete | frontend build + API integration |
| 8 | End-to-end run and documentation completion | complete | E2E test + acceptance checklist |
| 9 | Research validation, E1-E6 experiments, reproducibility and agent evaluation | complete | research runner/validation tests + full `pytest`/`ruff` |

## Phase 1 decisions

- Parent owns shared contracts and integration points; lanes never edit them concurrently.
- Dependency majors pinned to one generation each; Flower 1.x and LangChain/LangGraph 1.x chosen deliberately.
- Health endpoint is the first real backend behavior; no placeholder dashboard data.
- Lane work begins after the Phase 1 commit establishes the worktree base.

## Phase 8 acceptance

- `pytest -q`: 63 passed, 1 dependency deprecation warning.
- `ruff check backend`: no lint findings.
- `npm run build`: production dashboard build succeeds with a bundle-size warning.
- End-to-end API smoke run with local SQLite/MLflow state:
  - `GET /api/v1/health` → `200`
  - `POST /api/v1/datasets/generate` → `200`
  - `POST /api/v1/experiments` → `201`
  - `POST /api/v1/experiments/{id}/run` → `200`, status `completed`
  - `GET /api/v1/experiments/{id}/metrics` → `200`, one comparison
  - `POST /api/v1/agents/analyze` → `200`; reviewer may return `needs_revision` / `rejected` for low F1
  - `POST /api/v1/predictions` → `200` with experimental output only
  - `GET /api/v1/monitoring` → `200`
- Documentation completed: `privacy-and-security.md`, `limitations.md`, `evaluation-methodology.md`.
- PyTorch is an optional CPU extra; the default install stays fast and all ML/FL paths have local fallbacks.

## Phase 9 acceptance

- Produced `docs/research-validation-audit.md` before implementation.
- Added explicit synthetic/Pima research dataset loading with hashes, train-only imputation and leakage checks.
- Added E1-E6 runner, multi-seed summaries, structured comparison report and local tracking metadata.
- Added deterministic agent-output validation with critical/warning checks.
- Added `backend/scripts/run_research_experiment.py` and reproducibility/experimental-design/agent-evaluation docs.
- `pytest -q`: 79 passed, 1 dependency deprecation warning.
- `ruff check backend`: no lint findings.

