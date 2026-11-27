# Development roadmap

Status is updated by the parent at the end of each phase. A phase is complete only after its tests are executed and passing.

| Phase | Scope | Status | Verification |
| --- | --- | --- | --- |
| 1 | Architecture, shared schemas, FastAPI scaffold, SQLite init, health endpoint, basic tests, frontend scaffold | in progress | `pytest`, `ruff check`, frontend build |
| 2 | Data pipeline, quality report, IID/non-IID partitions, three clients | pending | partition + leakage tests |
| 3 | LogReg/RF/MLP baselines, metrics, artifacts, explainability | pending | ML tests |
| 4 | Flower FedAvg simulation, rounds, client metrics, checkpointing | pending | FL tests + IID/non-IID runs |
| 5 | LangGraph agents, OpenRouter factory, structured output, guardrails | pending | agent tests incl. failure paths |
| 6 | Full API routes, services, persistence, integration tests | pending | API/integration tests |
| 7 | Dashboard pages consuming real APIs | pending | frontend build + API integration |
| 8 | End-to-end run and documentation completion | pending | E2E test + acceptance checklist |

## Phase 1 decisions

- Parent owns shared contracts and integration points; lanes never edit them concurrently.
- Dependency majors pinned to one generation each; Flower 1.x and LangChain/LangGraph 1.x chosen deliberately.
- Health endpoint is the first real backend behavior; no placeholder dashboard data.
- Lane work begins after the Phase 1 commit establishes the worktree base.
