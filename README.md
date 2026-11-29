# FedMed-AI

Federated disease prediction with agentic AI — a **local, experimental research prototype**.

This system is not a clinical product. All outputs are experimental and not diagnostic.



## Quick start

```bash

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3.0"
cp .env.example .env
uvicorn backend.app.main:app --reload --port 8000
```



Health check: `GET http://127.0.0.1:8000/api/v1/health`

Run tests: `pytest`

Lint: `ruff check backend`

Full local setup and API endpoint walkthrough: `docs/local-setup-and-api-guide.md`.

Frontend:

```bash
cd frontend
npm install
npm run dev
```

See `docs/architecture.md`, `docs/SPEC.md`, `docs/development-roadmap.md`, `docs/privacy-and-security.md`, `docs/limitations.md`, `docs/evaluation-methodology.md`, `docs/experimental-design.md`, `docs/reproducibility.md`, `docs/agent-evaluation.md` and `docs/local-setup-and-api-guide.md` for design, phase status, local setup and guardrails.

Run the reproducible Phase 9 research suite:

```bash
.venv/bin/python -m backend.scripts.run_research_experiment \
  --seeds 42 --rounds 1 --output-dir ./research_results
```

## Multi-agent workflow

The parent/architect owns shared contracts, dependency files and integration. Three lanes own independent modules:

| Lane | Owns |
| --- | --- |
| data | `backend/app/data/**`, `backend/app/research/datasets.py`, `backend/datasets/**`, `docs/dataset-documentation.md` |
| model | `backend/app/ml/**`, `backend/app/federated/**`, `backend/app/research/**`, `backend/app/monitoring/**`, `backend/scripts/run_research_experiment.py`, `docs/ml-methodology.md`, `docs/federated-learning.md`, `docs/evaluation-methodology.md`, `docs/experimental-design.md`, `docs/reproducibility.md`, `docs/agent-evaluation.md` |
| app | `backend/app/api/**`, `backend/app/services/**`, `frontend/**` |

`backend/app/agent/**`, `backend/app/schemas/**`, `backend/app/utils/**`, `pyproject.toml` and architecture docs are parent-owned until the contracts are stable.
