# Local setup and API testing guide

This guide covers a CPU-only local run of the FedMed-AI prototype: install dependencies, start the API and dashboard, then exercise every implemented `/api/v1` endpoint with `curl`.

This is an experimental research prototype, not a clinical product. All predictions and reports are non-diagnostic.

## Prerequisites

- Python 3.12 (`pyproject.toml` requires `>=3.12,<3.13`).
- `pip` and `venv`.
- Node.js and npm compatible with the Vite version in `frontend/package.json`.
- `curl` and `python3` for the endpoint examples below.
- No cloud account, GPU, OpenRouter key, MLflow server or remote database is required.

## 1. Install the backend

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

PyTorch is an optional CPU extra. The ML and federated paths have deterministic fallbacks without it:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3.0"
```

Copy the environment template. The defaults are local-only and work without editing:

```bash
cp .env.example .env
```

Relevant settings from `.env.example` and `backend/app/config.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FEDMED_DATABASE_URL` | `sqlite:///./fedmed.db` | Local application database |
| `FEDMED_ARTIFACTS_DIR` | `./artifacts` | Local model/evaluation artifacts |
| `FEDMED_DATASETS_DIR` | `./backend/datasets` | Generated dataset and partition artifacts |
| `FEDMED_MLFLOW_TRACKING_URI` | `sqlite:///./mlflow.db` | Local tracking; remote URIs are rejected |
| `FEDMED_ROUNDS` | `5` | Default federated rounds |
| `FEDMED_LOCAL_EPOCHS` | `2` | Local epochs per round |
| `FEDMED_BATCH_SIZE` | `32` | Local training batch size |
| `FEDMED_LEARNING_RATE` | `0.001` | Learning rate |
| `OPENROUTER_API_KEY` | empty | Optional; agents use deterministic offline reports when unavailable |

## 2. Start the API

```bash
uvicorn backend.app.main:app --reload --port 8000
```

On startup the app initializes the SQLite database via `init_db()`. Verify it is running:

```bash
curl -sS http://127.0.0.1:8000/api/v1/health
curl -sS http://127.0.0.1:8000/          # name, docs and health URLs
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`; the raw OpenAPI schema is at `http://127.0.0.1:8000/openapi.json`.

## 3. Start the dashboard

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs at `http://127.0.0.1:5173` and proxies `/api` to `http://127.0.0.1:8000` (`frontend/vite.config.ts`). To validate a production build instead:

```bash
npm run build
npm run typecheck
```

## 4. Implemented endpoints

All paths are prefixed with `/api/v1` (`backend/app/api/router.py`).

| Method | Path | Request | Expected result |
| --- | --- | --- | --- |
| `GET` | `/health` | none | `200`, service status |
| `GET` | `/datasets` | none | `200`, list; creates the default dataset if needed |
| `POST` | `/datasets/generate` | none | `200`, `DatasetMetadata` |
| `GET` | `/datasets/{dataset_id}/quality` | path ID | `200`, `DataQualityReport` |
| `GET` | `/datasets/{dataset_id}/partitions` | path ID | `200`, non-IID partition metadata |
| `GET` | `/experiments` | none | `200`, list of experiments |
| `POST` | `/experiments` | `ExperimentCreate` JSON | `201`, experiment with status `pending` |
| `GET` | `/experiments/{experiment_id}` | path ID | `200`, experiment |
| `POST` | `/experiments/{experiment_id}/run` | path ID | `200`, experiment with status `completed` or `failed` |
| `GET` | `/experiments/{experiment_id}/metrics` | path ID | `200`, global/client metrics, rounds and comparisons |
| `POST` | `/predictions` | `PredictionRequest` JSON | `200`, experimental prediction |
| `GET` | `/predictions` | none | `200`, list of stored prediction records, newest first, without raw features |
| `GET` | `/predictions/{prediction_id}` | path ID | `200`, stored prediction record without raw features |
| `GET` | `/reports` | optional `?experiment_id=` | `200`, report records |
| `POST` | `/reports/analyze` | `AgentAnalysisRequest` JSON | `200`, same workflow response as `/agents/analyze` |
| `GET` | `/reports/{report_id}` | path ID | `200`, stored report |
| `POST` | `/agents/analyze` | `AgentAnalysisRequest` JSON | `200`, workflow status and reviewer result |
| `GET` | `/monitoring` | none | `200`, performance history and limitations |

Request body shapes (from `backend/app/schemas/`):

```json
// POST /experiments
{
  "name": "api smoke",
  "dataset_id": "<dataset id>",
  "description": "local guide run",
  "partition_strategy": "iid",
  "configuration": {"rounds": 1, "local_epochs": 1}
}
```

```json
// POST /agents/analyze and POST /reports/analyze
{"experiment_id": "<experiment id>", "include_research": true, "max_retries": 0}
```

```json
// POST /predictions
{"features": {"age": 1.0, "...": "all 13 feature names are required"}}
```

Use the shell snippet in the next section to generate the prediction payload from the real feature schema instead of typing all feature names.

## 5. End-to-end curl smoke test

Run from the repository root with the virtual environment activated and the API running. `python3 -m json.tool` makes responses readable; no `jq` is required.

```bash
BASE=http://127.0.0.1:8000/api/v1

curl -sS "$BASE/health" | python3 -m json.tool

DATASET_ID=$(curl -sS -X POST "$BASE/datasets/generate" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "dataset_id=$DATASET_ID"

curl -sS "$BASE/datasets/$DATASET_ID/quality" | python3 -m json.tool

EXP_ID=$(curl -sS -X POST "$BASE/experiments" \
  -H 'Content-Type: application/json' \
  -d "{\"name\":\"guide smoke\",\"dataset_id\":\"$DATASET_ID\",\"description\":\"local guide\",\"partition_strategy\":\"iid\",\"configuration\":{\"rounds\":1,\"local_epochs\":1}}" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "experiment_id=$EXP_ID"

curl -sS -X POST "$BASE/experiments/$EXP_ID/run" | python3 -m json.tool
curl -sS "$BASE/experiments/$EXP_ID/metrics" | python3 -m json.tool

curl -sS -X POST "$BASE/agents/analyze" \
  -H 'Content-Type: application/json' \
  -d "{\"experiment_id\":\"$EXP_ID\",\"include_research\":true,\"max_retries\":0}" |
  python3 -m json.tool

curl -sS "$BASE/reports?experiment_id=$EXP_ID" | python3 -m json.tool

FEATURES=$(python3 - <<'PY'
import json
from backend.app.data import FEATURE_NAMES
print(json.dumps({name: 1.0 for name in FEATURE_NAMES}))
PY
)
PRED_ID=$(curl -sS -X POST "$BASE/predictions" \
  -H 'Content-Type: application/json' \
  -d "{\"features\":$FEATURES}" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["prediction_id"])')
echo "prediction_id=$PRED_ID"

curl -sS "$BASE/predictions/$PRED_ID" | python3 -m json.tool
curl -sS "$BASE/predictions" | python3 -m json.tool
curl -sS "$BASE/monitoring" | python3 -m json.tool
```

What to verify:

- Dataset quality returns `schema_valid: true`.
- Created experiment starts at `pending`; after `/run` it is `completed` (or `failed` with an `error` field).
- Metrics include `global_metrics`, `client_metrics`, `round_history` and `comparisons`.
- Agent analysis returns `status` and may return `needs_revision` or `rejected` for weak results; this is a deterministic review outcome, not a model failure.
- Reports are persisted and queryable by `experiment_id`.
- Prediction response has `experimental: true` and `0 <= risk_probability <= 1`; the stored record and history list contain no raw input features.
- Monitoring report contains `performance_history` and explicit `limitations`.

## 6. Tests and the research runner

Project checks:

```bash
pytest -q
ruff check backend
```

The Phase 9 research CLI lives at `backend/scripts/run_research_experiment.py`. Its defaults are smaller than the main configuration (2 rounds, 1 local epoch, learning rate 0.01, 600 rows), so pass the contract-scale values explicitly:

```bash
.venv/bin/python -m backend.scripts.run_research_experiment \
  --seeds 42 \
  --rounds 5 \
  --local-epochs 2 \
  --batch-size 32 \
  --learning-rate 0.001 \
  --backend stdlib \
  --output-dir ./research_results
```

- `--backend stdlib` is the default and records the deterministic local FedAvg path. It is not a Flower run.
- `--backend flower` requires a compatible Flower 1.x install with local simulation extras (Ray). Verify `backend_used` in the result before treating a run as real Flower execution.
- For the optional Pima CSV dataset, add `--dataset-kind pima --pima-csv /absolute/path/to/pima.csv`; there is no network download and synthetic data remains the default.

See `docs/reproducibility.md`, `docs/experimental-design.md` and `docs/agent-evaluation.md` for metadata, seeds and agent-validation details.

## 7. Known limitations while testing

- The dashboard has API bindings for routes that are **not implemented** in the backend: `/training...`, `/reports/experiment/{id}`, `/monitoring/drift` and `/monitoring/recommendations` (`frontend/src/services/api.ts`). Those views show 404/unavailable states; use the endpoint table above for real smoke tests.
- `PredictionRequest.include_agent_report` is accepted but currently ignored; `decision_support_report` is `null`.
- Monitoring returns `drift: []`; no PSI/drift calculation is implemented.
- The prediction service trains on the full supplied dataset, including holdout rows. Do not use it as a research benchmark; use the research runner for comparable evaluation.
- OpenRouter is optional. Without `OPENROUTER_API_KEY`, agents produce deterministic reports from structured experiment metadata and ML/FL continues normally.
- Local SQLite and MLflow files (`fedmed.db`, `mlflow.db`, `artifacts/`, `backend/datasets/`, `research_results/`) are generated at runtime and are not source code.
