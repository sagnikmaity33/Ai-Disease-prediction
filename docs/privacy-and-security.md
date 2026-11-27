# Privacy and security

FedMed-AI is a local research prototype. It does not contain real patient data and is not approved for clinical use.

## Data boundaries

- The dataset generator writes only synthetic rows with UCI Cleveland-compatible column names and ranges.
- Three simulated hospitals (`Hospital A`, `Hospital B`, `Hospital C`) hold separate partitions. Raw rows are never pooled into one training table.
- Federated clients exchange numeric model updates only. Aggregation uses FedAvg over parameters, not patient records.
- Prediction records persist an `input_hash` and the output; raw feature dictionaries are not written to SQLite.
- Dataset artifacts, model artifacts, MLflow state and SQLite databases are local and gitignored.

## Agent and LLM boundaries

- Agents receive structured reports, metrics and findings. They never receive raw patient rows or patient identifiers.
- OpenRouter/LangChain usage is optional. If it is unavailable, unconfigured or fails validation, the workflow falls back to deterministic local reports.
- No prompt, report or metric is sent to an external service unless `OPENROUTER_API_KEY` is explicitly configured.
- LLM output is treated as untrusted text until Pydantic validation succeeds; invalid output triggers retry or fallback.

## Local-only tracking

- `local_tracking_path()` rejects HTTP(S), Databricks, PostgreSQL and MySQL tracking URIs.
- Local `sqlite:///` tracking is supported; remote sqlite hosts are rejected.
- The default MLflow backend is `sqlite:///./mlflow.db` because MLflow 3 file stores are deprecated.
- No remote tracking server is contacted.

## Operational limits

- The API has no authentication and is intended for `127.0.0.1` only. Do not expose it to a network.
- Secrets belong in `.env`, which is gitignored. Never commit keys to the repository.
- This prototype has no audit trail, access control, encryption at rest or regulatory validation. Do not use it for real patient information.
