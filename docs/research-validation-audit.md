# Research validation audit

Audit baseline: `6f2e1d1`. This audit was produced before Phase 9 code changes. It is based on direct inspection of the repository, tests and documentation, not on assumptions from design documents.

Observed environment during audit: Python 3.12, `flwr 1.45.0`, `ray` not installed, `mlflow 3.18.0`. Therefore `backend="auto"` currently selects the deterministic stdlib FedAvg fallback when Flower simulation extras are missing.

## Scope inspected

- Dataset pipeline: `backend/app/data/**`, `backend/app/schemas/dataset.py`, `backend/tests/test_data_pipeline.py`, `docs/dataset-documentation.md`.
- ML: `backend/app/ml/**`, `backend/app/schemas/model.py`, `backend/tests/test_ml_*.py`, `docs/ml-methodology.md`.
- Federated learning: `backend/app/federated/**`, `backend/tests/test_federated_*.py`, `docs/federated-learning.md`.
- Agents/API: `backend/app/agents/**`, `backend/app/services/**`, `backend/tests/test_agents.py`, `backend/tests/test_api.py`, `docs/agent-workflow.md`.
- Tracking/experiments: `backend/app/ml/tracking.py`, `backend/app/services/experiments.py`, `backend/app/db/models.py`, `backend/app/schemas/experiment.py`.
- Roadmap/architecture: `docs/SPEC.md`, `docs/architecture.md`, `docs/development-roadmap.md`, `docs/evaluation-methodology.md`, `docs/limitations.md`.

## Summary verdict

The current codebase is a functioning prototype and pipeline validation harness. It is **not yet a reproducible research experiment system**. The strongest parts are deterministic synthetic generation, strict train-first partitioning, leakage assertions, metric implementations, local-only tracking and the explicit Flower/fallback metadata inside `FederatedExperimentResult`. The main gaps are: no real dataset support, no standalone local-only models, inconsistent preprocessing contracts, missing experiment metadata, no multi-seed comparison runner, insufficient agent validation, and API-level invisibility of execution mode.

No fallback result should be reported as equivalent to real Flower/FedAvg execution. The stdlib fallback reproduces the same FedAvg arithmetic in process, but it is not a Flower run, has no Flower runtime, and has not been numerically proven equivalent under real Flower simulation.

## Audit findings

### High severity

1. **No real dataset support.**
   - Dataset generation and metadata are synthetic-only: `backend/app/data/generator.py:78-133`, `backend/app/data/quality.py:287-302`.
   - Docs state all records are synthetic: `docs/dataset-documentation.md:3-5`.
   - `DatasetCreate.path` exists but is unused by dataset routes/services: `backend/app/schemas/dataset.py:79-85`, `backend/app/api/v1/datasets.py:11-25`, `backend/app/services/experiments.py:17-36`.
   - Real UCI-style `?` or sentinel missing values are unsupported by the current strict validation path: `backend/app/schemas/dataset.py:7-14`, `backend/app/data/schema.py:222-225`.
   - Phase 9 action: add explicit Pima CSV ingestion with provenance, hash, schema mapping, train-only imputation and a dataset-kind marker. Keep synthetic default for development/tests.

2. **No standalone local-only baseline.**
   - `ModelRole.LOCAL` exists but no trainer/persistence path uses it: `backend/app/utils/enums.py:43-46`, `backend/app/ml/persistence.py:35-45`.
   - FL clients train local models internally, but only global models are persisted: `backend/app/federated/client.py:80-111`, `backend/app/federated/result.py:21-25`.
   - Docs/agents nevertheless reference local-only comparisons: `docs/SPEC.md:28,45`, `docs/evaluation-methodology.md:47`, `backend/app/agents/nodes.py:154-156,229-232`.
   - Phase 9 action: implement E4 explicitly using the same MLP family and holdout evaluation as E3/E5/E6.

3. **Prediction service trains on the full dataset, including the holdout.**
   - `_get_model()` loads all rows via `load_dataset_rows()`: `backend/app/services/predictions.py:83-90`; `load_dataset_rows()` reads the full dataset CSV: `backend/app/data/artifacts.py:219-223`.
   - This violates the stated rule that test data is never used for fitting: `docs/SPEC.md:13-20`.
   - Phase 9 action: keep this prototype behavior visible as a limitation, and ensure research experiments never use this path. Do not use the prediction service for evaluation claims.

4. **Preprocessing contracts are inconsistent.**
   - A train-only standardizer exists but has no application call sites outside tests: `backend/app/data/preprocessing.py:37-48`, `backend/tests/test_data_pipeline.py:243-261`.
   - Centralized baselines fit z-score statistics inside `fit()`: `backend/app/ml/baselines.py:143,183,503,634`; helper at `backend/app/ml/_arrays.py:169-201`.
   - FL uses a fixed published-bounds `[0,1]` scaler, not fitted statistics: `backend/app/federated/model.py:35-69`.
   - Docs describe a single train-only preprocessing stage: `docs/architecture.md:13-15`, `docs/SPEC.md:19`, `docs/ml-methodology.md:9-12`.
   - Phase 9 action: document per-family preprocessing explicitly; for research comparisons, fit imputation/scaling only on train rows and record the method.

5. **Explainability is not integrated into experiments and is global-only.**
   - Method chain is SHAP → RF impurity → permutation: `backend/app/ml/explainability.py:184-211`.
   - Output intentionally has empty `local_contributions`: `backend/app/ml/explainability.py:157-164,213-225`.
   - No application service calls `explain_model()`; reports receive only metrics/client metrics: `backend/app/services/reports.py:19-30`.
   - Docs claim local feature contributions: `docs/evaluation-methodology.md:20-22`, `docs/limitations.md:18`.
   - Phase 9 action: describe experiment explainability as optional global importance, not local patient-level explanation; do not claim causal interpretation.

6. **No systematic agent validation/grounding mechanism.**
   - LLM output validation is schema-only: `backend/app/agents/llm.py:41-49`.
   - Evidence and source strings are free-form: `backend/app/schemas/report.py:8-38`.
   - Deterministic reviewer sets `schema_valid=True` and checks finding severities only: `backend/app/agents/nodes.py:257-280`.
   - Tests cover happy path, low-F1 rejection and retry, but not citation validity, unsupported claims, missing metrics, low recall, client gaps, non-IID observations, OpenRouter malformed output or structured-output failure: `backend/tests/test_agents.py:22-50`.
   - Phase 9 action: add a validation module that operates on structured experiment reports and existing agent outputs; do not redesign LangGraph.

### Medium severity

7. **Execution mode is invisible through normal experiment API/DB.**
   - `FederatedExperimentResult` records backend, Flower version and fallback reason: `backend/app/federated/result.py:13-30`; populated in `backend/app/federated/simulation.py:232-250`.
   - Service drops those fields: `backend/app/services/experiments.py:81-109`.
   - DB/schema omit them: `backend/app/db/models.py:27-48`, `backend/app/schemas/experiment.py:18-40`.
   - `backend="auto"` falls back silently unless the result artifact is inspected: `backend/app/federated/simulation.py:177-196`.
   - Phase 9 action: research runner must default to explicit backend and record backend/fallback status in structured results and MLflow.

8. **Flower and stdlib paths are not proven equivalent.**
   - Stdlib FedAvg loop: `backend/app/federated/simulation.py:67-95`; sample-weighted aggregation: `backend/app/federated/aggregation.py:10-28`.
   - Flower adapter uses `flwr.client.NumPyClient`, `FedAvg`, parameter conversion and simulation runtime: `backend/app/federated/flower.py:280-319`.
   - Tests cover fake Flower API recording and version guards, not real Flower-vs-stdlib numerical equivalence: `backend/tests/test_federated_flower.py:132-188`.
   - Docs say fallback performs the same arithmetic: `docs/federated-learning.md:65-67`; this is an implementation description, not an equivalence result.
   - Phase 9 action: record actual backend and avoid equivalence claims; test parameter compatibility and client/aggregation/round integrity separately.

9. **Dataset seed and training seed are not reconciled.**
   - Artifacts use `settings.seed`: `backend/app/services/experiments.py:17-23`.
   - Experiment configuration carries an independent `seed`: `backend/app/schemas/training.py:10-19`.
   - Partition artifacts are loaded by strategy and metadata seed/test size are not verified against caller intent: `backend/app/data/artifacts.py:240-258`.
   - Phase 9 action: research runner must persist dataset seed, partition seed and model seed separately and verify artifact metadata before reuse.

10. **Missing experiment metadata.**
    - FL tracking params include configuration only: `backend/app/federated/simulation.py:143-160`.
    - Missing dataset ID/hash, dataset kind, preprocessing method, threshold, model role/version, backend actually used, fallback reason, client class distributions, code revision and dependency versions.
    - `flatten_metrics()` drops `undefined_reason`: `backend/app/ml/metrics.py:172-182`; tracker drops `None`: `backend/app/ml/tracking.py:126-144`.
    - Phase 9 action: add structured research metadata and log it to MLflow/file tracking.

11. **Client metrics are training-fit metrics, not held-out client metrics.**
    - `FederatedClient.fit()` computes metrics on the same local training rows: `backend/app/federated/client.py:103-110`.
    - Docs acknowledge this: `docs/federated-learning.md:43-45`.
    - Phase 9 action: label these as `local_train` metrics; use shared holdout only for global comparison.

12. **No per-round checkpoints or resume mechanism.**
    - Result persistence writes one final JSON artifact: `backend/app/federated/persistence.py:19-44`; persistence duplicated at `backend/app/federated/simulation.py:251-257`.
    - Phase 9 action: record per-round history in structured report; do not claim resumable checkpoints.

13. **Deterministic fallback changes behavior based on installed packages.**
    - SHAP availability affects explainability: `backend/app/ml/explainability.py:71-96`.
    - MLflow availability affects tracker backend: `backend/app/ml/tracking.py:61-79`.
    - Flower availability affects FL execution: `backend/app/federated/simulation.py:172-196`.
    - Phase 9 action: record execution mode and fallback status for every research experiment.

14. **Documented scripts do not exist.**
    - README references `backend/scripts/run_baselines.py` and `run_federated_simulation.py`: `README.md:40-41`; no `backend/scripts/**` files exist.
    - Phase 9 action: add one small explicit research runner script and align README.

### Low severity / documentation drift

15. **"Non-IID" is label skew only.**
    - Actual algorithm allocates target-rate quotas: `backend/app/data/partitioning.py:153-204`.
    - Docs also mention feature mixes: `docs/evaluation-methodology.md:12`.
    - Phase 9 action: describe as deterministic label-skew non-IID; do not claim feature/site/temporal shift.

16. **Leakage checks are exact-match only.**
    - `feature_key()` excludes `row_id` and `target`: `backend/app/data/schema.py:296-298`; checks compare exact tuples: `backend/app/data/partitioning.py:237-250`.
    - Adequate for synthetic duplicates; insufficient for real patient near-duplicates/linkage.
    - Phase 9 action: document limitation.

17. **Data-quality report is computed before holdout separation.**
    - Report built on all rows before artifact writing: `backend/app/data/artifacts.py:154-163`.
    - Agents receive that report: `backend/app/agents/nodes.py:24-72`.
    - Preprocessing does not use it, but human/agent tuning based on it could leak holdout information.
    - Phase 9 action: document that agent-facing quality summaries for research must be train-only.

18. **Documentation inaccuracies.**
    - Wrong generator path: `docs/evaluation-methodology.md:7` cites `backend/app/data/synthetic.py`; actual file is `backend/app/data/generator.py`.
    - Backend option named `simulation` in docs: `docs/evaluation-methodology.md:33`; code uses `stdlib`: `backend/app/federated/simulation.py:29,194-195`.
    - PR-AUC is average precision, not trapezoidal AUCPR: `backend/app/ml/metrics.py:78-105` vs `docs/evaluation-methodology.md:42`.
    - Brier score is mean squared error, not a full calibration assessment: `backend/app/ml/metrics.py:139-143` vs `docs/evaluation-methodology.md:44`.
    - MLflow docs omit local SQLite support: `docs/ml-methodology.md:71-74`, `docs/federated-learning.md:70-71`.
    - Architecture graph lists non-existent nodes: `docs/architecture.md:29` vs `backend/app/agents/graph.py:12-20`.

19. **Flower client ID mapping is inconsistent/under-tested.**
    - String/cid IDs are treated as 1-based; `node_config` IDs as 0-based; unknown defaults to Hospital A: `backend/app/federated/flower.py:96-108`.
    - Tests only cover 1-based strings: `backend/tests/test_federated_flower.py:62-66,114-129`.
    - Phase 9 action: validate client mapping in research FL tests where feasible.

20. **`row_id` validation is optional but downstream code requires it.**
    - `_validate_row_ids()` does not require IDs: `backend/app/data/schema.py:264-269`; splitting indexes `row_id`: `backend/app/data/partitioning.py:91-93`.
    - Phase 9 action: research loaders always require stable row IDs.

## What is sound and can be reused

- Deterministic synthetic generation with fixed seed: `backend/app/data/generator.py:78-133`.
- Train-first splitting, stratified by target: `backend/app/data/partitioning.py:80-107`.
- Deterministic IID round-robin and label-skew non-IID partitions over exactly three clients: `backend/app/data/partitioning.py:115-204`.
- Leakage assertions called at partition, artifact generation and artifact load: `backend/app/data/partitioning.py:207-250`, `backend/app/data/artifacts.py:180,250-258`.
- Binary metrics with explicit undefined cases: `backend/app/ml/metrics.py:24-169`.
- Flat-parameter MLP with strict vector-length validation: `backend/app/federated/model.py:80-205`.
- Sample-weighted FedAvg with parameter hashing: `backend/app/federated/aggregation.py:10-38`.
- Client-side local-only training interface: `backend/app/federated/client.py:20-119`.
- Local-only MLflow enforcement: `backend/app/ml/tracking.py:19-58`.
- Structured seven-node agent workflow with explicit LangGraph usage flag: `backend/app/agents/workflow.py:75-77`.

## Phase 9 implementation principles from this audit

1. Add a separate research layer; do not rewrite the prototype APIs or frontend.
2. Keep synthetic data as the default test/dev dataset; require explicit dataset kind and path for Pima.
3. Make E1-E6 comparable by recording dataset kind/hash, feature list, preprocessing, model config, seed, partition mode, execution mode and fallback reason.
4. Treat Flower as an explicit opt-in backend for research runs; default smoke runs use stdlib to avoid silent environment-dependent behavior.
5. Report Flower and stdlib separately; never describe stdlib fallback as Flower execution.
6. Use the shared holdout only for final evaluation; fit imputation/preprocessing only on training rows.
7. Add deterministic agent validation using structured experiment reports, not raw data.
8. Correct documentation claims to match implementation.
