# ML methodology

Phase 3 implements centralized baselines, deterministic metrics, local tracking and
explainability for the FedMed-AI prototype. All outputs are experimental and are not
diagnostic claims.

## Scope and data handling

- Baselines train on one supplied training population only. The caller owns splitting;
  held-out rows are never used for fitting, tuning or partitioning.
- No preprocessing is fitted across clients in this phase. Standardization parameters
  are computed inside `fit` from the supplied training rows and stored with the artifact.
- The model lane does not read `backend/data/**`, call OpenRouter or pass patient rows
  to agents. Explanations returned to reporting layers contain aggregate values only.
- Feature containers may be plain Python row sequences, column mappings or objects with
  `to_numpy`, so pandas DataFrames can be used without making pandas a runtime import
  in the model code.

## Baselines

Three deterministic binary classifiers are provided in `backend/app/ml/baselines.py`:

| Model | Method | Configurable parameters |
| --- | --- | --- |
| Logistic regression | Full-batch gradient descent on z-scored features with L2 penalty | `epochs`, `learning_rate`, `l2`, `seed` |
| Random forest | Bagged CART trees with Gini splits and random feature subsets | `n_estimators`, `max_depth`, `min_samples_split`, `max_features`, `seed` |
| MLP | ReLU hidden layers, sigmoid output, mini-batch SGD and optional inverted dropout | `hidden_dims`, `epochs`, `learning_rate`, `batch_size`, `dropout`, `seed` |

Training is CPU-only and implemented with the Python standard library so it runs in a
minimal environment. The shared `TrainingConfiguration` remains the source of defaults
for later orchestration layers; the baseline constructors accept smaller values for
fast tests.

## Metrics

`compute_metrics` returns the shared `Metrics` schema, including a `ConfusionMatrix`.
Definitions:

- Accuracy, precision, recall, specificity and F1 use a positive-class threshold of
  `0.5` by default. The threshold is configurable per evaluation.
- ROC-AUC is the tie-aware Mann-Whitney rank statistic.
- PR-AUC is average precision: precision at each distinct score threshold weighted by
  the increment in recall. This is deterministic and handles tied scores.
- Brier score is the mean squared error between probabilities and binary labels.
- Undefined values remain `None` and `undefined_reason` explains why. For example,
  ROC-AUC is undefined with only one observed class and precision is undefined when no
  row is predicted positive.

`evaluate_model` wraps a fitted model and held-out labels in the shared
`ModelEvaluation` schema. `flatten_metrics` converts metrics to scalar key/value pairs
for tracking without including prose fields.

## Explanations

`explain_model` returns the shared `ModelExplanation` schema:

- If a native explainer is available and compatible, SHAP values are summarized as mean
  absolute contributions per feature.
- For the in-repo random forest, normalized Gini-gain importance is reported when SHAP
  is not compatible. All other models use a deterministic permutation fallback that
  replaces each feature with values drawn from a background population and measures the
  mean absolute probability change. SHAP failures are caught and reported in
  `limitations`; they do not break ML runs.
- `ExplanationContribution.value` is an aggregate mean absolute feature magnitude, not a
  patient input. `local_contributions` is empty so raw inputs cannot flow into reports or
  LLM layers.
- Contributions are associational. `causal_claim` is always `False`.

## Tracking and persistence

`MLflowTracker` reads `settings.mlflow_tracking_uri`. Local filesystem paths, local `file://`
URIs and local `sqlite:///` URIs are accepted; HTTP, HTTPS, Databricks and remote database URIs
are rejected before any MLflow call, so no network request is possible. When MLflow is installed
the wrapper uses local MLflow runs; otherwise it writes JSON run records under the same local
path. The default URI is `sqlite:///./mlflow.db`.

`persist_model` writes JSON artifacts containing model state, parameters and metadata in
`settings.artifacts_dir`. `load_model` restores any baseline, and `load_model_metadata`
reads the shared `ModelMetadata` without loading model internals into reporting layers.

## Phase 9 research layer

`backend/app/research/**` adds reproducible E1-E6 experiments on top of the Phase 3 ML layer.
E1 and E2 call the existing logistic/random-forest baselines and retain their own preprocessing.
E3 uses the FL-compatible `FederatedModel` centrally so its architecture and fixed-bounds
scaling match E4-E6. E4 trains each client independently; E5 and E6 run explicit stdlib FedAvg
or a separately recorded Flower run.

Results include dataset/content hashes, prepared hashes, seeds, client distributions,
round history, execution mode and fallback metadata. Multi-seed summaries report values,
mean and sample standard deviation. See `docs/experimental-design.md`.

## Testing

Tests use small in-memory synthetic fixtures and no network access. They cover hand
computed metrics, undefined metric paths, deterministic training for all three
baselines, evaluation schema output, artifact round trips, explanation fallback and
local tracking behavior.
