# Federated learning (Phase 4)

Phase 4 adds a CPU-only FedAvg simulation for three simulated hospitals (A, B and C).
Flower 1.x is used when it is installed; otherwise the same FedAvg protocol runs through
a deterministic standard-library fallback. No LLM or network service is required, and
all reported numbers are computed locally from real training runs. Results are
experimental and are not diagnostic claims.

## Data isolation

- Inputs come from `load_partition_artifacts(datasets_dir, strategy)`. This data-lane
  function supplies each hospital's already-partitioned training rows plus one shared
  holdout set, and it asserts that no split leakage exists.
- Each `FederatedClient` receives exactly one `LocalDataset`. Client vectors and metrics
  are produced from those rows only; there is no pooled training matrix, no cross-client
  preprocessing fit and no patient row in any report, artifact or tracking record.
- Holdout rows stay at the coordinator and are used only for evaluation. They never
  affect initialization, scaling, fitting, tuning or partitioning.
- Features are scaled to `[0, 1]` with the published bounds in `FEATURE_SCHEMAS`, a fixed
  schema contract rather than statistics estimated from data. This makes the global
  parameter vector directly comparable across clients without exchanging scaler state.

## Model and protocol

`FederatedModel` is a small deterministic ReLU MLP with sigmoid output. Its parameters
are stored in a single flat vector in a stable order, so FedAvg is a sample-weighted
mean of client vectors. Hyperparameters come from the shared `TrainingConfiguration`:
3 clients, 5 rounds, 2 local epochs, batch size 32, learning rate 0.001, seed 42,
`hidden_dims` and `dropout` (all configurable).

A round proceeds as follows:

1. The coordinator sends the current global vector to each hospital client.
2. Each client runs local mini-batch SGD on its own partition with a seed derived from
   `(seed, client_id, round_number, purpose)`. Shuffling and dropout masks are
   deterministic; no client sees another client's rows.
3. The coordinator aggregates the updates with `fedavg`, weighting by local sample
   counts.
4. `RoundMetrics` records the round number, holdout loss and metrics, per-client
   `ClientMetrics` (samples, local loss, metrics) and a SHA-256 hash of the rounded
   aggregated parameters.

Client metrics are computed on local training rows and describe fit to those rows; they
are not held-out estimates. `global_metrics` and the final `ModelEvaluation` are held-out
estimates computed on the shared test partition. Undefined metrics remain `None`, with
`undefined_reason` supplied by the shared metrics implementation.

## Flower 1.x adapter and fallback

`backend/app/federated/flower.py` imports Flower lazily:

- `flower_support()` accepts only `flwr` major version 1. Flower 2.x is rejected without
  importing any strategy or server component.
- The adapter defines a `flwr.client.NumPyClient` subclass per hospital with
  `get_parameters`, `fit` and `evaluate`, and wraps `flwr.server.strategy.FedAvg` to
  record holdout metrics and parameters after every aggregation. It prefers the modern
  `ClientApp`/`ServerApp` simulation entry point and falls back to the legacy 1.x
  `start_simulation(client_fn=..., strategy=...)` call when needed.
- The API flow historically uses `backend="auto"`, which attempts Flower when available. If
  Flower is missing, has the wrong major version or a simulation fails, it falls back to the
  standard-library loop and records the reason in `fallback_reason`.
- `backend="flower"` requires Flower and raises `FlowerUnavailable` instead of silently
  changing engine. `backend="stdlib"` always uses the deterministic loop.
- Phase 9 research runs default to explicit `stdlib`; `auto` is opt-in and always records the
  actual execution mode and fallback reason.

The stdlib loop mirrors the FedAvg arithmetic, client order and derived seeds so runs are
reproducible in the minimal environment. This does not make a fallback run equivalent to a
Flower run for reporting purposes; the execution path must be read from result metadata.

## Tracking and persistence

`MLflowTracker` is used for every run. Local paths, local `file://` URIs and local
`sqlite:///` URIs are accepted; remote tracking servers and remote databases are rejected
before any MLflow call. The default is `sqlite:///./mlflow.db`. When MLflow is installed,
local MLflow runs are written; otherwise the tracker writes JSON run records under
`mlflow_tracking_uri/fedmed_runs`. Logged values include configuration parameters,
prefixed per-round metrics (global and per hospital), final holdout metrics and the
experiment artifact path.

`persist_federated_result` writes one deterministic JSON artifact per run under
`artifacts_dir`, containing configuration, backend choice, all round records, the final
parameter vector, the global model state and the final holdout evaluation.
`load_federated_result` validates the file against the shared schemas.

## Usage

```python
from pathlib import Path

from backend.app.config import Settings
from backend.app.federated import run_federated_experiment
from backend.app.schemas.training import TrainingConfiguration

settings = Settings(
    datasets_dir="./backend/datasets",
    artifacts_dir="./artifacts",
    mlflow_tracking_uri="sqlite:///./mlflow.db",
)
configuration = TrainingConfiguration(rounds=5, local_epochs=2, batch_size=32)

result = run_federated_experiment(
    experiment_name="phase4_fedavg",
    configuration=configuration,
    settings=settings,
    backend="auto",
)
print(result.backend, result.rounds[-1].global_metrics)
```

## Testing

`backend/tests/test_federated_*.py` covers sample-weighted aggregation and hashing,
model vector round trips, deterministic repeat runs, IID and non-IID partition loading,
round and client metric structure, holdout support counts, no-row-id reports, tracking
records, artifact round trips, the three-client guard and Flower version guards. Tests
generate small synthetic artifacts in temporary directories and never contact a network.

## Limitations

- This is a local prototype: three in-process simulated clients, no real hospital
  integration, secure aggregation, differential privacy or clinical validation.
- Flower's simulation extras (for example Ray) must be installed for the Flower engine;
  the standard-library fallback has no such requirement.
- The artifact contains the global model only; client models and raw partitions are not
  exported.
