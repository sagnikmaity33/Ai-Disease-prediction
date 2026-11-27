# Limitations

FedMed-AI demonstrates an end-to-end research workflow. It is not a medical device and must not be used for diagnosis, treatment or triage.

## Data

- All training and prediction examples are synthetic; there are no real hospital records.
- The 3000-row generator is deterministic but does not reproduce the statistical complexity of a clinical population.
- IID and non-IID partitions simulate heterogeneity; they do not model real institutions, sites or jurisdictions.
- No external validation cohort, temporal split, subgroup analysis or fairness audit is included.

## Modeling

- Baselines are small and intentionally simple: logistic regression, random forest and a compact MLP.
- The MLP and FedAvg simulation have deterministic standard-library fallbacks, so results depend on installed optional packages and backend selection.
- Metrics are computed on a small local holdout; confidence intervals are not reported.
- Model calibration is reported with Brier score only and is not clinically validated.
- Explainability is local feature contribution, not causal reasoning.

## Federated learning

- Flower runs as a local simulation, not across real machines or networks.
- Secure aggregation, differential privacy, authentication, client dropout and communication security are out of scope.
- FedAvg parameters are aggregated in process; there is no production federation coordinator.

## Agents

- The seven-agent workflow produces structured interpretation of computed results, not independent clinical evidence.
- OpenRouter output can be inconsistent; validation, retries and deterministic fallback are required.
- Reviewer rejection (`needs_revision` / `rejected`) is a valid outcome when the evidence does not clear the configured thresholds.
- No agent can promote a model or alter a clinical workflow.

## Deployment

- The API has no authentication, rate limiting or production hardening.
- The dashboard is a research UI with loading/error states; it is not a clinical product surface.
- There is no model registry promotion, continuous monitoring, drift alerting, incident response or regulatory documentation.
