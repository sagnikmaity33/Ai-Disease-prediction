# Limitations

FedMed-AI demonstrates an end-to-end research workflow. It is not a medical device and must not be used for diagnosis, treatment or triage.

## Data

- Default training and prediction examples are synthetic; there are no bundled real hospital records.
- Phase 9 can load an explicitly supplied local Pima CSV, but it hashes the file and never downloads or modifies it.
- The 3000-row generator is deterministic but does not reproduce the statistical complexity of a clinical population.
- IID and non-IID partitions simulate heterogeneity; they do not model real institutions, sites or jurisdictions.
- No external validation cohort, temporal split, subgroup analysis or fairness audit is included.

## Modeling

- Baselines are small and intentionally simple: logistic regression, random forest and a compact MLP.
- The MLP and FedAvg simulation have deterministic standard-library paths, so results depend on installed optional packages and the selected backend.
- Flower simulation requires compatible Flower 1.x simulation extras; a stdlib fallback is not equivalent to a Flower run for reporting purposes.
- Metrics are computed on a small local holdout; confidence intervals are not reported.
- Model calibration is reported with Brier score only and is not clinically validated.
- Explainability is local feature contribution, not causal reasoning.

## Research validation

- E1-E6 are local simulations, not external or clinical validation.
- Multi-seed mean and standard deviation do not replace confidence intervals or significance testing.
- Leakage checks are exact-match only; near-duplicates and feature leakage are not analyzed.
- Non-IID is deterministic label skew, not temporal, feature or site-level distribution shift.
- E1/E2 preprocessing differs from the neural-model path; those comparisons are directional only.
- Requesting a real Flower run without simulation extras fails explicitly instead of being silently substituted.

## Federated learning

- Flower runs as a local simulation, not across real machines or networks.
- Secure aggregation, differential privacy, authentication, client dropout and communication security are out of scope.
- FedAvg parameters are aggregated in process; there is no production federation coordinator.

## Agents

- The seven-agent workflow produces structured interpretation of computed results, not independent clinical evidence.
- OpenRouter output can be inconsistent; validation, retries and deterministic fallback are required.
- Reviewer rejection (`needs_revision` / `rejected`) is a valid outcome when the evidence does not clear the configured thresholds.
- Phase 9 adds deterministic validation, but it is a guardrail over structured outputs, not proof that claims are true.
- No agent can promote a model or alter a clinical workflow.

## Deployment

- The API has no authentication, rate limiting or production hardening.
- The dashboard is a research UI with loading/error states; it is not a clinical product surface.
- There is no model registry promotion, continuous monitoring, drift alerting, incident response or regulatory documentation.
