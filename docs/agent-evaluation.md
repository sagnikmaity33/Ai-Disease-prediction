# Agent evaluation

Phase 9 adds deterministic validation for agent reports in
`backend/app/research/agent_validation.py`. It checks structured outputs against the
experiment artifacts without calling an LLM and without reading raw data rows.

## Validation checks

| Check | Severity on failure | Purpose |
| --- | --- | --- |
| `structured_output_present` | critical | Requires decision-support and reviewer outputs |
| `experimental_label` | critical | Requires `experimental=True` and `human_review_required=True` |
| `unsupported_claims` | critical | Blocks clinical-certainty phrases and advice language |
| `metric_consistency` | critical | Compares risk metrics with structured experiment metrics |
| `metric_interpretation` | warning | Requires at least one named metric in the report |
| `low_recall_disclosure` | warning | Requires disclosure of recall below 0.7 |
| `citation_validity` | warning | Checks local source ids, paths and content hashes |
| `client_coverage` | critical | Detects clients with zero training rows |
| `non_iid_observation` | warning | Requires label-skew discussion for E6-style runs |
| `fallback_disclosure` | warning | Requires disclosure of stdlib/fallback execution |
| `openrouter_failure_disclosure` | warning | Requires offline behavior disclosure after provider errors |
| `structured_failure_consistency` | critical | Aligns parse failures with reviewer schema status |
| `reviewer_behavior` | critical | Blocks approval when critical findings exist |

`status="pass"` means no critical findings. Warning checks are still returned and must be
reviewed. `status="needs_revision"` is a guardrail outcome, not a system failure.

## Scope

The validator operates on structured reports and metrics only:

- `DecisionSupportReport`, `RiskReport`, `ResearchResult`, `ReviewerResult` and optional agent reports;
- final holdout metrics and client sample counts;
- partition strategy and execution mode metadata;
- workflow errors and structured-output failure state.

It does not send data to OpenRouter, read local CSV rows, promote models or override the
reviewer. Human review remains required.

## Usage

```python
from backend.app.research import validate_agent_output

validation = validate_agent_output(
    decision_support=decision_support,
    risk=risk,
    research=research,
    reviewer=reviewer,
    metrics={"roc_auc": 0.74, "recall": 0.62},
    client_samples={"hospital_a": 30, "hospital_b": 30, "hospital_c": 30},
    partition_strategy=PartitionStrategy.NON_IID,
    execution_mode="stdlib_fedavg_fallback",
    workflow_errors=[],
)
```

Failures are deterministic and machine-readable through `ValidationCheck.id`, `passed`,
`severity`, `message` and `evidence`.
