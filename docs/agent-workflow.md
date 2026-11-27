# Agent Workflow

The agent workflow interprets structured reports only. It never receives raw patient rows,
never sends patient data to OpenRouter, and never promotes a model automatically.

## Nodes

1. Orchestrator validates the request and starts the workflow.
2. Data Quality reviews `DataQualityReport` output.
3. Research summarizes local documentation and computed reports; external lookup is opt-in.
4. Model Analyst interprets computed metrics and per-client metrics.
5. Risk and Fairness builds a `RiskReport` with explicit limitations.
6. Decision Support produces a `DecisionSupportReport` with `experimental=true` and
   `human_review_required=true`.
7. Reviewer checks schema validity and returns `approved`, `needs_revision`, or `rejected`.

## Execution

`backend/app/agents/graph.py` uses LangGraph's `StateGraph` when `langgraph` is installed.
Otherwise it executes the same seven nodes sequentially. OpenRouter calls are optional and
only attempted when `OPENROUTER_API_KEY` is set. Any LLM or validation failure falls back to
deterministic Python-generated reports so the prototype remains usable offline.

## Retry policy

A `needs_revision` reviewer result triggers up to `AgentAnalysisRequest.max_retries` reruns.
After the final retry, the workflow is marked `rejected`. Failures are recorded in
`AgentAnalysisResponse.errors`.

## Privacy

Agent payloads contain report dictionaries, aggregate metrics, findings and evidence
references. They do not contain feature vectors, identifiers or patient-level records.
