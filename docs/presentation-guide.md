# FedMed-AI — Presentation Guide (Read & Present)

> **One file. Read top to bottom.** Each section is one slide / talking block.
> Parts in `> BLOCKQUOTE` style are **speaker notes** you can say out loud.
> Everything here matches the actual repository state (all 9 phases complete, 79 tests passing).

**Project:** FedMed-AI — Disease Prediction using Federated Learning Architecture with Agentic AI (Modeling, Training and Decision Making)
**Type:** Local, CPU-runnable experimental research prototype
**Status:** All 9 phases complete — data pipeline, ML baselines, federated learning, agents, backend, dashboard, research validation

> **Say this early and clearly (it wins trust with panelists):**
> "This is an experimental research prototype, not a clinical product. Nothing it outputs is a diagnosis. The goal is to *demonstrate the architecture and the workflow*, with privacy-preserving training and safe AI interpretation."

---

## Slide 1 — Title & One-Line Pitch

**FedMed-AI**
Disease Prediction using Federated Learning + Agentic AI

> **One-liner:** "Three simulated hospitals train a disease-prediction model *without ever sharing raw patient data*, and a team of AI agents then explains the results and writes a human-review-required report."

> **Speaker note:** Keep it to 15 seconds. Then move to the problem. Do not dive into code yet.

**What you will show the panel (agenda):**
1. The problem and why we chose this approach
2. The big architecture (one diagram)
3. The end-to-end flow (data → model → agents → app)
4. How each part works (data, ML, federated learning, agents, backend, UI)
5. Guardrails (privacy + safety)
6. Experiments, results, tests
7. Limitations and future work

---

## Slide 2 — The Problem (Why this project exists)

**The real-world problem:**
- Disease-prediction models get *better* when trained on data from **many hospitals**.
- But hospitals **cannot share raw patient data** — legal, ethical, and privacy reasons (HIPAA/GDPR-style concerns).
- So data stays siloed, and models stay weak or biased toward one hospital's population.

**The second problem:**
- Even good ML models are **hard to interpret** and produce **numbers nobody reads**.
- Someone must translate metrics, risks, and caveats into a **readable decision-support report** — without letting an LLM make up numbers or give medical advice.

> **Speaker note:** Frame it as two gaps — *data privacy* and *interpretation*. FedMed-AI addresses one with federated learning and the other with agentic AI.

**Our approach in two words:** **Privacy + Interpretation.**
- **Federated Learning** → train across hospitals without pooling data.
- **Agentic AI** → interpret deterministic outputs into a reviewed report.

---

## Slide 3 — What We Built (Elevator Overview)

FedMed-AI is an end-to-end local prototype with five connected layers:

```
1. DATA          -> generate/validate dataset, split, partition into 3 hospitals
2. MODELING      -> centralized baselines + local-only + federated (FedAvg)
3. EVALUATION    -> metrics, explainability, tracking, drift
4. AGENTS        -> 7-node LangGraph workflow over structured reports
5. APPLICATION   -> FastAPI + SQLite backend, React dashboard
```

**Three "hospitals" (simulated):** Hospital A, Hospital B, Hospital C.
**One coordinator:** aggregates local model updates with **FedAvg**.
**One agent team:** reads only structured reports (never raw patient rows) and produces a reviewed report.

> **Speaker note:** This is the "map" slide. Every later slide zooms into one box. Say "I'll now walk the flow left to right."

---

## Slide 4 — The Architecture (Main Diagram)

```
                            ┌───────────────────────────────────────────┐
                            │              REACT DASHBOARD               │
                            │  Overview · Datasets · Experiments ·       │
                            │  Training · Predictions · Reports ·        │
                            │  Monitoring                                │
                            └───────────────────────┬───────────────────┘
                                                    │ real REST calls (JSON)
                            ┌───────────────────────▼───────────────────┐
                            │            FASTAPI  /api/v1                │
                            │  datasets · experiments · predictions ·   │
                            │  reports · agents · monitoring · health    │
                            └───────┬───────────────┬───────────┬───────┘
                                    │               │           │
                    ┌───────────────▼──┐   ┌────────▼──────┐  ┌─▼──────────────┐
                    │  SERVICE LAYER   │   │  AGENT LAYER  │  │ PERSISTENCE    │
                    │  experiments     │   │  LangGraph    │  │ SQLite +       │
                    │  predictions     │   │  7 agents     │  │ SQLAlchemy 2.x │
                    │  reports         │   │  (optional    │  │ (metadata only)│
                    │  monitoring      │   │  OpenRouter)  │  └────────────────┘
                    └───┬─────────┬────┘   └──────┬────────┘
                        │         │               │
             ┌──────────▼──┐  ┌───▼─────────┐  ┌──▼───────────────────┐
             │  DATA LANE  │  │ MODEL LANE  │  │ DETERMINISTIC REPORTS │
             │ generate    │  │ baselines   │  │ metrics, quality,     │
             │ validate    │  │ metrics     │  │ drift, explanations   │
             │ split       │  │ explain     │  └───────────────────────┘
             │ partition   │  │ tracking    │
             │ (A/B/C)     │  │ FL FedAvg   │
             └─────────────┘  └─────────────┘
```

> **Speaker note:** Point at four things: (1) UI at top, (2) API in the middle, (3) the data/model lanes doing real compute, (4) the agent layer sitting *beside* the ML — it only reads reports, it does not train anything.

**Key architectural principle:** *Separation of concerns.*
- **Data lane** owns ingestion, validation, splitting, partitioning.
- **Model lane** owns training, metrics, federated learning, explainability.
- **App lane** owns API, persistence, dashboard.
- **Core** owns shared schemas and configuration.
- **Agents** sit on top and only consume **structured reports**.

> **Why lanes matter:** Each part is independently testable, and raw data never leaks across boundaries.

---

## Slide 5 — End-to-End Flow (The "How It Goes")

This is the single most important slide. Walk it top to bottom.

```
RAW / SYNTHETIC DATASET
        │
        ▼
[1] VALIDATION + DATA QUALITY REPORT
    schema check, missing values, duplicates, outliers, class balance
        │
        ▼
[2] STRATIFIED TRAIN / TEST SPLIT  (holdout locked away first)
        │
        ▼
[3] PREPROCESSING  (fit on TRAIN ONLY → no leakage)
        │
        ▼
[4] IID / NON-IID PARTITIONING
    → Hospital A, Hospital B, Hospital C
        │
        ├──────────────┬─────────────────────┐
        ▼              ▼                     ▼
[5a] CENTRALIZED   [5b] LOCAL-ONLY       [5c] FEDERATED
     baselines          per hospital          Flower / FedAvg
     (LogReg/RF/MLP)    (no sharing)          3 clients, 5 rounds
        │              │                     │
        └──────────────┴──────────┬──────────┘
                                  ▼
[6] METRICS + CLIENT METRICS + ROUND HISTORY + EXPLANATIONS
    accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
    specificity, Brier, confusion matrix
                                  │
                                  ▼
[7] MLFLOW TRACKING + LOCAL ARTIFACTS + SQLITE
                                  │
                                  ▼
[8] DETERMINISTIC STRUCTURED REPORTS
                                  │
                                  ▼
[9] LANGGRAPH AGENT WORKFLOW (7 nodes)
    Orchestrator → Data Quality → Research → Model Analyst
    → Risk/Fairness → Decision Support → Reviewer
                                  │
                                  ▼
[10] FASTAPI  /api/v1  →  REACT DASHBOARD
```

> **Speaker note:** "Notice the holdout test set is created *before* anything else. Preprocessors are fit on train data only. That is how we prove there is no data leakage." Then: "And notice the agents are at the very end — they see reports, not patients."

**Why this order?**
- Split first → test data can never influence training or preprocessing (leakage control).
- Partition after split → hospitals only ever see training rows.
- Aggregate after local training → raw rows never move; only parameters move.
- Explain after metrics → explanations describe *computed* results, not guesses.

---

## Slide 6 — Layer 1: Data Pipeline (What & Why)

**What it does**
- Generates/loads the dataset (default: UCI-Cleveland-style **13-feature** heart-disease schema + binary target).
- Validates schema, profiles columns, detects missing/invalid values, duplicates, **IQR outliers** (continuous features only), and class balance.
- Produces a **`DataQualityReport`** — a deterministic, structured artifact.
- Creates a **stratified train/test split**.
- Partitions training data into three hospitals using **IID** or **non-IID** strategies.

**Partitioning strategies**

| Strategy | How | Purpose |
|---|---|---|
| **IID** | Round-robin, class-balanced assignment to A/B/C | Balanced "best case" |
| **Non-IID** | Deterministic label-skew quotas around the global positive rate | Realistic "hospitals differ" case |

**Leakage controls (say this clearly)**
- Test set created *before* partitioning/preprocessing.
- Preprocessors fit on **training data only**.
- `assert_no_split_leakage` checks: disjoint train/test, disjoint client IDs, full train coverage, no duplicate rows across splits/clients.

> **Why:** If test data leaks into training, your metrics lie. We enforce separation automatically and test it.

---

## Slide 7 — Layer 2: Machine Learning & Evaluation

**Models trained (three families, for comparison)**

| Model | Role | Why |
|---|---|---|
| **Logistic Regression** | Centralized baseline | Simple, interpretable linear reference |
| **Random Forest** | Centralized baseline | Nonlinear tree ensemble; gives feature importance |
| **MLP (neural net)** | Centralized + local + federated | Same architecture everywhere → fair comparison |

**Full metric suite (calculated by Python, never by the LLM)**

| Metric | What it tells you |
|---|---|
| Accuracy | Overall correctness |
| Precision | Of predicted positive, how many are right |
| Recall | Of actual positive, how many we caught |
| F1 | Balance of precision & recall |
| ROC-AUC | Ranking quality across thresholds |
| PR-AUC | Ranking quality under class imbalance |
| Specificity | Correctly identified negatives |
| Brier score | How well-calibrated probabilities are |
| Confusion matrix | Full breakdown of errors |

**Explainability**
- Global feature importance (Random Forest).
- SHAP / local contributions where compatible.
- Linear coefficient explanation for the prediction service.
- Framed as **associative, not causal**.

**Tracking:** MLflow-compatible local tracking + saved artifacts (local only; remote tracking URIs rejected by design).

> **Why so many metrics?** One number hides failure. In medical-style prediction, recall and calibration matter as much as accuracy. We compute all of them in code so results are reproducible and trustworthy.

---

## Slide 8 — Layer 3: Federated Learning (The Heart of the Project)

**Concept in one line:** *Bring the model to the data, not the data to the model.*

```
                ┌──────────────────────┐
                │     COORDINATOR      │
                │   global model (θ)   │
                └──────┬───────┬───────┘
          send θ       │       │      send θ
        ┌──────────────┘       └──────────────┐
        ▼                                     ▼
  ┌───────────┐   ┌───────────┐   ┌───────────┐
  │ HOSPITAL A│   │ HOSPITAL B│   │ HOSPITAL C│
  │ local data│   │ local data│   │ local data│
  │ train 2   │   │ train 2   │   │ train 2   │
  │ epochs    │   │ epochs    │   │ epochs    │
  └─────┬─────┘   └─────┬─────┘   └─────┬─────┘
        │  update θ_A   │  update θ_B   │  update θ_C
        └───────────────┴───────┬───────┘
                                ▼
                    FedAvg: θ ← weighted average
                    (repeat for 5 rounds)
```

**Configuration (all configurable)**

| Parameter | Default |
|---|---|
| Clients | 3 (Hospital A/B/C) |
| Rounds | 5 |
| Local epochs | 2 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Seed | 42 (deterministic) |
| Partition | IID or non-IID |

**Execution modes**
- `stdlib` — deterministic in-process FedAvg loop (default for research).
- `flower` — real Flower 1.x simulation (no silent fallback).
- `auto` — try Flower, record fallback reason if unavailable.

**What crosses the boundary?**
- Only **model parameters** and permitted metadata.
- **Never** raw patient rows. Raw hospital data is never pooled.
- Honest caveat: this is a **simulation privacy boundary**, *not* a formal guarantee — no differential privacy or secure aggregation is claimed.

> **Why Federated Learning?** It lets hospitals collaborate on a shared model while keeping data local. We simulate it locally so the full workflow is reproducible on a laptop.

---

## Slide 9 — Layer 4: Agentic AI Workflow (7 Agents)

The agents are a **LangGraph state graph**. They interpret structured experiment outputs; they do **not** touch raw data and do **not** compute metrics.

```
        ┌──────────────┐
        │ ORCHESTRATOR │  validates request, starts workflow
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ DATA QUALITY │  reviews DataQualityReport
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │  RESEARCH    │  summarizes docs + computed reports (web opt-in)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ MODEL ANALYST│  interprets metrics + per-client metrics
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │RISK/FAIRNESS │  risk report with explicit limitations
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │DECISION SUPP.│  experimental=true, human_review_required=true
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │  REVIEWER    │  approved / needs_revision / rejected
        └──────────────┘
              │ (needs_revision)
              └──── bounded retry (max_retries) ────┘
```

**Key design choices (say these)**
- **Agents see reports, not patients.** Payloads contain metrics, findings, evidence references — no feature vectors, no identifiers.
- **LLM is optional.** If no OpenRouter key, or if structured output fails, the system falls back to **deterministic Python-generated reports**. ML/FL always works without any LLM.
- **LLMs never compute.** Python computes every metric, explanation, and drift value. The LLM only *interprets*.
- **Reviewer safety gate.** Reviewer can approve, request one bounded revision, or reject. No automatic model promotion. No clinical claims.
- **Structured output validated with Pydantic.** Invalid output → one bounded retry.

> **Why agentic AI here?** Because metrics alone don't communicate. Agents turn deterministic numbers into a readable, reviewed narrative — safely, with guardrails and an offline fallback.

> **Why 7 separate agents instead of one prompt?** Separation of responsibility: each agent has one job and one schema. Easier to validate, test, and audit. A failure in one stage is visible and bounded.

---

## Slide 10 — Layer 5: Backend, Persistence & Dashboard

**Backend — FastAPI, `/api/v1`**

| Area | Endpoints |
|---|---|
| Health | `GET /health` |
| Datasets | list, generate, quality report, partitions |
| Experiments | list, create, get, run, metrics |
| Predictions | create, list, get |
| Reports / Agents | list, analyze, get |
| Monitoring | `GET /monitoring` |

**Persistence — SQLite + SQLAlchemy 2.x**
Stores **metadata and outputs only**: datasets, experiments, training status, models, predictions, reports, agent workflows, audit events.
- Predictions store an **input hash + output**, not raw feature rows.
- No raw patient data in agent logs.

**Frontend — React 19 + TypeScript + Vite**
Seven views consuming **real API responses** (no mock data):
Overview · Datasets · Experiments · Training · Predictions · Reports · Monitoring
Charts via Recharts. Clearly labels everything as **experimental / non-diagnostic**.

> **Why a dashboard?** A prototype is only convincing if a human can *see and drive* the workflow: create an experiment, run it, inspect metrics, trigger agent analysis, view the report, and check monitoring.

---

## Slide 11 — Guardrails: Privacy & Safety (Panelists love this)

**Privacy**
- Raw hospital training data is **never pooled** for federated learning.
- Agents receive **deterministic reports and metadata only** — never raw rows or patient inputs.
- OpenRouter (if used) receives **permitted structured summaries only**.
- Prediction storage uses an **input hash**, not raw features.
- Local-only SQLite/MLflow; remote tracking rejected.

**Correctness / safety**
- **Python computes all metrics, explanations, drift.** The LLM never does math.
- ML and FL **work with no LLM available** (deterministic fallback).
- Reviewer enforces structured checks and **bounded revision** (max one controlled retry).
- Every output is marked **experimental**; `human_review_required = true`.
- **No** automatic clinical decision, diagnosis, or model promotion.

> **Speaker note:** This slide answers "isn't it dangerous to let AI talk about disease?" — No, because the AI cannot invent numbers, cannot see patients, and cannot decide anything. Humans review everything.

---

## Slide 12 — Research Experiments (E1–E6)

Phase 9 added a reproducible suite so claims are backed by controlled comparisons — not vibes.

| ID | Experiment | Model | Partition | Purpose |
|---|---|---|---|---|
| **E1** | Centralized LogReg | LogReg | IID | Linear reference |
| **E2** | Centralized Random Forest | RF | IID | Nonlinear reference |
| **E3** | Centralized MLP | MLP | IID | Neural reference (FL-compatible) |
| **E4** | Three local-only MLPs | MLP | IID | No-aggregation reference |
| **E5** | Federated MLP | MLP + FedAvg | IID | Federated, balanced labels |
| **E6** | Federated MLP | MLP + FedAvg | Non-IID | Federated under label skew |

**Valid comparisons**
- **E3 vs E5** → centralized vs federated (IID). *Does federation cost accuracy?*
- **E5 vs E6** → federated IID vs federated non-IID. *How much does label skew hurt?*
- **E4 vs E5** → local-only vs aggregated. *Does aggregation help?*
- **E1/E2 vs E3** → directional only (different model families/preprocessing).

**Reproduce it:**
```bash
python -m backend.scripts.run_research_experiment \
  --seeds 42 --rounds 1 --output-dir ./research_results
```

> **Speaker note:** "We deliberately separated experiments so each comparison changes one thing at a time. That is what makes the results scientifically meaningful."

---

## Slide 13 — Verification & Testing (Proof it works)

**Recorded verification**
- Phase 8 acceptance: `pytest -q` → **63 passed**; `ruff check backend` → clean; frontend production build → succeeds; end-to-end API smoke run completed.
- Phase 9 acceptance: **79 tests passed**; `ruff check backend` clean; research runner + agent validation tests added.

**Test coverage by area (actual test files):**
- Data pipeline & leakage (`test_data_pipeline.py`)
- ML baselines, metrics, persistence, tracking, explainability
- Federated simulation, FedAvg, Flower path
- Agents (including failure paths) + research validation
- API integration, schemas, health
- Research datasets & experiments

**Lint & build:** `ruff check backend`, `npm run build`.

> **Speaker note:** "Every phase had to pass tests before we moved on. We did not claim a feature works until a test proved it."

---

## Slide 14 — Limitations (Be honest — it builds credibility)

- **Simulated hospitals on one machine** — not a real distributed deployment.
- **No clinical validation**, no EHR integration, no regulatory claim.
- **No differential privacy or secure aggregation** — FL here is a simulation boundary, not a formal privacy guarantee.
- **Synthetic/default dataset** is not representative of real clinical populations.
- **LLM output is summarization, not authority** — deterministic fallback always exists.
- **Agent/reviewer decisions are quality-control aids**, not clinical approvals.

> **Speaker note:** "We are explicit about what this is *not*. That honesty is part of the design contract."

---

## Slide 15 — Future Work

- Add **secure aggregation** and **differential privacy** experiments.
- Evaluate on **approved real-world datasets** under governance.
- Stronger **drift monitoring**, calibration analysis, fairness audits.
- **Asynchronous / real federated clients**.
- **Authenticated multi-user** deployment with audit logging.
- Formal **user studies** for clinician/researcher dashboard usability.

---

## Slide 16 — Tech Stack (for the "what did you use" question)

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| API | FastAPI + Pydantic 2.x |
| Database | SQLite + SQLAlchemy 2.x |
| ML | scikit-learn 1.x, pandas, NumPy |
| Neural net | PyTorch 2.x CPU (optional extra, with deterministic fallback) |
| Federated Learning | Flower 1.x (`flwr>=1.13,<2.0`) |
| Agents | LangGraph / LangChain 1.x |
| LLM (optional) | OpenRouter + Pydantic structured output |
| Tracking | MLflow 3.x (local) |
| Frontend | React 19, TypeScript, Vite, Recharts |

> **Speaker note:** "Versions are pinned to one generation per library on purpose — we avoided mixing incompatible API generations."

---

## Slide 17 — Live Demo Walkthrough (script for the demo)

If you get to demo, follow this exact order (it maps to the implementation):

1. **Start backend** → open `GET /api/v1/health` → shows the service is alive.
2. **Datasets** → generate/register dataset → show **quality report** (missing values, duplicates, outliers, balance) and **partitions** (Hospital A/B/C).
3. **Experiments** → create an experiment → **run** it → status becomes `completed`.
4. **Metrics** → show the metric cards + comparison (centralized vs local vs federated).
5. **Agents** → trigger analysis → show the 7-stage report and the **reviewer verdict** + `human_review_required`.
6. **Predictions** → submit a sample → show **experimental** prediction + explanation.
7. **Monitoring** → show drift/performance history.
8. **Dashboard** → the React UI showing the same real data.

> **Speaker note:** "Every number you see on screen came from the backend, not from the frontend. The UI has no mock data."

---

## Slide 18 — Likely Panel Questions & Strong Answers

**Q: What exactly is federated learning?**
> "Instead of moving patient data to a central server, we send the model to each hospital. Each hospital trains locally, and only the model *updates* (parameters) go back to a coordinator, which averages them with FedAvg. Raw data never leaves the hospital."

**Q: How do you know there's no data leakage?**
> "The test set is created before partitioning, preprocessors are fit on training data only, and we automatically assert that train/test and client sets are disjoint with no duplicate rows. There are tests for this."

**Q: Do the LLMs compute the metrics?**
> "No. Python computes every metric, explanation and drift value. The LLM only interprets the structured report. If the LLM is unavailable, deterministic Python fallback reports are used and the system still works."

**Q: What if the LLM fails or returns garbage?**
> "Structured output is validated with Pydantic. Invalid output gets one bounded retry, and then we fall back to deterministic reports. The workflow never breaks the ML pipeline."

**Q: Is this clinically usable?**
> "No, and we never claim that. It's an experimental prototype with no clinical validation. Every output is marked experimental and requires human review. No automatic diagnosis or model promotion."

**Q: Why IID *and* non-IID?**
> "IID is the balanced best case. Non-IID simulates real hospitals with different patient populations. Comparing them (E5 vs E6) shows how much label skew affects federated performance."

**Q: What is the role of the reviewer agent?**
> "It's the safety gate. It checks the structured report, can request one bounded revision or reject. It prevents the system from presenting low-quality or unsafe output as final."

**Q: Why three agents/lanes... isn't it over-engineered?**
> "The agent stages separate concerns — data quality, model analysis, risk, decision support, review. Each has one schema and one job, which makes validation and auditing tractable. The same philosophy applies to the data/model/app lanes."

**Q: What would you do with more time / real data?**
> "Add secure aggregation and differential privacy, validate on approved real datasets, add stronger fairness and calibration analysis, and test with real asynchronous clients."

**Q: What was the hardest part?**
> "Keeping the privacy and leakage guarantees airtight across every boundary — data split, partitioning, federated aggregation, and agent payloads — and making the agentic layer safe when the LLM is optional."

---

## Slide 19 — 60-Second Closing Pitch (memorize this)

> "FedMed-AI is a local research prototype that shows how **federated learning** and **agentic AI** can work together for disease prediction.
> Three simulated hospitals train on their own data, and a coordinator combines their models with **FedAvg** — raw patient data never moves.
> A **7-agent LangGraph workflow** then interprets the deterministic metrics and produces a **human-review-required** report.
> Python computes all the numbers; the LLM only interprets; and everything works offline if the LLM is unavailable.
> The whole system — data, models, backend, dashboard — is tested and runs on a single CPU machine.
> It is experimental, explicitly not a diagnostic tool, and designed so every result is reproducible and every limitation is stated."

---

## Appendix — One-Page Cheat Sheet (print this)

**Project:** FedMed-AI — Federated Learning + Agentic AI for disease prediction (experimental prototype).

**Flow:** Dataset → Validate/Quality → Split → Preprocess (train only) → Partition A/B/C → Train (centralized / local / federated FedAvg) → Metrics + Explanations + Tracking → SQLite → Deterministic reports → 7 Agents → Reviewer → FastAPI → React.

**Three hospitals:** A, B, C (simulated, separate partitions).
**FedAvg defaults:** 3 clients, 5 rounds, 2 local epochs, batch 32, lr 0.001, seed 42.
**7 Agents:** Orchestrator → Data Quality → Research → Model Analyst → Risk/Fairness → Decision Support → Reviewer.
**Models:** LogReg, Random Forest, MLP.
**Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, Brier, confusion matrix.
**Experiments:** E1–E6 (centralized vs local vs federated; IID vs non-IID).
**Stack:** Python/FastAPI/Pydantic 2, SQLite/SQLAlchemy 2, scikit-learn, Flower 1.x, LangGraph 1.x, MLflow, React 19/TS/Vite.
**Guardrails:** no raw data to agents/LLM; Python computes all metrics; LLM optional with deterministic fallback; reviewer gate; human review required; no clinical claims.
**Status:** 9/9 phases complete, 79 tests passing, lint clean, frontend builds.
**Honest limits:** simulated single-machine hospitals, no DP/secure aggregation, no clinical validation, synthetic data.

**Golden rules to repeat if asked:**
1. Raw patient data never leaves the hospital — only model parameters move.
2. Agents interpret reports; they never see or touch raw data.
3. Python computes; the LLM only explains.
4. Every output is experimental and human-reviewed.
