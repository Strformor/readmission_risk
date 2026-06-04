# Readmission Risk — Agentic Care Coordination

Predicts 30-day readmission risk for diabetic patients and runs a **multi-agent
orchestration** (a supervisor routing to specialist agents) that proposes a
**justified, driver-conditioned care plan** to reduce *preventable* readmissions.

It is decision **support**: the agents propose, a clinician approves. Trained on
the public [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
dataset (~100k encounters); interventions are simulated.

## Why it matters

~20% of Medicare patients are readmitted within 30 days and ~27% of those are
preventable. The model finds the high-risk preventable cases; the agents match
each patient to the intervention that addresses *their* specific risk driver, so
a fixed care-management budget prevents more readmissions.

## Architecture

```
 EHR encounter ─▶ Feature pipeline ─▶ XGBoost ─▶ SHAP drivers
                                                     │
                                                     ▼
        ┌──────────────────── Supervisor (router) ─────────────────────┐
        │              routes on the patient's risk drivers             │
        ▼            ▼              ▼                ▼                    │
  medication   scheduling   education   care_management   (specialists PROPOSE
        │            │              │                │      driver-justified actions)
        └────────────┴──── arbitrate ┴────────────────┘   budget + conflict resolution
                              │
                           critique ──insufficient & budget left──▶ replan (back to supervisor)
                              │ sufficient
                           review ──clinician rejects──▶ replan (back to supervisor)
                              │ approve / modify (human-in-the-loop gate, opt-in)
                           execute ─▶ notify recipients ─▶ finalize ─▶ care plan + FHIR log
```

- **Model rigor:** patient-level (leakage-safe) split, cost-sensitive XGBoost,
  PR-AUC / ROC-AUC / calibration, subgroup fairness check, SHAP explanations.
- **Orchestration:** LangGraph supervisor + specialist agents (fan-out via the
  Send API). Specialists **propose** driver-justified interventions; the
  supervisor **arbitrates** them deterministically under an action budget
  (dedupes conflicts, ranks by clinical value, drops the rest with a reason); a
  **critique** checks the plan for clinical sufficiency and can **replan** (loop
  back, prioritising the missing specialists). The high-risk human-in-the-loop
  escalation is *driven by the critique loop* — the plan is judged insufficient
  without it — not a hardcoded branch.
- **Human-in-the-loop review gate (opt-in):** with `human_review=true`, a
  high/medium-risk plan **pauses before any action fires** (LangGraph
  `interrupt`) and surfaces the proposed actions to a clinician. **Approve** /
  **modify** proceeds to execution; **reject** loops back to the supervisor with
  the clinician's **comment** (why they rejected). Comments **accumulate across
  rounds** (`review_history`) and are fed back into the supervisor/specialist
  prompts, so the agents infer from *every* prior objection — a real
  external-actor feedback loop, so "agents propose, a clinician approves" is
  enforced in code, not just claimed.
  Once approved, the surviving actions are **executed** via mocked, FHIR-shaped
  tools logged to SQLite, then each responsible recipient (case manager,
  pharmacist, scheduler, educator) is **notified** by a mocked FHIR `Communication`.
- **LLM:** provider-swappable (`init_chat_model`, default Claude). A deterministic
  offline fallback runs the whole graph with **no API key** (used by the tests).

## Run it

### Local (Python)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp (for xgboost)

python -m src.ingest.load_duckdb         # CSV -> DuckDB (cleaning + target)
python -m src.ingest.eda                 # dataset characteristics report
python -m src.model.train                # train + evaluate + MLflow + save model
python -m src.agent.graph                # CLI demo of the multi-agent plan
python -m src.monitoring.drift           # Evidently drift reports + outcome log

uvicorn src.scoring.app:app --port 8000  # REST API (see /docs)
pytest -q                                # tests (run offline)
```

Frontend — **Recase**, a clinical review dashboard (Vite + React):

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173 (proxies /api -> :8000)
```

Sign-in gate → an EHR-style 3-pane workspace: a **worklist** (real encounters,
risk-banded via live `/score`), a **review column** where the clinician
approves / rejects / modifies each proposed action and **signs & commits**
(driving the `human_review` gate — reject sends it back with a comment the agents
revise against), and an **evidence rail** (risk dial, vitals, SHAP drivers, agent
trace) with a live **what-if** re-score. Dark/light themes, collapsible rails.

Set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` + `LLM_MODEL=openai:gpt-4o`) to run
the agents with a real LLM instead of the offline fallback.

### One command (Docker Compose)

```bash
# Build the data + model on the host once (populates ./data and ./mlruns):
python -m src.ingest.load_duckdb && python -m src.model.train

docker compose up --build
#   api       -> http://localhost:8000/docs
#   frontend  -> http://localhost:5173
#   mlflow    -> http://localhost:5000
```

Defaults to the offline LLM fallback. For a real model, put `ANTHROPIC_API_KEY`
in a `.env` file and set `AGENT_FORCE_OFFLINE=0`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET  | `/patients` | sample encounters for the demo picker |
| POST | `/score` | risk probability + band + SHAP drivers |
| POST | `/coordinate` | run the multi-agent graph → plan + arbitration + action log (`?human_review=true` pauses at the clinician gate) |
| POST | `/coordinate/{thread_id}/review` | resume a paused run with a clinician decision (`approved` / `rejected` / `modified`) |
| GET  | `/interventions/{patient_id}` | FHIR-shaped audit log |
| GET  | `/monitoring` · `/monitoring/{name}` | list / serve Evidently drift reports |

## Layout

```
src/ingest/        CSV -> DuckDB, EDA
src/features/      feature engineering + leakage-safe split (one sklearn pipeline)
src/model/         training, evaluation, SHAP explainer
src/scoring/       FastAPI service
src/agent/         LangGraph supervisor + specialists, tools, prompts
src/interventions/ FHIR-shaped SQLite audit log
src/monitoring/    Evidently data + prediction drift, outcome log
frontend/          Vite + React demo UI (nginx in Docker)
tests/             pipeline parity, tools, orchestration
```

## Monitoring (honest framing)

The dataset is static historical data (1999–2008) — there is no live stream to
monitor, so `src/monitoring/drift.py` compares two clearly-labelled windows:

- **natural** — train split vs held-out test split (same era ⇒ ~0 drift; a real,
  reportable baseline);
- **shifted** — train split vs a **simulated** older / higher-utilisation
  population. Drift fires on `age_midpoint`, `number_diagnoses`, **and the
  model's `prediction`** — showing how an input-distribution shift propagates
  into the model's output, which is the early-warning signal a monitor exists
  to catch.

## Production scaling

The build is deliberately laptop-sized and honest about what it simulates. Each
local choice maps to a cloud equivalent — this is the roadmap, not the demo:

| Concern | This build (runs locally) | Production at scale |
|---|---|---|
| Storage | DuckDB (columnar file) | Snowflake / BigQuery |
| Ingestion | batch CSV → DuckDB | Kafka / Kinesis stream of discharge events |
| Feature parity | one sklearn `ColumnTransformer` (train = serve) | Feature store (Feast / Tecton) |
| Training / registry | XGBoost + MLflow (file store) | MLflow on a tracking server + model registry |
| Serving | FastAPI (one process) | FastAPI on Kubernetes / SageMaker, autoscaled |
| Agent orchestration | LangGraph + `MemorySaver` (in-proc) | LangGraph + durable checkpointer (Postgres/Redis) |
| Interventions | mocked FHIR-shaped tools → SQLite | real FHIR API, Twilio / SendGrid, scheduling system |
| Monitoring | Evidently HTML reports, on demand | Evidently/​Prometheus + Grafana, scheduled + alerting |
| Packaging | Docker Compose (api + frontend + mlflow) | Kubernetes / ECS Fargate, IaC, CI/CD |
| Human-in-the-loop | `requires_clinician_review` flag + care-manager escalation | clinician review queue wired to the EHR inbox |
