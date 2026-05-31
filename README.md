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
                                  ┌────────── Supervisor (router) ──────────┐
                                  │   routes on the patient's risk drivers   │
                                  ▼            ▼            ▼            ▼
                            medication   scheduling   education   care_management   (specialist agents,
                                  │            │            │            │           each with its own tools)
                                  └────────────┴──── finalize ┴────────────┘
                                                     │
                                          justified care plan + FHIR action log
```

- **Model rigor:** patient-level (leakage-safe) split, cost-sensitive XGBoost,
  PR-AUC / ROC-AUC / calibration, subgroup fairness check, SHAP explanations.
- **Orchestration:** LangGraph supervisor + specialist agents (fan-out via the
  Send API). Each specialist calls mocked, FHIR-shaped tools logged to SQLite.
  High-risk patients force human care-manager escalation (guardrail).
- **LLM:** provider-swappable (`init_chat_model`, default Claude). A deterministic
  offline fallback runs the whole graph with **no API key** (used by the tests).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp (for xgboost)

python -m src.ingest.load_duckdb         # CSV -> DuckDB (cleaning + target)
python -m src.ingest.eda                 # dataset characteristics report
python -m src.model.train                # train + evaluate + MLflow + save model
python -m src.agent.graph                # CLI demo of the multi-agent plan

uvicorn src.scoring.app:app --port 8000  # REST API (see /docs)
pytest -q                                # tests (run offline)
```

Set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` + `LLM_MODEL=openai:gpt-4o`) to run
the agents with a real LLM instead of the offline fallback.

## API

| Method | Path | Purpose |
|---|---|---|
| GET  | `/patients` | sample encounters for the demo picker |
| POST | `/score` | risk probability + band + SHAP drivers |
| POST | `/coordinate` | run the multi-agent graph → care plan + action log |
| GET  | `/interventions/{patient_id}` | FHIR-shaped audit log |

## Layout

```
src/ingest/        CSV -> DuckDB, EDA
src/features/      feature engineering + leakage-safe split (one sklearn pipeline)
src/model/         training, evaluation, SHAP explainer
src/scoring/       FastAPI service
src/agent/         LangGraph supervisor + specialists, tools, prompts
src/interventions/ FHIR-shaped SQLite audit log
tests/             pipeline parity, tools, orchestration
```
