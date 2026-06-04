"""FastAPI service: real-time risk scoring + multi-agent care coordination.

Endpoints
  GET  /health                     liveness + LLM mode
  GET  /patients?n=               a curated sample of encounters (demo dropdown)
  GET  /patients/{rid}            one encounter by row id
  POST /score                     {risk, band, drivers} for an encounter
  POST /coordinate                run the multi-agent graph -> care plan + log
                                  (?human_review=true pauses at the clinician gate)
  POST /coordinate/{tid}/review   resume a paused run with a clinician decision
  GET  /interventions/{patient}   the FHIR-shaped action log for a patient

The model + SHAP explainer + compiled graph are loaded once at startup.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from uuid import uuid4

import duckdb
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.agent.graph import _band, build_graph, resume_review, run_for_encounter
from src.agent.llm import load_llm
from src.interventions import store
from src.model.explain import RiskExplainer

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "diabetes.duckdb"
MONITOR_DIR = ROOT / "data" / "monitoring"

DISPLAY_COLS = ["patient_nbr", "age", "gender", "race", "time_in_hospital",
                "num_medications", "number_inpatient", "number_emergency",
                "insulin", "A1Cresult", "diag_1"]

app = FastAPI(title="Readmission Risk + Care Coordination")
# CORS defaults to open (demo), but can be locked to specific origins post-deploy
# via ALLOWED_ORIGINS="https://your-app.vercel.app" (comma-separated) with no code change.
_origins_env = os.environ.get("ALLOWED_ORIGINS", "*").strip()
_allow_origins = ["*"] if _origins_env == "*" else [o.strip() for o in _origins_env.split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_allow_origins, allow_methods=["*"],
                   allow_headers=["*"])

# --- per-IP rate limiting (protects compute always; tokens when on the live LLM) -
# Configurable via RATE_LIMIT (e.g. "120/minute"). Keyed by the real client IP
# (X-Forwarded-For first hop, since Render/Vercel sit behind a proxy). Degrades to
# a no-op if slowapi isn't installed, so local runs never hard-fail on the dep.
RATE_LIMIT = os.environ.get("RATE_LIMIT", "120/minute")
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded

    def _client_ip(request: Request) -> str:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
        return request.client.host if request.client else "anon"

    limiter = Limiter(key_func=_client_ip)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    def rate_limit():
        return limiter.limit(RATE_LIMIT)
except ImportError:  # slowapi not installed -> no limiting
    def rate_limit():
        return lambda fn: fn

# Loaded once.
_explainer: RiskExplainer | None = None
_handle = None
_graph = None


@app.on_event("startup")
def _startup() -> None:
    global _explainer, _handle, _graph
    _explainer = RiskExplainer()
    _handle = load_llm()
    # Durable Postgres checkpointer when DATABASE_URL is set (Supabase), else
    # in-process MemorySaver. Lets the review-gate pause/resume survive restarts.
    from src.agent.checkpointer import make_checkpointer
    _graph = build_graph(_handle, checkpointer=make_checkpointer())


def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=True)


def _encounter_by_rid(rid: int):
    con = _con()
    df = con.execute("SELECT * FROM encounters WHERE rowid = ?", [rid]).df()
    con.close()
    if len(df) == 0:
        raise HTTPException(404, f"No encounter with rid={rid}")
    return df


class Encounter(BaseModel):
    rid: Optional[int] = None       # look up by row id, OR
    data: Optional[dict] = None     # pass a raw encounter dict


def _resolve(enc: Encounter):
    if enc.rid is not None:
        return _encounter_by_rid(enc.rid)
    if enc.data:
        import pandas as pd
        return pd.DataFrame([enc.data])
    raise HTTPException(400, "Provide either 'rid' or 'data'.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok",
            "llm_mode": "offline" if (_handle and _handle.offline) else _handle.model_name}


@app.get("/patients")
def patients(n: int = 12) -> list[dict]:
    """A spread of encounters across risk profiles for the demo picker."""
    con = _con()
    q = f"""
        (SELECT rowid AS rid, {','.join(DISPLAY_COLS)} FROM encounters
            WHERE number_inpatient >= 2 LIMIT {n // 3})
        UNION ALL
        (SELECT rowid AS rid, {','.join(DISPLAY_COLS)} FROM encounters
            WHERE num_medications >= 20 AND insulin <> 'No' LIMIT {n // 3})
        UNION ALL
        (SELECT rowid AS rid, {','.join(DISPLAY_COLS)} FROM encounters
            WHERE number_inpatient = 0 AND number_emergency = 0 LIMIT {n // 3})
    """
    df = con.execute(q).df()
    con.close()
    return df.to_dict(orient="records")


@app.get("/patients/{rid}")
def patient(rid: int) -> dict:
    df = _encounter_by_rid(rid)
    return df[DISPLAY_COLS].iloc[0].to_dict()


@app.get("/encounter/{rid}")
def encounter(rid: int) -> dict:
    """The FULL raw encounter row (every column the model pipeline needs), as a
    JSON-safe dict. Powers the 'what-if' editor: the frontend loads a real
    encounter as a template, tweaks a few fields, and POSTs it back to
    /coordinate via the `data` route -- a patient that need not exist in the DB."""
    import math

    df = _encounter_by_rid(rid)
    row = df.iloc[0].to_dict()
    # numpy/NaN -> JSON-safe native types
    clean = {}
    for k, v in row.items():
        if isinstance(v, float) and math.isnan(v):
            clean[k] = None
        elif hasattr(v, "item"):           # numpy scalar
            clean[k] = v.item()
        else:
            clean[k] = v
    return clean


@app.post("/score")
@rate_limit()
def score(request: Request, enc: Encounter) -> dict:
    df = _resolve(enc)
    risk = _explainer.risk(df)
    drivers = _explainer.top_drivers(df)
    return {
        "patient_id": str(df.iloc[0]["patient_nbr"]),
        "risk_probability": round(risk, 4),
        "risk_band": _band(risk),
        "shap_drivers": drivers,
    }


def _interrupt_value(state: dict):
    """If the graph paused at the human-in-the-loop gate, return the review
    request surfaced to the clinician; otherwise None."""
    intr = state.get("__interrupt__")
    if not intr:
        return None
    first = intr[0]
    return getattr(first, "value", first)


def _coordinate_result(pid: str, thread_id: str, state: dict) -> dict:
    """Build the coordination response from the (possibly mid-run) graph state.
    The same full snapshot is returned whether the run completed or PAUSED at the
    clinician gate, so the review workspace can render the proposed plan, drivers,
    and trace at the pause point. When paused, `status` is "pending_review" and
    `review_request` carries the clinician prompt (proposed actions + prior
    rejections); `final_plan` is absent until the plan is approved and finalized."""
    review = _interrupt_value(state)
    out = {
        "status": "pending_review" if review is not None else "complete",
        "patient_id": pid,
        "thread_id": thread_id,
        "risk_probability": round(state.get("risk_score", 0.0), 4),
        "risk_band": state.get("risk_band"),
        "shap_drivers": state.get("shap_drivers", []),
        "active_specialists": state.get("active_specialists", []),
        "routing_rationale": state.get("routing_rationale", ""),
        "specialist_findings": state.get("specialist_findings", {}),
        "selected_actions": state.get("selected_actions", []),
        "dropped_actions": state.get("dropped_actions", []),
        "critique": state.get("critique", {}),
        "replan_count": state.get("replan_count", 0),
        "review_decision": state.get("review_decision", {}),
        "review_history": state.get("review_history", []),
        "trace": state.get("messages", []),
        "action_log": state.get("action_log", []),
        "notifications": state.get("notifications", []),
        "final_plan": state.get("final_plan"),
    }
    if review is not None:
        out["review_request"] = review
    return out


@app.post("/coordinate")
@rate_limit()
def coordinate(request: Request, enc: Encounter, human_review: bool = False) -> dict:
    df = _resolve(enc)
    pid = str(df.iloc[0]["patient_nbr"])
    store.clear(pid)
    # Fresh thread per call: the MemorySaver checkpointer persists state per
    # thread_id, so a stable per-patient id let a re-score of the same patient
    # resume the previous run and carry its actions forward. A unique id makes
    # every scoring independent. With human_review=True the run may pause at the
    # clinician gate; the returned thread_id is how the caller resumes it.
    thread_id = f"api-{pid}-{uuid4().hex[:8]}"
    state = run_for_encounter(df, _handle, thread_id=thread_id,
                              explainer=_explainer, graph=_graph,
                              human_review=human_review)
    return _coordinate_result(pid, thread_id, state)


class ReviewDecision(BaseModel):
    status: str                       # "approved" | "rejected" | "modified"
    comment: Optional[str] = None     # why the clinician rejected (the agent reads this back)
    feedback: Optional[str] = None    # alias for comment
    actions: Optional[list] = None    # clinician-edited actions (modified only)


@app.post("/coordinate/{thread_id}/review")
@rate_limit()
def coordinate_review(request: Request, thread_id: str, decision: ReviewDecision) -> dict:
    """Resume a coordination run paused at the clinician review gate with the
    clinician's decision. Returns the completed plan, or another pending-review
    payload if the revised plan still needs sign-off (e.g. after a rejection)."""
    pid = thread_id.split("-")[1] if thread_id.startswith("api-") else thread_id
    state = resume_review(decision.dict(exclude_none=True), thread_id, _graph)
    return _coordinate_result(pid, thread_id, state)


@app.get("/interventions/{patient_id}")
def interventions(patient_id: str) -> list[dict]:
    return store.get_actions(patient_id)


@app.get("/monitoring")
def monitoring_index() -> dict:
    """Which Evidently drift reports have been generated (run src.monitoring.drift)."""
    reports = sorted(p.stem for p in MONITOR_DIR.glob("*.html")) if MONITOR_DIR.exists() else []
    return {"reports": reports}


@app.get("/monitoring/{name}")
def monitoring_report(name: str):
    """Serve a generated Evidently drift report as HTML."""
    path = MONITOR_DIR / f"{name}.html"
    if not path.exists():
        raise HTTPException(404, f"No report '{name}'. Run: python -m src.monitoring.drift")
    return FileResponse(path, media_type="text/html")
