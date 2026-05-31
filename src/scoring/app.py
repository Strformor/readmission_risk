"""FastAPI service: real-time risk scoring + multi-agent care coordination.

Endpoints
  GET  /health                     liveness + LLM mode
  GET  /patients?n=               a curated sample of encounters (demo dropdown)
  GET  /patients/{rid}            one encounter by row id
  POST /score                     {risk, band, drivers} for an encounter
  POST /coordinate                run the multi-agent graph -> care plan + log
  GET  /interventions/{patient}   the FHIR-shaped action log for a patient

The model + SHAP explainer + compiled graph are loaded once at startup.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.graph import _band, build_graph, run_for_encounter
from src.agent.llm import load_llm
from src.interventions import store
from src.model.explain import RiskExplainer

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "diabetes.duckdb"

DISPLAY_COLS = ["patient_nbr", "age", "gender", "race", "time_in_hospital",
                "num_medications", "number_inpatient", "number_emergency",
                "insulin", "A1Cresult", "diag_1"]

app = FastAPI(title="Readmission Risk + Care Coordination")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

# Loaded once.
_explainer: RiskExplainer | None = None
_handle = None
_graph = None


@app.on_event("startup")
def _startup() -> None:
    global _explainer, _handle, _graph
    _explainer = RiskExplainer()
    _handle = load_llm()
    _graph = build_graph(_handle)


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


@app.post("/score")
def score(enc: Encounter) -> dict:
    df = _resolve(enc)
    risk = _explainer.risk(df)
    drivers = _explainer.top_drivers(df)
    return {
        "patient_id": str(df.iloc[0]["patient_nbr"]),
        "risk_probability": round(risk, 4),
        "risk_band": _band(risk),
        "shap_drivers": drivers,
    }


@app.post("/coordinate")
def coordinate(enc: Encounter) -> dict:
    df = _resolve(enc)
    pid = str(df.iloc[0]["patient_nbr"])
    store.clear(pid)
    state = run_for_encounter(df, _handle, thread_id=f"api-{pid}",
                              explainer=_explainer, graph=_graph)
    return {
        "patient_id": pid,
        "risk_probability": round(state["risk_score"], 4),
        "risk_band": state["risk_band"],
        "shap_drivers": state["shap_drivers"],
        "active_specialists": state["active_specialists"],
        "routing_rationale": state["routing_rationale"],
        "specialist_findings": state["specialist_findings"],
        "trace": state["messages"],
        "action_log": state["action_log"],
        "final_plan": state["final_plan"],
    }


@app.get("/interventions/{patient_id}")
def interventions(patient_id: str) -> list[dict]:
    return store.get_actions(patient_id)
