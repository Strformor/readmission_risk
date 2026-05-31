"""Orchestration tests (offline mode): routing is driver-conditioned and the
high-risk guardrail forces human escalation."""
import os

os.environ["AGENT_FORCE_OFFLINE"] = "1"

from src.agent.graph import build_graph  # noqa: E402
from src.agent.llm import LLMHandle  # noqa: E402

HANDLE = LLMHandle(offline=True)


def _state(score, drivers, band):
    return {
        "patient_id": "p1", "risk_score": score, "risk_band": band,
        "shap_drivers": drivers, "patient_context": {},
        "specialist_findings": {}, "action_log": [], "messages": [],
    }


def _run(state):
    g = build_graph(HANDLE)
    return g.invoke(state, config={"configurable": {"thread_id": state["patient_id"]}})


def test_high_risk_forces_care_management_escalation():
    drivers = [{"feature": "prior inpatient visits", "raw_feature": "number_inpatient",
                "direction": "increases", "contribution": 0.4}]
    out = _run(_state(0.8, drivers, "high"))
    assert "care_management" in out["active_specialists"]
    assert out["final_plan"]["requires_clinician_review"] is True


def test_medication_driver_routes_to_medication_specialist():
    drivers = [{"feature": "insulin Down", "raw_feature": "insulin_Down",
                "direction": "increases", "contribution": 0.3}]
    out = _run(_state(0.35, drivers, "medium"))
    assert "medication" in out["active_specialists"]


def test_routing_differs_by_driver():
    util = _run(_state(0.35, [{"feature": "prior emergency", "raw_feature":
                "number_emergency", "direction": "increases", "contribution": 0.3}], "medium"))
    edu = _run(_state(0.35, [{"feature": "A1C test ordered", "raw_feature":
                "A1C_measured", "direction": "increases", "contribution": 0.3}], "medium"))
    assert util["active_specialists"] != edu["active_specialists"]


def test_actions_are_logged_in_state():
    drivers = [{"feature": "prior inpatient visits", "raw_feature": "number_inpatient",
                "direction": "increases", "contribution": 0.4}]
    out = _run(_state(0.8, drivers, "high"))
    assert len(out["action_log"]) > 0
    assert all("tool" in a and "specialist" in a for a in out["action_log"])
