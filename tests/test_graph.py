"""Orchestration tests (offline mode): routing is driver-conditioned and the
high-risk guardrail forces human escalation."""
import os

os.environ["AGENT_FORCE_OFFLINE"] = "1"

from src.agent import reasoning  # noqa: E402
from src.agent.graph import build_graph  # noqa: E402
from src.agent.llm import LLMHandle  # noqa: E402

HANDLE = LLMHandle(offline=True)


def _state(score, drivers, band, budget=None):
    return {
        "patient_id": "p1", "risk_score": score, "risk_band": band,
        "shap_drivers": drivers, "patient_context": {},
        "budget": budget or {"max_total_actions": 3, "max_replans": 2},
        "specialist_findings": {}, "selected_actions": [], "dropped_actions": [],
        "priority_specialists": [], "replan_count": 0,
        "action_log": [], "messages": [],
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


def test_arbitration_enforces_action_budget():
    """A tight budget forces the supervisor to drop lower-value proposals."""
    drivers = [{"feature": "insulin Up", "raw_feature": "insulin_Up",
                "direction": "increases", "contribution": 0.3},
               {"feature": "prior emergency", "raw_feature": "number_emergency",
                "direction": "increases", "contribution": 0.25}]
    out = _run(_state(0.35, drivers, "medium", budget={"max_total_actions": 1,
                                                       "max_replans": 0}))
    assert len(out["selected_actions"]) <= 1
    assert len(out["dropped_actions"]) >= 1
    assert any("budget" in d["drop_reason"] for d in out["dropped_actions"])


def test_critique_replans_to_add_high_risk_escalation():
    """High-risk patient whose drivers don't route to care_management gets the
    escalation added by the critique->replan loop (not a hardcoded branch)."""
    drivers = [{"feature": "prior emergency", "raw_feature": "number_emergency",
                "direction": "increases", "contribution": 0.4}]
    out = _run(_state(0.8, drivers, "high"))
    assert out["replan_count"] >= 1
    assert "care_management" in out["active_specialists"]
    assert any(a["tool"] == "assign_care_manager" for a in out["selected_actions"])
    assert out["critique"]["sufficient"] is True


def test_selected_actions_drive_the_action_log():
    drivers = [{"feature": "prior inpatient visits", "raw_feature": "number_inpatient",
                "direction": "increases", "contribution": 0.4}]
    out = _run(_state(0.8, drivers, "high"))
    assert len(out["action_log"]) == len(out["selected_actions"])


def test_arbitrate_carries_forward_prior_selected_actions():
    """A replan round whose specialists propose fewer actions must not discard a
    good action kept in an earlier round (carry-forward fix). Without it, the
    `send_reminder` kept last round would vanish when only care_management
    proposes this round."""
    prior = reasoning._proposal(
        "medication", "send_reminder",
        {"patient_id": "p1", "channel": "sms", "topic": "medication_adherence",
         "reason": "adherence"}, "adherence", 0.3, "reminder:medication_adherence")
    state = {
        "budget": {"max_total_actions": 3, "max_replans": 2},
        "selected_actions": [prior],
        "specialist_findings": {"care_management": {"summary": "", "proposals": [
            reasoning._proposal("care_management", "assign_care_manager",
                                {"patient_id": "p1", "urgency": "urgent", "reason": "esc"},
                                "esc", 1.3, "care_manager")]}},
        "priority_specialists": ["care_management"],
    }
    tools = {a["tool"] for a in reasoning.arbitrate(state)["selected_actions"]}
    assert "send_reminder" in tools          # carried forward, not lost
    assert "assign_care_manager" in tools     # added this round


def test_arbitrate_does_not_log_regenerated_duplicate_as_dropped():
    """A carried-forward action that a specialist re-proposes identically is the
    SAME action, not a dropped proposal -- it must not appear in dropped."""
    args = {"patient_id": "p1", "days": 7, "provider_type": "primary_care",
            "reason": "follow-up"}
    prior = reasoning._proposal("scheduling", "schedule_followup", dict(args),
                                "follow-up", 0.4, "followup:primary_care")
    fresh = reasoning._proposal("scheduling", "schedule_followup", dict(args),
                                "follow-up", 0.4, "followup:primary_care")
    state = {
        "budget": {"max_total_actions": 3, "max_replans": 2},
        "selected_actions": [prior],
        "specialist_findings": {"scheduling": {"summary": "", "proposals": [fresh]}},
        "priority_specialists": [],
    }
    out = reasoning.arbitrate(state)
    followups = [a for a in out["selected_actions"] if a["tool"] == "schedule_followup"]
    assert len(followups) == 1               # deduped to a single action
    assert out["dropped_actions"] == []      # identical regeneration is not a drop
