"""Human-in-the-loop review gate + recipient notifications (offline mode).

The gate is opt-in: with `human_review=True` a high/medium-risk plan PAUSES
(LangGraph interrupt) for a clinician to approve / reject / modify before any
action fires; on approval each responsible recipient is emailed (mocked). With
the gate off (the default) the graph runs end-to-end exactly as before.
"""
import os

os.environ["AGENT_FORCE_OFFLINE"] = "1"

from src.agent import reasoning  # noqa: E402
from src.agent.graph import build_graph, resume_review  # noqa: E402
from src.agent.llm import LLMHandle  # noqa: E402
from src.agent.tools import SPECIALIST_RECIPIENT  # noqa: E402
from src.interventions import store  # noqa: E402

HANDLE = LLMHandle(offline=True)

_DRIVERS = [{"feature": "prior inpatient visits", "raw_feature": "number_inpatient",
             "direction": "increases", "contribution": 0.4}]


def _state(score=0.8, band="high", human_review=False, pid="rev-p1"):
    return {
        "patient_id": pid, "risk_score": score, "risk_band": band,
        "shap_drivers": _DRIVERS, "patient_context": {},
        "budget": {"max_total_actions": 3, "max_replans": 2},
        "specialist_findings": {}, "selected_actions": [], "dropped_actions": [],
        "priority_specialists": [], "replan_count": 0, "human_review": human_review,
        "review_history": [], "action_log": [], "notifications": [], "messages": [],
    }


def _run(state, thread_id):
    g = build_graph(HANDLE)
    return g, g.invoke(state, config={"configurable": {"thread_id": thread_id}})


# --- the gate is opt-in: default behaviour is unchanged ---------------------

def test_default_no_gate_runs_to_completion():
    """Without human_review the high-risk plan executes straight through (the
    offline path / existing behaviour must not regress)."""
    _, out = _run(_state(human_review=False), "rev-default")
    assert "__interrupt__" not in out
    assert out["final_plan"]["clinician_review"] == "auto_approved"
    assert len(out["action_log"]) > 0


# --- the gate pauses, then approve / reject / modify resumes -----------------

def test_human_review_pauses_before_executing():
    g, out = _run(_state(human_review=True), "rev-pause")
    assert "__interrupt__" in out                 # graph paused at the gate
    assert not out.get("action_log")              # nothing executed yet
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "clinician_review_required"
    assert payload["proposed_actions"]            # the plan was surfaced


def test_approve_resumes_to_execute_and_notify():
    g, out = _run(_state(human_review=True), "rev-approve")
    assert "__interrupt__" in out
    final = resume_review({"status": "approved"}, "rev-approve", g)
    assert "__interrupt__" not in final
    assert len(final["action_log"]) > 0
    assert final["final_plan"]["clinician_review"] == "approved"
    # every executed action's recipient was emailed
    assert len(final["notifications"]) > 0
    care_mgr_recipient = SPECIALIST_RECIPIENT["care_management"][0]
    assert any(n["recipient_role"] == care_mgr_recipient
               for n in final["notifications"])


def test_reject_loops_back_without_executing_then_approve_completes():
    g, out = _run(_state(human_review=True), "rev-reject")
    again = resume_review({"status": "rejected", "comment": "reconsider"},
                          "rev-reject", g)
    assert "__interrupt__" in again               # re-paused after a revision
    assert not again.get("action_log")            # still nothing executed
    final = resume_review({"status": "approved"}, "rev-reject", g)
    assert "__interrupt__" not in final
    assert len(final["action_log"]) > 0


def test_rejection_comments_accumulate_into_review_history():
    """Each rejection comment is appended to review_history (with its round) so
    the agent can look back over every objection, not just the latest."""
    g, _ = _run(_state(human_review=True), "rev-hist")
    resume_review({"status": "rejected", "comment": "too aggressive"}, "rev-hist", g)
    again = resume_review({"status": "rejected", "comment": "add pharmacist review"},
                          "rev-hist", g)
    history = again["review_history"]
    comments = [h["comment"] for h in history if h["status"] == "rejected"]
    assert comments == ["too aggressive", "add pharmacist review"]   # full history
    # the gate also shows the prior rejections back to the clinician
    payload = again["__interrupt__"][0].value
    assert [r["comment"] for r in payload["prior_rejections"]] == comments


def test_modify_swaps_in_clinician_edited_actions():
    g, out = _run(_state(human_review=True), "rev-modify")
    edited = [{"role": "scheduling", "tool": "schedule_followup",
               "args": {"patient_id": "rev-p1", "days": 2,
                        "provider_type": "primary_care", "reason": "clinician override"},
               "reason": "clinician override"}]
    final = resume_review({"status": "modified", "actions": edited}, "rev-modify", g)
    assert "__interrupt__" not in final
    assert [a["tool"] for a in final["action_log"]] == ["schedule_followup"]
    assert final["final_plan"]["clinician_review"] == "modified"


# --- unit-level: decision normalization + notification fan-out --------------

def test_apply_review_decision_normalizes_statuses():
    assert reasoning.apply_review_decision({}, {"status": "approved"})[
        "review_decision"]["status"] == "approved"
    rej = reasoning.apply_review_decision({"replan_count": 0},
                                          {"status": "rejected", "comment": "no"})
    assert rej["review_decision"]["status"] == "rejected"
    assert "replan_feedback" in rej               # feedback drives the next round
    assert "no" in rej["replan_feedback"]
    assert rej["review_history"][0]["comment"] == "no"   # recorded for look-back


def test_needs_review_rule():
    assert reasoning.needs_review({"risk_band": "high"}) is True
    assert reasoning.needs_review({"risk_band": "medium"}) is True
    assert reasoning.needs_review({"risk_band": "low"}) is False


def test_notify_emails_one_recipient_per_specialist():
    pid = "rev-notify"
    store.clear(pid)
    state = {"patient_id": pid, "risk_band": "high", "action_log": [
        {"specialist": "care_management", "tool": "assign_care_manager",
         "summary": "Care manager assigned (urgent)"},
        {"specialist": "scheduling", "tool": "schedule_followup",
         "summary": "Follow-up with primary_care in 3 days"},
    ]}
    out = reasoning.notify(state)
    roles = {n["recipient_role"] for n in out["notifications"]}
    assert roles == {SPECIALIST_RECIPIENT["care_management"][0],
                     SPECIALIST_RECIPIENT["scheduling"][0]}
    logged = [a for a in store.get_actions(pid) if a["action_type"] == "notify_recipient"]
    assert len(logged) == 2
    assert logged[0]["fhir_resource"]["resourceType"] == "Communication"
    store.clear(pid)
