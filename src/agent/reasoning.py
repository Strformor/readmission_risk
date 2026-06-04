"""Reasoning helpers used by the graph nodes.

The orchestration is PROPOSE -> ARBITRATE -> CRITIQUE -> (replan?) -> EXECUTE:

  - Specialists *propose* interventions (no side effects). Real LLM: native
    tool-calling, but the intended calls are captured as proposals, not run.
    Offline: deterministic, driver-justified proposals.
  - The supervisor *arbitrates* deterministically: it dedupes conflicting
    proposals, ranks by clinical value, and enforces an action budget. This is
    a transparent, auditable policy on purpose -- the LLM reasons and proposes;
    the allocation a clinician must trust is plain code.
  - A *critique* checks the surviving plan against clinical sufficiency rules.
    If it falls short and the replan budget allows, control loops back to the
    supervisor with the missing specialists prioritised (force-kept next round).
  - Only once the plan is sufficient (or the replan budget is spent) are the
    selected proposals *executed* -- the tools fire exactly once.

Both LLM and offline paths produce the same proposal shape and invoke the SAME
real tools, so the graph runs end-to-end with no API key.
"""
from __future__ import annotations

import json

from src.agent import prompts
from src.agent.llm import LLMHandle
from src.agent.tools import (SPECIALIST_RECIPIENT, TOOLS_BY_NAME,
                             TOOLS_BY_SPECIALIST, get_patient_context)

# Keyword groups used by the offline router/specialists to read driver names.
_MED_KW = ("insulin", "num_medications", "a1c", "metformin", "glipizide",
           "glyburide", "glimepiride", "pioglitazone", "rosiglitazone",
           "medication", "change", "diabetesmed", "max_glu", "nateglinide",
           "repaglinide", "acarbose", "miglitol")
_UTIL_KW = ("number_inpatient", "number_emergency", "number_outpatient",
            "discharge_disposition", "admission", "time_in_hospital")
_EDU_KW = ("diag_1_group_diabetes", "diag_2_group_diabetes", "diag_3_group_diabetes",
           "a1c_measured", "max_glu_measured", "diabetesmed", "num_lab")

# Defaults if the caller does not supply a budget.
DEFAULT_BUDGET = {"max_total_actions": 3, "max_replans": 2}


def _driver_text(state) -> str:
    lines = []
    for d in state.get("shap_drivers", []):
        lines.append(f"- {d['feature']} ({d['direction']} risk, "
                     f"shap {d['contribution']:+.3f})")
    return "\n".join(lines)


def _days_for_band(band: str) -> int:
    return {"high": 3, "medium": 7, "low": 14}.get(band, 7)


def _driver_value(state, keywords, default: float = 0.05) -> float:
    """Clinical 'value' of acting on a role's drivers = the largest absolute SHAP
    contribution among drivers whose raw_feature matches the role's keywords.
    Used by arbitration to rank competing proposals under a budget."""
    best = 0.0
    for d in state.get("shap_drivers", []):
        raw = d.get("raw_feature", "").lower()
        if any(k in raw for k in keywords):
            best = max(best, abs(d.get("contribution", 0.0)))
    return best or default


# --------------------------------------------------------------------------- #
# Routing (supervisor)
# --------------------------------------------------------------------------- #

def route(handle: LLMHandle, state) -> dict:
    if not handle.offline:
        from langchain_core.messages import HumanMessage, SystemMessage
        human = (f"Risk: {state['risk_score']:.2f} (band {state['risk_band']}).\n"
                 f"Top drivers:\n{_driver_text(state)}")
        if state.get("replan_feedback"):
            human += f"\n\nReplan feedback from last round:\n{state['replan_feedback']}"
        hist = _clinician_history_text(state)
        if hist:
            human += f"\n\n{hist}\nRe-route to address what the clinician objected to."
        decision = (handle.model
                    .with_structured_output(prompts.RoutingDecision)
                    .invoke([SystemMessage(prompts.SUPERVISOR_PROMPT),
                             HumanMessage(human)]))
        specialists = [s for s in decision.specialists
                       if s in prompts.SPECIALIST_NAMES]
        rationale = decision.rationale
    else:
        # Offline: driver-conditioned rules (NO automatic care_management add --
        # the critique loop is what escalates high-risk patients, so the replan
        # actually has work to do).
        raw = " ".join(d["raw_feature"].lower() for d in state.get("shap_drivers", []))
        chosen = []
        if any(k in raw for k in _MED_KW):
            chosen.append("medication")
        if any(k in raw for k in _UTIL_KW) or state["risk_band"] in ("high", "medium"):
            chosen.append("scheduling")
        if any(k in raw for k in _EDU_KW):
            chosen.append("education")
        specialists = chosen or ["scheduling"]
        rationale = ("Routed by matching top risk drivers to specialist scope "
                     "(offline rule-based reasoning).")

    # Fold in any specialists the previous critique demanded.
    for s in state.get("priority_specialists", []):
        if s not in specialists:
            specialists.append(s)
    specialists = list(dict.fromkeys(specialists))
    return {"specialists": specialists, "rationale": rationale}


# --------------------------------------------------------------------------- #
# Specialist proposals (no side effects)
# --------------------------------------------------------------------------- #

def _proposal(role, tool, args, reason, value, conflict_key) -> dict:
    return {"role": role, "tool": tool, "args": args, "reason": reason,
            "value": round(float(value), 4), "conflict_key": conflict_key}


def propose(handle: LLMHandle, role: str, state) -> dict:
    pid = state["patient_id"]
    band = state["risk_band"]
    top = state["shap_drivers"][0]["feature"] if state.get("shap_drivers") else "risk profile"

    if not handle.offline:
        # Real LLM: run a short tool-calling loop. A well-behaved model often
        # FIRST calls the read-only `get_patient_context` tool to gather info,
        # and only proposes real actions on a later turn once it sees the result.
        # So we execute that read-only call, feed the result back, and re-invoke
        # until the model proposes action tools (or we hit the turn cap). Billable
        # action tools are captured as PROPOSALS, never executed here -- the
        # supervisor arbitrates them first.
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        tools = TOOLS_BY_SPECIALIST[role]
        model = handle.model.bind_tools(tools)
        instruction = (prompts.SPECIALIST_INSTRUCTION.format(
            risk_score=state["risk_score"], risk_band=state["risk_band"],
            drivers=_driver_text(state)) + f"\nPatient id: {pid}")
        if state.get("replan_feedback"):
            instruction += f"\n\nSupervisor feedback: {state['replan_feedback']}"
        hist = _clinician_history_text(state)
        if hist:
            instruction += (f"\n\n{hist}\nAdjust your proposals to address these "
                            "objections.")
        messages = [SystemMessage(prompts.SPECIALIST_PROMPTS[role]),
                    HumanMessage(instruction)]

        proposals: list = []
        last_text = ""
        MAX_TURNS = 3
        for _ in range(MAX_TURNS):
            ai = model.invoke(messages)
            messages.append(ai)
            if isinstance(ai.content, str) and ai.content:
                last_text = ai.content
            calls = getattr(ai, "tool_calls", []) or []
            if not calls:
                break  # the model is done talking; no (more) tool calls

            action_calls = [c for c in calls if c["name"] != "get_patient_context"]
            context_calls = [c for c in calls if c["name"] == "get_patient_context"]

            for call in action_calls:  # capture as proposals (do NOT execute)
                args = dict(call["args"])
                args.setdefault("patient_id", pid)
                proposals.append(_proposal(
                    role, call["name"], args, args.get("reason", ""),
                    _role_value(role, state), _conflict_key(call["name"], args)))

            if action_calls:
                break  # the model has proposed; arbitration runs next

            # Only a read-only context request: actually run it (no side effects),
            # answer every tool call, and loop so the model can now propose.
            for call in context_calls:
                ctx_args = dict(call["args"])
                ctx_args.setdefault("patient_id", pid)
                result = get_patient_context.invoke(ctx_args)
                messages.append(ToolMessage(content=json.dumps(result, default=str),
                                            tool_call_id=call["id"]))

        summary = last_text or f"{role} proposed {len(proposals)} action(s)."
        return {"summary": summary, "proposals": proposals}

    # Offline: deterministic, driver-justified proposals.
    val = _role_value(role, state)
    days = _days_for_band(band)
    proposals = []
    if role == "medication":
        proposals.append(_proposal(role, "schedule_followup",
            {"patient_id": pid, "days": days, "provider_type": "pharmacist",
             "reason": f"Medication complexity (driver: {top})"},
            f"Medication complexity (driver: {top})", val, "followup:pharmacist"))
        proposals.append(_proposal(role, "send_reminder",
            {"patient_id": pid, "channel": "sms", "topic": "medication_adherence",
             "reason": f"Support adherence given {top}"},
            f"Support adherence given {top}", val * 0.6, "reminder:medication_adherence"))
        summary = f"Proposes pharmacist follow-up + adherence reminder ({top})."
    elif role == "scheduling":
        proposals.append(_proposal(role, "schedule_followup",
            {"patient_id": pid, "days": days, "provider_type": "primary_care",
             "reason": f"Timely follow-up given {top}"},
            f"Timely follow-up given {top}", val, "followup:primary_care"))
        summary = f"Proposes primary-care follow-up in {days} days ({top})."
    elif role == "education":
        proposals.append(_proposal(role, "order_education_material",
            {"patient_id": pid, "topic": "glucose_monitoring",
             "reason": f"Self-management support ({top})"},
            f"Self-management support ({top})", val, "education:glucose_monitoring"))
        summary = f"Proposes self-management education ({top})."
    else:  # care_management
        ctx = get_patient_context.invoke({"patient_id": pid})  # read-only context
        urgency = "urgent" if (band == "high" or ctx.get("adherence_flag") == "poor") else "routine"
        proposals.append(_proposal(role, "assign_care_manager",
            {"patient_id": pid, "urgency": urgency,
             "reason": f"High-risk/complex case (driver: {top})"},
            f"High-risk/complex case (driver: {top})", val, "care_manager"))
        summary = f"Proposes care-manager assignment ({urgency}); driver {top}."
    return {"summary": summary, "proposals": proposals}


def _role_value(role: str, state) -> float:
    if role == "medication":
        return _driver_value(state, _MED_KW)
    if role == "scheduling":
        return _driver_value(state, _UTIL_KW)
    if role == "education":
        return _driver_value(state, _EDU_KW)
    # care_management is escalation: floor it above the others so the budget
    # keeps it when a clinician must be in the loop.
    base = max((abs(d.get("contribution", 0.0)) for d in state.get("shap_drivers", [])),
               default=0.1)
    return base + 1.0


def _conflict_key(tool_name: str, args: dict) -> str:
    if tool_name == "schedule_followup":
        return f"followup:{args.get('provider_type', 'any')}"
    if tool_name == "send_reminder":
        return f"reminder:{args.get('topic', 'any')}"
    if tool_name == "assign_care_manager":
        return "care_manager"
    if tool_name == "order_education_material":
        return f"education:{args.get('topic', 'any')}"
    return tool_name


# --------------------------------------------------------------------------- #
# Arbitration (deterministic supervisor policy, #1)
# --------------------------------------------------------------------------- #

def arbitrate(state) -> dict:
    """Reconcile all specialist proposals under the action budget. Pure policy:
    1) dedupe conflicting proposals (same conflict_key) -> keep highest value,
       tiebreak shorter follow-up window; 2) force-keep proposals from
       specialists the last critique prioritised; 3) fill the remaining budget
       by value; 4) record everything dropped, with a reason."""
    budget = state.get("budget") or DEFAULT_BUDGET
    cap = int(budget.get("max_total_actions", DEFAULT_BUDGET["max_total_actions"]))
    priority = set(state.get("priority_specialists", []))

    proposals = []
    # Carry forward actions kept in a previous replan round. Each supervisor
    # round regenerates proposals from scratch, so without this a good
    # intermediate plan is discarded if a later round's specialist happens to
    # propose fewer actions (seen live under Kimi's temperature=1). Carried
    # actions are proposal-shaped and dedupe by conflict_key below, so nothing
    # is executed twice.
    proposals.extend(state.get("selected_actions", []))
    for finding in state.get("specialist_findings", {}).values():
        proposals.extend(finding.get("proposals", []))

    dropped: list = []

    # 1) Dedupe by conflict_key -> keep higher value (tiebreak shorter window).
    best_by_key: dict = {}
    for p in proposals:
        key = p["conflict_key"]
        cur = best_by_key.get(key)
        if cur is None:
            best_by_key[key] = p
            continue
        if (p["value"], -p["args"].get("days", 0)) > (cur["value"], -cur["args"].get("days", 0)):
            winner, loser, reason = p, cur, f"superseded by higher-value {p['role']} proposal for '{key}'"
        else:
            winner, loser, reason = cur, p, f"conflicts with kept {cur['role']} proposal for '{key}'"
        best_by_key[key] = winner
        # A carried-forward action regenerated identically this round is the
        # SAME action, not a dropped proposal -- don't log it as one.
        if loser["tool"] == winner["tool"] and loser.get("args") == winner.get("args"):
            continue
        dropped.append({**loser, "drop_reason": reason})
    deduped = list(best_by_key.values())

    # 2) Force-keep prioritised specialists; rank the rest by value.
    forced = [p for p in deduped if p["role"] in priority]
    rest = sorted((p for p in deduped if p["role"] not in priority),
                  key=lambda p: p["value"], reverse=True)

    selected = list(forced)
    for p in rest:
        if len(selected) < cap:
            selected.append(p)
        else:
            dropped.append({**p, "drop_reason":
                            f"over budget (max_total_actions={cap})"})

    # Stable, value-desc order for display.
    selected.sort(key=lambda p: p["value"], reverse=True)
    return {"selected_actions": selected, "dropped_actions": dropped}


# --------------------------------------------------------------------------- #
# Critique (sufficiency check that drives replanning, #3)
# --------------------------------------------------------------------------- #

def critique(state) -> dict:
    """Check the arbitrated plan against clinical sufficiency rules. If it falls
    short, name the missing specialists so the next round can prioritise them."""
    band = state["risk_band"]
    selected = state.get("selected_actions", [])
    tools_present = {p["tool"] for p in selected}
    roles_present = {p["role"] for p in selected}
    has_followup = "schedule_followup" in tools_present
    has_care_mgr = "assign_care_manager" in tools_present

    issues: list = []
    need: list = []

    if band == "high":
        if not has_care_mgr:
            issues.append("high-risk patient has no care-manager escalation")
            need.append("care_management")
        if not has_followup:
            issues.append("high-risk patient has no scheduled follow-up")
            need.append("scheduling")
    elif band == "medium":
        if not has_followup:
            issues.append("medium-risk patient has no scheduled follow-up")
            need.append("scheduling")

    raw = " ".join(d.get("raw_feature", "").lower() for d in state.get("shap_drivers", []))
    if any(k in raw for k in _MED_KW) and "medication" not in roles_present:
        issues.append("medication driver present but no medication action")
        need.append("medication")

    replan_count = int(state.get("replan_count", 0))
    max_replans = int((state.get("budget") or DEFAULT_BUDGET).get(
        "max_replans", DEFAULT_BUDGET["max_replans"]))
    can_replan = bool(issues) and replan_count < max_replans

    out = {"critique": {"sufficient": not issues, "issues": issues,
                        "replan_count": replan_count}}
    if can_replan:
        out["priority_specialists"] = list(dict.fromkeys(
            state.get("priority_specialists", []) + need))
        out["replan_feedback"] = ("Plan insufficient: " + "; ".join(issues)
                                  + ". Re-route to add: " + ", ".join(dict.fromkeys(need)) + ".")
        out["replan_count"] = replan_count + 1
    return out


def needs_replan(state) -> bool:
    c = state.get("critique", {})
    if c.get("sufficient", True):
        return False
    max_replans = int((state.get("budget") or DEFAULT_BUDGET).get(
        "max_replans", DEFAULT_BUDGET["max_replans"]))
    return int(c.get("replan_count", 0)) < max_replans


# --------------------------------------------------------------------------- #
# Execution (fire the surviving tools exactly once)
# --------------------------------------------------------------------------- #

def execute(state) -> dict:
    action_log: list = []
    for p in state.get("selected_actions", []):
        result = TOOLS_BY_NAME[p["tool"]].invoke(p["args"])
        action_log.append({
            "specialist": p["role"], "tool": p["tool"],
            "summary": result.get("summary", p["tool"]),
            "action_id": result.get("action_id"),
            "fhir": result.get("fhir"),
        })
    return {"action_log": action_log}


# --------------------------------------------------------------------------- #
# Human-in-the-loop review gate
# --------------------------------------------------------------------------- #

def needs_review(state) -> bool:
    """Whether a human must sign off before actions fire. Same rule the final
    plan uses for `requires_clinician_review`: high- or medium-risk patients."""
    return state.get("risk_band") in ("high", "medium")


def _clinician_history_text(state) -> str:
    """The running list of clinician rejection comments, oldest first, so an
    agent can infer what the clinician keeps objecting to across replans."""
    notes = [h for h in state.get("review_history", [])
             if h.get("status") == "rejected" and h.get("comment")]
    if not notes:
        return ""
    lines = [f"- round {h.get('round', '?')}: {h['comment']}" for h in notes]
    return "Prior clinician rejections (oldest first):\n" + "\n".join(lines)


def review_payload(state) -> dict:
    """The proposed plan surfaced to the clinician when the gate pauses, plus any
    earlier rejection comments for context."""
    return {
        "type": "clinician_review_required",
        "patient_id": state.get("patient_id"),
        "risk_score": state.get("risk_score"),
        "risk_band": state.get("risk_band"),
        "proposed_actions": [
            {"role": p["role"], "tool": p["tool"], "reason": p.get("reason", ""),
             "args": p.get("args", {})}
            for p in state.get("selected_actions", [])
        ],
        "prior_rejections": [
            {"round": h.get("round"), "comment": h.get("comment")}
            for h in state.get("review_history", []) if h.get("status") == "rejected"
        ],
        "instructions": ("Resume with {'status': 'approved' | 'rejected' | "
                         "'modified', 'comment': str (why, for the agent to learn "
                         "from on reject), 'actions': [proposal, ...] (only when "
                         "modified)}."),
    }


def _coerce_proposal(a: dict) -> dict:
    """Normalize a clinician-edited action into the internal proposal shape."""
    tool = a.get("tool")
    args = dict(a.get("args", {}))
    return _proposal(a.get("role", "care_management"), tool, args,
                     a.get("reason", args.get("reason", "")),
                     float(a.get("value", 0.5)), _conflict_key(tool, args))


def apply_review_decision(state, raw) -> dict:
    """Turn a clinician's resume value into state updates + a routing signal.
      - approved          -> proceed to execute
      - modified(actions) -> swap in the edited actions, then execute
      - rejected          -> loop back to the supervisor with the feedback
    """
    raw = raw or {}
    status = str(raw.get("status", "approved")).lower()
    # The clinician's free-text reason; accept either key from the UI.
    feedback = raw.get("comment") or raw.get("feedback") or ""
    if status in ("reject", "rejected"):
        fb = "Clinician rejected the proposed plan."
        if feedback:
            fb += f" Reason: {feedback}"
        round_no = int(state.get("replan_count", 0))
        entry = {"round": round_no, "status": "rejected", "comment": feedback,
                 "rejected_actions": [{"role": p["role"], "tool": p["tool"]}
                                      for p in state.get("selected_actions", [])]}
        return {"review_decision": {"status": "rejected", "feedback": feedback},
                "replan_feedback": fb + " Revise the plan accordingly.",
                "review_history": [entry]}
    if status in ("modify", "modified") and raw.get("actions"):
        edited = [_coerce_proposal(a) for a in raw["actions"]]
        return {"review_decision": {"status": "modified", "feedback": feedback,
                                    "actions": edited},
                "selected_actions": edited}
    return {"review_decision": {"status": "approved", "feedback": feedback}}


# --------------------------------------------------------------------------- #
# Recipient notifications (post-approval hand-off)
# --------------------------------------------------------------------------- #

def notify(state) -> dict:
    """After execution, email each responsible recipient (case manager,
    pharmacist, ...) about the action(s) now assigned to them. One email per
    recipient, citing their actions. Mocked + logged like every other tool."""
    pid = state["patient_id"]
    band = state.get("risk_band", "")
    by_recipient: dict = {}
    for a in state.get("action_log", []):
        recip = SPECIALIST_RECIPIENT.get(a.get("specialist"))
        if recip:
            by_recipient.setdefault(recip, []).append(a)

    tool = TOOLS_BY_NAME["notify_recipient"]
    notifications: list = []
    for (recipient_role, contact), actions in by_recipient.items():
        lines = "; ".join(a.get("summary", a["tool"]) for a in actions)
        subject = f"Action required: patient {pid} ({band}-risk readmission)"
        body = (f"An approved care plan assigns you the following for patient "
                f"{pid}: {lines}. Please action per protocol.")
        res = tool.invoke({"patient_id": pid, "recipient_role": recipient_role,
                           "recipient_contact": contact, "subject": subject,
                           "body": body})
        notifications.append({"recipient_role": recipient_role, "contact": contact,
                              "subject": subject, "body": body,
                              "action_id": res.get("action_id"),
                              "actions": [a["tool"] for a in actions]})
    return {"notifications": notifications}


# --------------------------------------------------------------------------- #
# Final care plan
# --------------------------------------------------------------------------- #

def compose(handle: LLMHandle, state) -> dict:
    band = state["risk_band"]
    needs_review = band in ("high", "medium")
    selected = state.get("selected_actions", [])
    dropped = state.get("dropped_actions", [])
    crit = state.get("critique", {})

    if not handle.offline:
        from langchain_core.messages import HumanMessage, SystemMessage
        detail = "\n".join(f"- [{p['role']}] {p['tool']}: {p['reason']} "
                           f"(value {p['value']})" for p in selected)
        extra = ""
        if dropped:
            extra += "\nDropped under budget/conflict:\n" + "\n".join(
                f"- [{p['role']}] {p['tool']}: {p['drop_reason']}" for p in dropped)
        if state.get("replan_count"):
            extra += f"\nPlan was revised {state['replan_count']} time(s) by the critique loop."
        human = (f"Risk {state['risk_score']:.2f} ({band}).\nDrivers:\n"
                 f"{_driver_text(state)}\nSelected actions:\n{detail}{extra}")
        plan = (handle.model.with_structured_output(prompts.CarePlan)
                .invoke([SystemMessage(prompts.FINALIZE_PROMPT), HumanMessage(human)]))
        out = {"summary": plan.summary, "risk_band": plan.risk_band or band,
               "requires_clinician_review": plan.requires_clinician_review}
    else:
        parts = [f"{p['role']}:{p['tool']}" for p in selected]
        summary = (f"Risk {state['risk_score']:.2f} ({band}). "
                   f"Coordinated plan ({len(selected)} action(s)): " + ", ".join(parts) + ".")
        if dropped:
            summary += f" {len(dropped)} proposal(s) dropped under budget/conflict."
        if state.get("replan_count"):
            summary += f" Revised {state['replan_count']}x by critique loop."
        out = {"summary": summary, "risk_band": band,
               "requires_clinician_review": needs_review}

    out["sufficient"] = crit.get("sufficient", True)
    # Reflect the human-in-the-loop gate: if a clinician actually approved at the
    # review step, the review has happened (not merely "required").
    decision = state.get("review_decision") or {}
    out["clinician_review"] = decision.get("status", "not_required")
    return out
