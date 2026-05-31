"""Reasoning helpers used by the graph nodes.

Each function has two implementations behind one interface:
  - real (LLMHandle.offline is False): genuine LLM calls -- structured output for
    routing/finalize, native tool-calling loop for specialists.
  - offline: deterministic rules over the SHAP drivers, so the orchestration runs
    with no API key. Both paths invoke the SAME real tools.
"""
from __future__ import annotations

from src.agent import prompts
from src.agent.llm import LLMHandle
from src.agent.tools import TOOLS_BY_NAME, TOOLS_BY_SPECIALIST

# Keyword groups used by the offline router/specialists to read driver names.
_MED_KW = ("insulin", "num_medications", "a1c", "metformin", "glipizide",
           "glyburide", "glimepiride", "pioglitazone", "rosiglitazone",
           "medication", "change", "diabetesmed", "max_glu", "nateglinide",
           "repaglinide", "acarbose", "miglitol", "glipizide")
_UTIL_KW = ("number_inpatient", "number_emergency", "number_outpatient",
            "discharge_disposition", "admission", "time_in_hospital")
_EDU_KW = ("diag_1_group_diabetes", "diag_2_group_diabetes", "diag_3_group_diabetes",
           "a1c_measured", "max_glu_measured", "diabetesmed", "num_lab")


def _driver_text(state) -> str:
    lines = []
    for d in state.get("shap_drivers", []):
        lines.append(f"- {d['feature']} ({d['direction']} risk, "
                     f"shap {d['contribution']:+.3f})")
    return "\n".join(lines)


def _days_for_band(band: str) -> int:
    return {"high": 3, "medium": 7, "low": 14}.get(band, 7)


# --------------------------------------------------------------------------- #
# Routing (supervisor)
# --------------------------------------------------------------------------- #

def route(handle: LLMHandle, state) -> dict:
    if not handle.offline:
        from langchain_core.messages import HumanMessage, SystemMessage
        human = (f"Risk: {state['risk_score']:.2f} (band {state['risk_band']}).\n"
                 f"Top drivers:\n{_driver_text(state)}")
        decision = (handle.model
                    .with_structured_output(prompts.RoutingDecision)
                    .invoke([SystemMessage(prompts.SUPERVISOR_PROMPT),
                             HumanMessage(human)]))
        specialists = [s for s in decision.specialists
                       if s in prompts.SPECIALIST_NAMES]
        return {"specialists": specialists or ["scheduling"],
                "rationale": decision.rationale}

    # Offline: driver-conditioned rules.
    raw = " ".join(d["raw_feature"].lower() for d in state.get("shap_drivers", []))
    chosen = []
    if any(k in raw for k in _MED_KW):
        chosen.append("medication")
    if any(k in raw for k in _UTIL_KW) or state["risk_band"] in ("high", "medium"):
        chosen.append("scheduling")
    if any(k in raw for k in _EDU_KW):
        chosen.append("education")
    if state["risk_band"] == "high":
        chosen.append("care_management")
    chosen = list(dict.fromkeys(chosen)) or ["scheduling"]
    return {"specialists": chosen,
            "rationale": "Routed by matching top risk drivers to specialist scope "
                         "(offline rule-based reasoning)."}


# --------------------------------------------------------------------------- #
# Specialist execution
# --------------------------------------------------------------------------- #

def _invoke_tool(name: str, args: dict, specialist: str, action_log: list) -> dict:
    result = TOOLS_BY_NAME[name].invoke(args)
    action_log.append({
        "specialist": specialist, "tool": name,
        "summary": result.get("summary", name),
        "action_id": result.get("action_id"),
        "fhir": result.get("fhir"),
    })
    return result


def run_specialist(handle: LLMHandle, role: str, state) -> dict:
    pid = state["patient_id"]
    action_log: list = []

    if not handle.offline:
        from langchain_core.messages import (AIMessage, HumanMessage,
                                             SystemMessage, ToolMessage)
        tools = TOOLS_BY_SPECIALIST[role]
        model = handle.model.bind_tools(tools)
        msgs = [
            SystemMessage(prompts.SPECIALIST_PROMPTS[role]),
            HumanMessage(prompts.SPECIALIST_INSTRUCTION.format(
                risk_score=state["risk_score"], risk_band=state["risk_band"],
                drivers=_driver_text(state)) + f"\nPatient id: {pid}"),
        ]
        for _ in range(5):  # bounded ReAct loop
            ai: AIMessage = model.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls:
                break
            for call in ai.tool_calls:
                args = dict(call["args"])
                args.setdefault("patient_id", pid)
                res = _invoke_tool(call["name"], args, role, action_log)
                msgs.append(ToolMessage(content=str(res), tool_call_id=call["id"]))
        summary = msgs[-1].content if isinstance(msgs[-1].content, str) else ""
        return {"summary": summary, "actions": action_log}

    # Offline: deterministic, driver-justified actions per role.
    band = state["risk_band"]
    top = state["shap_drivers"][0]["feature"] if state.get("shap_drivers") else "risk profile"
    if role == "medication":
        _invoke_tool("get_patient_context", {"patient_id": pid}, role, action_log)
        _invoke_tool("schedule_followup", {"patient_id": pid, "days": _days_for_band(band),
                     "provider_type": "pharmacist",
                     "reason": f"Medication complexity (driver: {top})"}, role, action_log)
        _invoke_tool("send_reminder", {"patient_id": pid, "channel": "sms",
                     "topic": "medication_adherence",
                     "reason": f"Support adherence given {top}"}, role, action_log)
        summary = f"Pharmacist review + adherence reminder, driven by {top}."
    elif role == "scheduling":
        _invoke_tool("schedule_followup", {"patient_id": pid, "days": _days_for_band(band),
                     "provider_type": "primary_care",
                     "reason": f"Timely follow-up given {top}"}, role, action_log)
        summary = f"Booked primary-care follow-up in {_days_for_band(band)} days ({top})."
    elif role == "education":
        _invoke_tool("order_education_material", {"patient_id": pid,
                     "topic": "glucose_monitoring",
                     "reason": f"Self-management support ({top})"}, role, action_log)
        summary = f"Sent self-management education, driven by {top}."
    else:  # care_management
        ctx = _invoke_tool("get_patient_context", {"patient_id": pid}, role, action_log)
        urgency = "urgent" if (band == "high" or ctx.get("adherence_flag") == "poor") else "routine"
        _invoke_tool("assign_care_manager", {"patient_id": pid, "urgency": urgency,
                     "reason": f"High-risk/complex case (driver: {top})"}, role, action_log)
        summary = f"Assigned care manager ({urgency}); top driver {top}."
    return {"summary": summary, "actions": action_log}


# --------------------------------------------------------------------------- #
# Final care plan
# --------------------------------------------------------------------------- #

def compose(handle: LLMHandle, state) -> dict:
    findings = state.get("specialist_findings", {})
    band = state["risk_band"]
    needs_review = band in ("high", "medium")

    if not handle.offline:
        from langchain_core.messages import HumanMessage, SystemMessage
        detail = "\n".join(f"- {k}: {v.get('summary','')}" for k, v in findings.items())
        human = (f"Risk {state['risk_score']:.2f} ({band}).\nDrivers:\n"
                 f"{_driver_text(state)}\nSpecialist actions:\n{detail}")
        plan = (handle.model.with_structured_output(prompts.CarePlan)
                .invoke([SystemMessage(prompts.FINALIZE_PROMPT), HumanMessage(human)]))
        return {"summary": plan.summary, "risk_band": plan.risk_band or band,
                "requires_clinician_review": plan.requires_clinician_review}

    # Offline summary.
    parts = [f"{k}: {v.get('summary','')}" for k, v in findings.items()]
    summary = (f"Risk {state['risk_score']:.2f} ({band}). "
               f"Coordinated plan — " + " ".join(parts))
    return {"summary": summary, "risk_band": band,
            "requires_clinician_review": needs_review}
