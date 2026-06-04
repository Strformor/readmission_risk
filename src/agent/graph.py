"""Multi-agent orchestration graph (supervisor + specialists) in LangGraph.

    START -> supervisor --(Send, fan-out)--> [medication ]
                                             [scheduling ]
                                             [education  ]  --> arbitrate -> critique
                                             [care_mgmt  ]                      |
                                                                               | insufficient
                          +----------------------------------------------------+ & budget left
                          v                                                     |
                      supervisor  (replan, prioritising the missing specialists)| sufficient /
                          ^                                                     v  budget spent
                          | reject                                  review (clinician gate)
                          +-------------------------------------------+  approve / modify
                                                          execute -> notify -> finalize -> END

What makes this real orchestration (not an if/else):
  - specialists PROPOSE interventions; they do not act on their own;
  - the supervisor ARBITRATES under an action budget -- competing proposals are
    deduped and ranked, the rest are dropped with a reason (transparent policy);
  - a CRITIQUE checks the plan for clinical sufficiency and can loop back for a
    bounded REPLAN, prioritising the specialists the plan was missing;
  - a human-in-the-loop REVIEW gate (opt-in) pauses before any action fires and
    surfaces the proposed plan to a clinician (LangGraph interrupt); approve /
    modify proceeds to execute, reject loops back to the supervisor with the
    clinician's comment (accumulated in `review_history` and fed into the next
    round's prompts so the agents infer from every objection) -- a real
    external-actor feedback loop, not a flag;
  - only the surviving, APPROVED actions are EXECUTED, exactly once, after which
    each responsible recipient (case manager, pharmacist, ...) is NOTIFIED.
The high-risk human-in-the-loop guardrail is enforced by the critique loop
(escalation is added because the plan is judged insufficient without it), not by
a hardcoded branch -- so the loop demonstrably does work.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from src.agent import reasoning
from src.agent.llm import LLMHandle, load_llm
from src.agent.state import CareState

SPECIALISTS = ["medication", "scheduling", "education", "care_management"]


def _band(score: float) -> str:
    if score >= 0.5:
        return "high"
    if score >= 0.2:
        return "medium"
    return "low"


def build_graph(handle: LLMHandle | None = None, checkpointer=None):
    handle = handle or load_llm()

    def supervisor(state: CareState) -> dict:
        decision = reasoning.route(handle, state)
        specialists = list(decision["specialists"])
        round_no = int(state.get("replan_count", 0))
        tag = "supervisor" if round_no == 0 else f"supervisor (replan {round_no})"
        return {"active_specialists": specialists,
                "routing_rationale": decision["rationale"],
                "messages": [f"{tag} -> {specialists}: {decision['rationale']}"]}

    def fan_out(state: CareState):
        specialists = state["active_specialists"]
        # A low-risk patient with no risk-increasing drivers can legitimately
        # warrant zero specialists (the real LLM router returns an empty list).
        # With no Sends the graph would dead-end before finalize and never set
        # `final_plan`; route straight to arbitrate so it still produces a valid
        # (empty) "no action needed" plan and finishes cleanly.
        if not specialists:
            return "arbitrate"
        return [Send(f"{name}_agent", state) for name in specialists]

    def make_specialist(role: str):
        def _node(state: CareState) -> dict:
            finding = reasoning.propose(handle, role, state)
            return {
                "specialist_findings": {role: finding},
                "messages": [f"{role} proposes: {finding['summary']}"],
            }
        return _node

    def arbitrate(state: CareState) -> dict:
        out = reasoning.arbitrate(state)
        kept = ", ".join(f"{p['role']}:{p['tool']}" for p in out["selected_actions"]) or "none"
        msg = f"arbitrate -> kept [{kept}]; dropped {len(out['dropped_actions'])}"
        return {**out, "messages": [msg]}

    def critique(state: CareState) -> dict:
        out = reasoning.critique(state)
        c = out["critique"]
        if c["sufficient"]:
            msg = "critique -> plan sufficient"
        elif "replan_feedback" in out:
            msg = f"critique -> insufficient, replanning: {'; '.join(c['issues'])}"
        else:
            msg = f"critique -> insufficient but replan budget spent: {'; '.join(c['issues'])}"
        return {**out, "messages": [msg]}

    def review(state: CareState) -> dict:
        # Human-in-the-loop gate. Only pauses when the caller opted in AND the
        # plan warrants a clinician sign-off; otherwise it passes straight
        # through, so the offline path / tests run end-to-end unchanged.
        if not state.get("human_review") or not reasoning.needs_review(state):
            return {"review_decision": {"status": "auto_approved"},
                    "messages": ["review -> auto-approved (no human gate)"]}
        raw = interrupt(reasoning.review_payload(state))  # pauses; resumes here
        out = reasoning.apply_review_decision(state, raw)
        status = out["review_decision"]["status"]
        return {**out, "messages": [f"review -> clinician {status}"]}

    def after_review(state: CareState) -> str:
        if state.get("review_decision", {}).get("status") == "rejected":
            return "supervisor"  # loop back for another round with the feedback
        return "execute"

    def execute(state: CareState) -> dict:
        out = reasoning.execute(state)
        return {**out, "messages": [f"execute -> {len(out['action_log'])} action(s) logged"]}

    def notify(state: CareState) -> dict:
        out = reasoning.notify(state)
        return {**out, "messages":
                [f"notify -> {len(out['notifications'])} recipient(s) alerted"]}

    def finalize(state: CareState) -> dict:
        plan = reasoning.compose(handle, state)
        return {"final_plan": plan, "messages": ["finalize -> care plan composed"]}

    g = StateGraph(CareState)
    g.add_node("supervisor", supervisor)
    for name in SPECIALISTS:
        g.add_node(f"{name}_agent", make_specialist(name))
    g.add_node("arbitrate", arbitrate)
    g.add_node("critique", critique)
    g.add_node("review", review)
    g.add_node("execute", execute)
    g.add_node("notify", notify)
    g.add_node("finalize", finalize)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", fan_out,
                            [f"{n}_agent" for n in SPECIALISTS] + ["arbitrate"])
    for name in SPECIALISTS:
        g.add_edge(f"{name}_agent", "arbitrate")
    g.add_edge("arbitrate", "critique")
    g.add_conditional_edges("critique", lambda s:
                            "supervisor" if reasoning.needs_replan(s) else "review",
                            ["supervisor", "review"])
    g.add_conditional_edges("review", after_review, ["supervisor", "execute"])
    g.add_edge("execute", "notify")
    g.add_edge("notify", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer or MemorySaver())


def run_for_encounter(encounter_df, handle: LLMHandle | None = None,
                      thread_id: str = "demo", explainer=None, graph=None,
                      budget: dict | None = None, human_review: bool = False) -> dict:
    """Score an encounter, explain it, then run the orchestration. Returns the
    full final state (plan, routing, selected/dropped actions, critique, action
    log). Pass a shared `explainer`/`graph` (e.g. from a long-lived API process)
    to avoid rebuilding the SHAP explainer and recompiling the graph each call.
    `budget` overrides the default {max_total_actions, max_replans}.
    With `human_review=True`, a high/medium-risk plan PAUSES at the review gate
    (interrupt) for clinician sign-off; the returned state then carries
    `__interrupt__` and the run is resumed with `resume_review`."""
    from src.model.explain import RiskExplainer

    handle = handle or load_llm()
    explainer = explainer or RiskExplainer()
    risk = explainer.risk(encounter_df)
    drivers = [d for d in explainer.top_drivers(encounter_df)
               if d["direction"] == "increases"]
    pid = str(encounter_df.iloc[0]["patient_nbr"])

    initial: CareState = {
        "patient_id": pid,
        "patient_context": {"age": str(encounter_df.iloc[0].get("age", "")),
                            "time_in_hospital": int(encounter_df.iloc[0]["time_in_hospital"])},
        "risk_score": risk,
        "risk_band": _band(risk),
        "shap_drivers": drivers,
        "budget": budget or reasoning.DEFAULT_BUDGET,
        "specialist_findings": {},
        "selected_actions": [],
        "dropped_actions": [],
        "priority_specialists": [],
        "replan_count": 0,
        "human_review": human_review,
        "review_history": [],
        "action_log": [],
        "notifications": [],
        "messages": [],
    }
    graph = graph or build_graph(handle)
    return graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})


def resume_review(decision: dict, thread_id: str, graph) -> dict:
    """Resume a graph paused at the human-in-the-loop review gate. `decision` is
    the clinician's response ({'status': 'approved'|'rejected'|'modified', ...});
    returns the next state (final, or paused again on another review)."""
    from langgraph.types import Command
    return graph.invoke(Command(resume=decision),
                        config={"configurable": {"thread_id": thread_id}})


if __name__ == "__main__":
    import duckdb

    from src.agent.llm import load_llm
    from src.model.explain import ROOT

    handle = load_llm()
    print(f"LLM mode: {'OFFLINE (rule-based)' if handle.offline else handle.model_name}\n")

    con = duckdb.connect(str(ROOT / "data" / "diabetes.duckdb"), read_only=True)
    row = con.execute(
        "SELECT * FROM encounters WHERE number_inpatient >= 2 LIMIT 1"
    ).df()
    con.close()

    state = run_for_encounter(row, handle, thread_id="cli-demo")
    print(f"Patient {state['patient_id']} | risk {state['risk_score']:.3f} "
          f"({state['risk_band']})")
    print(f"Routing: {state['active_specialists']}")
    print(f"  rationale: {state['routing_rationale']}\n")
    print("Trace:")
    for m in state["messages"]:
        print(f"  • {m}")
    print("\nSelected actions (after arbitration):")
    for a in state["selected_actions"]:
        print(f"  [{a['role']}] {a['tool']} (value {a['value']}): {a['reason']}")
    if state.get("dropped_actions"):
        print("\nDropped (budget / conflict):")
        for a in state["dropped_actions"]:
            print(f"  [{a['role']}] {a['tool']}: {a['drop_reason']}")
    print(f"\nCritique: {state['critique']}")
    print("\nAction log (executed):")
    for a in state["action_log"]:
        print(f"  [{a['specialist']}] {a['tool']}: {a['summary']}")
    print(f"\nFinal care plan:\n  {state['final_plan']['summary']}")
    print(f"  requires clinician review: {state['final_plan']['requires_clinician_review']}")
