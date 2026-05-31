"""Multi-agent orchestration graph (supervisor + specialists) in LangGraph.

    START -> supervisor --(Send, fan-out)--> [medication]
                                             [scheduling ]  --> finalize -> END
                                             [education  ]
                                             [care_mgmt  ]

The supervisor routes on the patient's SHAP drivers; chosen specialist agents
run (in parallel via the Send API), each calling its own tools; finalize
composes the justified care plan. A risk-band guardrail forces care-manager
escalation for high-risk patients (human-in-the-loop).
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agent import reasoning
from src.agent.llm import LLMHandle, load_llm
from src.agent.state import CareState


def _band(score: float) -> str:
    if score >= 0.5:
        return "high"
    if score >= 0.2:
        return "medium"
    return "low"


def build_graph(handle: LLMHandle | None = None):
    handle = handle or load_llm()

    def supervisor(state: CareState) -> dict:
        decision = reasoning.route(handle, state)
        specialists = list(decision["specialists"])
        # Guardrail: high risk must involve a human care manager.
        if state["risk_band"] == "high" and "care_management" not in specialists:
            specialists.append("care_management")
        return {"active_specialists": specialists,
                "routing_rationale": decision["rationale"],
                "messages": [f"supervisor -> {specialists}: {decision['rationale']}"]}

    def fan_out(state: CareState):
        return [Send(f"{name}_agent", state) for name in state["active_specialists"]]

    def make_specialist(role: str):
        def _node(state: CareState) -> dict:
            finding = reasoning.run_specialist(handle, role, state)
            return {
                "specialist_findings": {role: finding},
                "action_log": finding["actions"],
                "messages": [f"{role}: {finding['summary']}"],
            }
        return _node

    def finalize(state: CareState) -> dict:
        plan = reasoning.compose(handle, state)
        return {"final_plan": plan, "messages": ["finalize -> care plan composed"]}

    g = StateGraph(CareState)
    g.add_node("supervisor", supervisor)
    for name in ["medication", "scheduling", "education", "care_management"]:
        g.add_node(f"{name}_agent", make_specialist(name))
    g.add_node("finalize", finalize)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", fan_out,
                            [f"{n}_agent" for n in
                             ["medication", "scheduling", "education", "care_management"]])
    for name in ["medication", "scheduling", "education", "care_management"]:
        g.add_edge(f"{name}_agent", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=MemorySaver())


def run_for_encounter(encounter_df, handle: LLMHandle | None = None,
                      thread_id: str = "demo", explainer=None, graph=None) -> dict:
    """Score an encounter, explain it, then run the orchestration. Returns the
    full final state (plan, routing, findings, action log). Pass a shared
    `explainer`/`graph` (e.g. from a long-lived API process) to avoid rebuilding
    the SHAP explainer and recompiling the graph on every request."""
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
        "specialist_findings": {},
        "action_log": [],
        "messages": [],
    }
    graph = graph or build_graph(handle)
    return graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})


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
    print("\nAction log:")
    for a in state["action_log"]:
        print(f"  [{a['specialist']}] {a['tool']}: {a['summary']}")
    print(f"\nFinal care plan:\n  {state['final_plan']['summary']}")
    print(f"  requires clinician review: {state['final_plan']['requires_clinician_review']}")
