"""Real-LLM code-path test (no API key needed).

All other tests run the deterministic offline path. This one drives the
`offline=False` branches -- `with_structured_output(...)`, `bind_tools(...)`,
and capturing `ai.tool_calls` as proposals -- with a MOCK chat model, so the
LLM glue can't silently regress. It does NOT exercise a live API (that needs a
key); it verifies our wiring around the model.
"""
from langchain_core.messages import AIMessage

from src.agent import prompts
from src.agent.graph import build_graph
from src.agent.llm import LLMHandle

_ARGS = {
    "schedule_followup": {"days": 7, "provider_type": "primary_care", "reason": "mock"},
    "send_reminder": {"channel": "sms", "topic": "medication_adherence", "reason": "mock"},
    "assign_care_manager": {"urgency": "urgent", "reason": "mock"},
    "order_education_material": {"topic": "glucose_monitoring", "reason": "mock"},
}


class _Structured:
    def __init__(self, schema): self.schema = schema

    def invoke(self, _messages):
        if self.schema is prompts.RoutingDecision:
            return prompts.RoutingDecision(specialists=["medication", "scheduling"],
                                           rationale="mock rationale")
        if self.schema is prompts.CarePlan:
            return prompts.CarePlan(summary="mock care plan summary", risk_band="",
                                    requires_clinician_review=True)
        raise AssertionError(f"unexpected schema {self.schema}")


class _Bound:
    def __init__(self, tools): self.tools = tools

    def invoke(self, _messages):
        for t in self.tools:
            if t.name in _ARGS:
                return AIMessage(content="mock reasoning",
                                 tool_calls=[{"name": t.name, "args": dict(_ARGS[t.name]),
                                              "id": "c1"}])
        return AIMessage(content="none", tool_calls=[])


class _TwoStepBound:
    """Mimics a real model that FIRST calls the read-only context tool and only
    proposes a real action on the next turn, after seeing the context result.
    Exercises the tool-calling loop in `propose()`."""
    def __init__(self, tools):
        self.tools = tools
        self.turn = 0

    def invoke(self, messages):
        self.turn += 1
        names = {t.name for t in self.tools}
        if self.turn == 1 and "get_patient_context" in names:
            return AIMessage(content="Let me check the chart first.",
                             tool_calls=[{"name": "get_patient_context",
                                          "args": {"patient_id": "p1"}, "id": "ctx1"}])
        for t in self.tools:                       # later turn: propose an action
            if t.name in _ARGS:
                return AIMessage(content="Proposing an action.",
                                 tool_calls=[{"name": t.name, "args": dict(_ARGS[t.name]),
                                              "id": "a1"}])
        return AIMessage(content="none", tool_calls=[])


class _NoRouteStructured(_Structured):
    """Router returns ZERO specialists -- the legitimate low-risk case (no
    risk-increasing drivers). Exercises the empty-fan-out path."""
    def invoke(self, _messages):
        if self.schema is prompts.RoutingDecision:
            return prompts.RoutingDecision(specialists=[],
                                           rationale="No intervention needed; low risk.")
        return super().invoke(_messages)


class FakeChatModel:
    def with_structured_output(self, schema): return _Structured(schema)
    def bind_tools(self, tools): return _Bound(tools)


class NoRouteChatModel(FakeChatModel):
    def with_structured_output(self, schema): return _NoRouteStructured(schema)


class TwoStepChatModel(FakeChatModel):
    """Same as FakeChatModel but its specialists insist on reading the chart
    before proposing -- so a single-shot capture would record zero actions."""
    def bind_tools(self, tools): return _TwoStepBound(tools)


def _run_real_path_with(model):
    handle = LLMHandle(offline=False, model=model, model_name="mock:fake")
    g = build_graph(handle)
    state = {
        "patient_id": "p1", "risk_score": 0.8, "risk_band": "high",
        "shap_drivers": [{"feature": "insulin Up", "raw_feature": "insulin_Up",
                          "direction": "increases", "contribution": 0.3}],
        "patient_context": {}, "budget": {"max_total_actions": 3, "max_replans": 2},
        "specialist_findings": {}, "selected_actions": [], "dropped_actions": [],
        "priority_specialists": [], "replan_count": 0, "action_log": [], "messages": [],
    }
    return g.invoke(state, config={"configurable": {"thread_id": "mock"}})


def test_specialist_loops_past_context_call_to_propose_actions():
    """A model whose first move is the read-only context tool must still end up
    proposing real actions -- the loop feeds the context back and re-invokes,
    instead of stopping after the context call (which yielded empty plans live)."""
    out = _run_real_path_with(TwoStepChatModel())
    assert out["selected_actions"], "loop should reach real action proposals"
    assert out["action_log"], "and those actions should execute"


def test_empty_routing_still_produces_a_final_plan():
    """A low-risk patient the supervisor routes to NO specialists must still run
    arbitrate->finalize and set `final_plan` (else /coordinate 500s with
    KeyError: 'final_plan'). The plan is valid but empty: 0 actions, no review.
    Uses a genuinely low-risk state with no risk-increasing drivers, so the
    critique finds no issues and does not replan specialists back in."""
    handle = LLMHandle(offline=False, model=NoRouteChatModel(), model_name="mock:fake")
    g = build_graph(handle)
    state = {
        "patient_id": "p0", "risk_score": 0.02, "risk_band": "low",
        "shap_drivers": [], "patient_context": {},
        "budget": {"max_total_actions": 3, "max_replans": 2},
        "specialist_findings": {}, "selected_actions": [], "dropped_actions": [],
        "priority_specialists": [], "replan_count": 0, "action_log": [], "messages": [],
    }
    out = g.invoke(state, config={"configurable": {"thread_id": "mock-noroute"}})
    assert out["active_specialists"] == []
    assert out["final_plan"]                       # finalize ran
    assert out["selected_actions"] == []           # nothing to do
    assert out["action_log"] == []                 # nothing executed


def _run_real_path():
    handle = LLMHandle(offline=False, model=FakeChatModel(), model_name="mock:fake")
    g = build_graph(handle)
    state = {
        "patient_id": "p1", "risk_score": 0.8, "risk_band": "high",
        "shap_drivers": [{"feature": "insulin Up", "raw_feature": "insulin_Up",
                          "direction": "increases", "contribution": 0.3}],
        "patient_context": {}, "budget": {"max_total_actions": 3, "max_replans": 2},
        "specialist_findings": {}, "selected_actions": [], "dropped_actions": [],
        "priority_specialists": [], "replan_count": 0, "action_log": [], "messages": [],
    }
    return g.invoke(state, config={"configurable": {"thread_id": "mock"}})


def test_structured_output_routing_and_plan_are_wired():
    out = _run_real_path()
    assert out["active_specialists"]                       # RoutingDecision consumed
    assert out["final_plan"]["summary"] == "mock care plan summary"  # CarePlan consumed
    assert out["final_plan"]["requires_clinician_review"] is True


def test_tool_calls_are_captured_then_executed():
    out = _run_real_path()
    # Proposals (from ai.tool_calls) survive arbitration and get executed.
    assert out["selected_actions"]
    assert len(out["action_log"]) == len(out["selected_actions"])
    assert all("tool" in a and "specialist" in a for a in out["action_log"])
