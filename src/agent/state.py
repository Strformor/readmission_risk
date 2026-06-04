"""Shared state for the multi-agent orchestration graph.

Reducers let specialist nodes run in parallel (via the Send API) and merge
their results without clobbering each other:
  - specialist_findings: dicts merged key-by-key (each specialist owns its key,
    so a re-run on a replan round overwrites that specialist's own proposals)
  - action_log / messages: lists concatenated

Fields WITHOUT a reducer are last-write-wins. The arbitration / critique nodes
rely on that: selected_actions, dropped_actions and critique are recomputed
fresh each round, not accumulated.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


def _merge_dicts(a: dict, b: dict) -> dict:
    out = dict(a)
    out.update(b)
    return out


class CareState(TypedDict, total=False):
    patient_id: str
    patient_context: dict          # discharge summary fields shown to the LLM
    risk_score: float
    risk_band: str                 # "high" | "medium" | "low"
    shap_drivers: list[dict]       # [{feature, direction, contribution}, ...]

    active_specialists: list[str]  # set by the supervisor (routing decision)
    routing_rationale: str

    # Specialists PROPOSE here (no side effects). Each value:
    #   {"summary": str, "proposals": [proposal, ...]}
    specialist_findings: Annotated[dict, _merge_dicts]

    # --- budget + arbitration (#1) -------------------------------------------
    budget: dict                   # {"max_total_actions": int, "max_replans": int}
    selected_actions: list         # proposals that survived arbitration (this round)
    dropped_actions: list          # [{**proposal, "drop_reason": str}, ...]

    # --- critique + replanning (#3) ------------------------------------------
    critique: dict                 # {"sufficient": bool, "issues": [str, ...]}
    replan_count: int
    priority_specialists: list[str]  # force-kept by arbitration on the next round
    replan_feedback: str

    # --- human-in-the-loop review gate ---------------------------------------
    # When the caller opts in (`human_review=True`) and the plan needs review,
    # the graph PAUSES before executing and surfaces the proposed actions to a
    # clinician (interrupt). The clinician's answer lands in `review_decision`:
    #   {"status": "approved"|"rejected"|"modified"|"auto_approved",
    #    "feedback": str, "actions": [proposal, ...]?}
    # A rejection routes back to the supervisor for another round; an approval
    # (or modification) proceeds to execute. Default (absent/False) = no pause,
    # so the offline path and tests run end-to-end unchanged.
    human_review: bool
    review_decision: dict
    # Accumulated clinician rejection comments (one entry per rejection, with the
    # round and the actions that were rejected). Reducer-appended so the FULL
    # history persists across replans -- the agents read it back to infer what
    # the clinician objected to, not just the latest note.
    review_history: Annotated[list, operator.add]

    # Executed actions (written once, after the plan is deemed sufficient).
    action_log: Annotated[list, operator.add]
    # Recipient alerts sent after execution (case manager, pharmacist, ...).
    notifications: Annotated[list, operator.add]
    messages: Annotated[list, operator.add]

    final_plan: dict
