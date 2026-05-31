"""Shared state for the multi-agent orchestration graph.

Reducers let specialist nodes run in parallel (via the Send API) and merge
their results without clobbering each other:
  - specialist_findings: dicts merged key-by-key
  - action_log / messages: lists concatenated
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

    specialist_findings: Annotated[dict, _merge_dicts]
    action_log: Annotated[list, operator.add]
    messages: Annotated[list, operator.add]

    final_plan: dict
