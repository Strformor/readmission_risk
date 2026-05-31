"""LLM loader with a provider-swappable real model and an offline fallback.

Real path  : set LLM_PROVIDER + model + the provider API key in the env, and the
             agents reason with a genuine tool-calling LLM (default Claude).
Offline    : with no key, `load_llm()` returns a handle with offline=True and the
             graph falls back to deterministic, rule-based reasoning so it still
             runs end-to-end (useful for tests, CI, and key-free demos).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "anthropic:claude-sonnet-4-20250514")


@dataclass
class LLMHandle:
    offline: bool
    model: Optional[object] = None
    model_name: Optional[str] = None


def _has_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY"))


def load_llm() -> LLMHandle:
    """Return a ready-to-use LLM handle, or an offline handle if no key is set."""
    if os.environ.get("AGENT_FORCE_OFFLINE") == "1" or not _has_key():
        return LLMHandle(offline=True)
    try:
        from langchain.chat_models import init_chat_model
        model = init_chat_model(DEFAULT_MODEL, temperature=0)
        return LLMHandle(offline=False, model=model, model_name=DEFAULT_MODEL)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[llm] falling back to offline mode: {exc}")
        return LLMHandle(offline=True)
