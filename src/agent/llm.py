"""LLM loader with a provider-swappable real model and an offline fallback.

Real path  : set the provider API key in the env and the agents reason with a
             genuine tool-calling LLM. Three providers are recognised:
               - ANTHROPIC_API_KEY -> Claude (default model)
               - OPENAI_API_KEY    -> OpenAI
               - KIMI_API_KEY      -> Kimi / Moonshot, via its OpenAI-compatible
                                      endpoint (ChatOpenAI + a Moonshot base_url)
Offline    : with no key, `load_llm()` returns a handle with offline=True and the
             graph falls back to deterministic, rule-based reasoning so it still
             runs end-to-end (useful for tests, CI, and key-free demos).

A local `.env` is loaded on import (without overriding anything already exported)
so a plain `uvicorn`/CLI run sees the same keys Docker Compose would.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

try:  # load .env for local runs; never overrides already-exported vars
    from dotenv import load_dotenv
    load_dotenv(override=False)
except Exception:  # pragma: no cover - dotenv optional
    pass

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "anthropic:claude-sonnet-4-20250514")
# Kimi / Moonshot is OpenAI-API-compatible: same wire protocol, different base URL.
KIMI_BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.moonshot.ai/v1")
# Default to moonshot-v1-8k: deterministic (temperature=0) and reliable at
# tool-calling, which makes the agentic demo reproducible. The flagship
# `kimi-k2.6` reasoning model also works but is non-deterministic (it only
# accepts temperature=1 and sometimes skips tool calls), so it's opt-in.
KIMI_MODEL = os.environ.get("KIMI_MODEL", "moonshot-v1-8k")
# kimi-k2.* reasoning models only accept temperature=1; everything else runs at 0.
_DEFAULT_KIMI_TEMP = "1" if KIMI_MODEL.startswith("kimi-k2") else "0"
KIMI_TEMPERATURE = float(os.environ.get("KIMI_TEMPERATURE", _DEFAULT_KIMI_TEMP))


@dataclass
class LLMHandle:
    offline: bool
    model: Optional[object] = None
    model_name: Optional[str] = None


def _has_key() -> bool:
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("KIMI_API_KEY")
    )


def load_llm() -> LLMHandle:
    """Return a ready-to-use LLM handle, or an offline handle if no key is set."""
    if os.environ.get("AGENT_FORCE_OFFLINE") == "1" or not _has_key():
        return LLMHandle(offline=True)
    try:
        kimi_key = os.environ.get("KIMI_API_KEY")
        # Prefer a first-class provider key if present; otherwise use Kimi.
        if kimi_key and not os.environ.get("ANTHROPIC_API_KEY") \
                and not os.environ.get("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            # Moonshot free tier caps the org at 20 RPM; a single orchestration
            # fans out several calls, so let the client back off + retry on 429
            # instead of surfacing a transient rate-limit as a hard error.
            model = ChatOpenAI(model=KIMI_MODEL, api_key=kimi_key,
                               base_url=KIMI_BASE_URL, temperature=KIMI_TEMPERATURE,
                               max_retries=5)
            return LLMHandle(offline=False, model=model, model_name=f"kimi:{KIMI_MODEL}")
        from langchain.chat_models import init_chat_model
        model = init_chat_model(DEFAULT_MODEL, temperature=0)
        return LLMHandle(offline=False, model=model, model_name=DEFAULT_MODEL)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[llm] falling back to offline mode: {exc}")
        return LLMHandle(offline=True)
