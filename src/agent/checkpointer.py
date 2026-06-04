"""Checkpointer selection for the orchestration graph.

LangGraph persists per-thread state through a checkpointer, which is what makes
the human-in-the-loop review gate's pause (`interrupt`) and later resume work.
Locally / in tests we use the in-process `MemorySaver` (no setup, no deps). In a
deployed setting we want that state to survive process restarts and free-tier
cold starts, so when `DATABASE_URL` is set we back the graph with a Postgres
checkpointer (Supabase). The selection is fully env-gated and fail-safe: any
problem initialising Postgres logs a warning and falls back to MemorySaver, so a
misconfigured database can never take the demo down.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def make_checkpointer():
    """Return a Postgres checkpointer when `DATABASE_URL` is set, else None
    (callers treat None as 'use the default MemorySaver'). Never raises."""
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return None
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        # autocommit + prepare_threshold=0 are required to run through Supabase's
        # connection pooler (Supavisor), which doesn't support session-pinned
        # prepared statements. Keep the pool small for a single web instance.
        pool = ConnectionPool(
            conninfo=dsn,
            max_size=4,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        saver = PostgresSaver(pool)
        saver.setup()  # idempotent: creates the checkpoint tables if absent
        log.info("Using Postgres checkpointer (durable pause/resume).")
        return saver
    except Exception as exc:  # noqa: BLE001 -- never let DB issues break boot
        log.warning("Postgres checkpointer unavailable (%s); "
                    "falling back to in-process MemorySaver.", exc)
        return None
