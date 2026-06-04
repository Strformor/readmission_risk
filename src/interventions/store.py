"""Intervention audit log.

Every action an agent takes is recorded here as a FHIR-shaped resource. The log
doubles as the action trail shown in the demo and the basis for the recipient
notifications.

Two interchangeable backends, selected by the `DATABASE_URL` env var:
  - unset  -> SQLite file (local dev / tests; zero setup),
  - set    -> Postgres (Supabase) so the trail survives restarts / cold starts.
Both expose the same three functions with identical shapes, so nothing else in
the codebase needs to know which is active. Real hospital integrations (Twilio,
a FHIR server, a care-management queue) would replace these writes; the shape
stays the same so the swap is mechanical.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "interventions.sqlite"

_DATABASE_URL = os.getenv("DATABASE_URL")
USE_PG = bool(_DATABASE_URL)

# --------------------------------------------------------------------------- #
# Postgres backend (Supabase) -- lazily initialised connection pool
# --------------------------------------------------------------------------- #
_pool = None


def _pg_pool():
    global _pool
    if _pool is None:
        from psycopg_pool import ConnectionPool
        _pool = ConnectionPool(
            conninfo=_DATABASE_URL,
            max_size=4,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        with _pool.connection() as con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS actions (
                       id BIGSERIAL PRIMARY KEY,
                       patient_id TEXT NOT NULL,
                       action_type TEXT NOT NULL,
                       specialist TEXT,
                       fhir_resource JSONB NOT NULL,
                       created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                   )"""
            )
    return _pool


# --------------------------------------------------------------------------- #
# SQLite backend (local / tests)
# --------------------------------------------------------------------------- #
def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.execute(
        """CREATE TABLE IF NOT EXISTS actions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               patient_id TEXT NOT NULL,
               action_type TEXT NOT NULL,
               specialist TEXT,
               fhir_resource TEXT NOT NULL,
               created_at TEXT NOT NULL
           )"""
    )
    return con


# --------------------------------------------------------------------------- #
# Public API (backend-agnostic)
# --------------------------------------------------------------------------- #
def log_action(patient_id: str, action_type: str, fhir_resource: dict,
               specialist: str | None = None) -> int:
    if USE_PG:
        from psycopg.types.json import Json
        with _pg_pool().connection() as con:
            row = con.execute(
                "INSERT INTO actions (patient_id, action_type, specialist, fhir_resource)"
                " VALUES (%s, %s, %s, %s) RETURNING id",
                (str(patient_id), action_type, specialist, Json(fhir_resource)),
            ).fetchone()
        return int(row[0])

    con = _connect()
    cur = con.execute(
        "INSERT INTO actions (patient_id, action_type, specialist, fhir_resource, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (str(patient_id), action_type, specialist, json.dumps(fhir_resource),
         datetime.now(timezone.utc).isoformat()),
    )
    con.commit()
    action_id = cur.lastrowid
    con.close()
    return action_id


def get_actions(patient_id: str) -> list[dict]:
    if USE_PG:
        with _pg_pool().connection() as con:
            rows = con.execute(
                "SELECT id, action_type, specialist, fhir_resource, created_at"
                " FROM actions WHERE patient_id = %s ORDER BY id",
                (str(patient_id),),
            ).fetchall()
        return [
            {"id": r[0], "action_type": r[1], "specialist": r[2],
             "fhir_resource": r[3],  # psycopg returns JSONB as a dict
             "created_at": r[4].isoformat() if hasattr(r[4], "isoformat") else r[4]}
            for r in rows
        ]

    con = _connect()
    rows = con.execute(
        "SELECT id, action_type, specialist, fhir_resource, created_at"
        " FROM actions WHERE patient_id = ? ORDER BY id",
        (str(patient_id),),
    ).fetchall()
    con.close()
    return [
        {"id": r[0], "action_type": r[1], "specialist": r[2],
         "fhir_resource": json.loads(r[3]), "created_at": r[4]}
        for r in rows
    ]


def clear(patient_id: str | None = None) -> None:
    if USE_PG:
        with _pg_pool().connection() as con:
            if patient_id is None:
                con.execute("DELETE FROM actions")
            else:
                con.execute("DELETE FROM actions WHERE patient_id = %s", (str(patient_id),))
        return

    con = _connect()
    if patient_id is None:
        con.execute("DELETE FROM actions")
    else:
        con.execute("DELETE FROM actions WHERE patient_id = ?", (str(patient_id),))
    con.commit()
    con.close()
