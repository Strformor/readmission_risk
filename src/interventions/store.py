"""Intervention audit log.

Every action an agent takes is recorded here as a FHIR-shaped resource. Real
hospital integrations (Twilio, a FHIR scheduling server, a care-management
queue) would replace these writes, but the shape stays the same so the swap is
mechanical. The SQLite log doubles as the action trail shown in the demo.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "interventions.sqlite"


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


def log_action(patient_id: str, action_type: str, fhir_resource: dict,
               specialist: str | None = None) -> int:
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
    con = _connect()
    if patient_id is None:
        con.execute("DELETE FROM actions")
    else:
        con.execute("DELETE FROM actions WHERE patient_id = ?", (str(patient_id),))
    con.commit()
    con.close()
