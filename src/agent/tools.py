"""Intervention tools the specialist agents can call.

Defined once as LangChain tools so the SAME objects are bound to a real LLM
(native tool-calling) and invoked directly on the offline path. Each tool
returns a FHIR-shaped resource and records it to the audit log. The bodies are
mocked (no real Twilio/FHIR server) but the contract is realistic.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from langchain_core.tools import tool

from src.interventions import store


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@tool
def get_patient_context(patient_id: str) -> dict:
    """Fetch additional context for a patient: prior utilization, current
    medication burden, and appointment-adherence history. Call this before
    deciding on interventions when you need more than the discharge summary."""
    # Simulated adherence history, deterministic per patient so demos repeat.
    seed = sum(ord(c) for c in str(patient_id))
    missed = seed % 3  # 0, 1, or 2 missed prior appointments
    return {
        "patient_id": str(patient_id),
        "missed_prior_appointments": missed,
        "adherence_flag": "poor" if missed >= 2 else "ok",
        "note": "Adherence history is simulated for the prototype.",
    }


@tool
def schedule_followup(patient_id: str, days: int, provider_type: str,
                      reason: str) -> dict:
    """Book a follow-up appointment `days` after discharge with a provider
    (e.g. 'primary_care', 'endocrinology', 'pharmacist'). Use a shorter window
    for higher-risk patients. `reason` should cite the risk driver."""
    when = (datetime.now(timezone.utc) + timedelta(days=int(days))).isoformat()
    resource = {
        "resourceType": "Appointment",
        "status": "booked",
        "start": when,
        "participant": [{"actor": {"reference": f"Patient/{patient_id}"}},
                        {"actor": {"display": provider_type}}],
        "reasonCode": [{"text": reason}],
        "created": _now(),
    }
    aid = store.log_action(patient_id, "schedule_followup", resource)
    return {"action_id": aid, "summary": f"Follow-up with {provider_type} in {days} days",
            "fhir": resource}


@tool
def send_reminder(patient_id: str, channel: str, topic: str, reason: str) -> dict:
    """Send a patient reminder via `channel` ('sms', 'email', 'app') about
    `topic` (e.g. 'medication_adherence', 'appointment'). `reason` cites the driver."""
    resource = {
        "resourceType": "Communication",
        "status": "completed",
        "medium": [{"text": channel}],
        "subject": {"reference": f"Patient/{patient_id}"},
        "topic": {"text": topic},
        "reasonCode": [{"text": reason}],
        "sent": _now(),
    }
    aid = store.log_action(patient_id, "send_reminder", resource)
    return {"action_id": aid, "summary": f"{channel} reminder about {topic}",
            "fhir": resource}


@tool
def assign_care_manager(patient_id: str, reason: str, urgency: str = "routine") -> dict:
    """Create a task assigning a human care manager to coordinate care.
    Use for high-risk or complex patients. `urgency` is 'routine' or 'urgent'.
    This is the human-in-the-loop escalation; the agent proposes, a clinician acts."""
    resource = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "order",
        "priority": urgency,
        "for": {"reference": f"Patient/{patient_id}"},
        "description": "Assign care manager for post-discharge coordination",
        "reasonCode": [{"text": reason}],
        "authoredOn": _now(),
    }
    aid = store.log_action(patient_id, "assign_care_manager", resource)
    return {"action_id": aid, "summary": f"Care manager assigned ({urgency})",
            "fhir": resource}


@tool
def order_education_material(patient_id: str, topic: str, reason: str) -> dict:
    """Send patient-education material on `topic` (e.g. 'insulin_use',
    'diet', 'glucose_monitoring'). `reason` cites the relevant driver."""
    resource = {
        "resourceType": "CommunicationRequest",
        "status": "active",
        "subject": {"reference": f"Patient/{patient_id}"},
        "category": [{"text": "patient-education"}],
        "payload": [{"contentString": f"Education material: {topic}"}],
        "reasonCode": [{"text": reason}],
        "authoredOn": _now(),
    }
    aid = store.log_action(patient_id, "order_education_material", resource)
    return {"action_id": aid, "summary": f"Education material on {topic}",
            "fhir": resource}


@tool
def notify_recipient(patient_id: str, recipient_role: str, recipient_contact: str,
                     subject: str, body: str) -> dict:
    """Alert a clinical recipient (e.g. 'case_manager', 'pharmacist') by email
    that an action has been assigned to them for a patient. Use after a care
    plan is approved so the responsible human knows to act. Mocked (no real mail
    server) but FHIR-shaped and logged to the audit trail."""
    resource = {
        "resourceType": "Communication",
        "status": "completed",
        "category": [{"text": "notification"}],
        "medium": [{"text": "email"}],
        "about": [{"reference": f"Patient/{patient_id}"}],
        "recipient": [{"display": recipient_role,
                       "telecom": [{"system": "email", "value": recipient_contact}]}],
        "payload": [{"contentString": subject}, {"contentString": body}],
        "sent": _now(),
    }
    aid = store.log_action(patient_id, "notify_recipient", resource,
                           specialist=recipient_role)
    return {"action_id": aid,
            "summary": f"Emailed {recipient_role} <{recipient_contact}>: {subject}",
            "fhir": resource}


# Which recipient each specialist's actions are handed off to, and where to
# reach them. Mocked contacts; a real deployment would resolve these from a
# provider directory. The notification feature uses this to address its emails.
SPECIALIST_RECIPIENT = {
    "medication": ("pharmacist", "pharmacy@hospital.example"),
    "scheduling": ("scheduling_coordinator", "scheduling@hospital.example"),
    "education": ("patient_educator", "education@hospital.example"),
    "care_management": ("case_manager", "casemgmt@hospital.example"),
}


# Grouped by the specialist that owns them.
TOOLS_BY_SPECIALIST = {
    "medication": [get_patient_context, send_reminder, schedule_followup],
    "scheduling": [get_patient_context, schedule_followup],
    "education": [order_education_material, send_reminder],
    "care_management": [get_patient_context, assign_care_manager],
}

ALL_TOOLS = [get_patient_context, schedule_followup, send_reminder,
             assign_care_manager, order_education_material, notify_recipient]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
