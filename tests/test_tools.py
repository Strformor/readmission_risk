"""Tool tests: FHIR-shaped output + audit logging."""
from src.agent import tools
from src.interventions import store

PID = "test-patient-1"


def setup_function():
    store.clear(PID)


def test_schedule_followup_logs_fhir_appointment():
    res = tools.schedule_followup.invoke(
        {"patient_id": PID, "days": 7, "provider_type": "primary_care",
         "reason": "prior inpatient visits"})
    assert res["fhir"]["resourceType"] == "Appointment"
    logged = store.get_actions(PID)
    assert len(logged) == 1
    assert logged[0]["action_type"] == "schedule_followup"


def test_assign_care_manager_records_urgency():
    res = tools.assign_care_manager.invoke(
        {"patient_id": PID, "reason": "high risk", "urgency": "urgent"})
    assert res["fhir"]["resourceType"] == "Task"
    assert res["fhir"]["priority"] == "urgent"


def test_get_patient_context_is_deterministic():
    a = tools.get_patient_context.invoke({"patient_id": PID})
    b = tools.get_patient_context.invoke({"patient_id": PID})
    assert a == b  # deterministic per patient -> demos repeat


def test_notify_recipient_logs_fhir_communication():
    res = tools.notify_recipient.invoke(
        {"patient_id": PID, "recipient_role": "case_manager",
         "recipient_contact": "casemgmt@hospital.example",
         "subject": "Action required", "body": "Please coordinate care."})
    assert res["fhir"]["resourceType"] == "Communication"
    assert res["fhir"]["recipient"][0]["telecom"][0]["value"] == "casemgmt@hospital.example"
    logged = store.get_actions(PID)
    assert logged[-1]["action_type"] == "notify_recipient"
