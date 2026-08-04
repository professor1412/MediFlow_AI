"""
discharge_ai/ehr_server/server.py
=================================

Mock EHR System - FastAPI REST API on port 8050 (spec Table 14).

The hospital EHR is simulated with the hard-coded records in mock_ehr/data.py
(rules.yaml declares `ehr_source: mock_ehr.data` as the source of truth).
The EHR Validation MCP Tool calls these endpoints to cross-check every
extracted discharge document.

Run:
    python -m discharge_ai.ehr_server.server
"""

import uvicorn
from fastapi import FastAPI, HTTPException

from discharge_ai.common.config import HOST_IP, PORT_MOCK_EHR
from mock_ehr.data import (
    ALLERGIES,
    CARE_PLANS,
    GUIDELINES,
    LABS,
    MED_ORDERS,
    PATIENTS,
)

app = FastAPI(
    title="Mock EHR System",
    description="Patient demographics, medication orders, allergies, labs and "
                "care plans of St. Marian Regional Medical Center.",
    version="1.0.0",
)


@app.get("/")
async def root() -> dict:
    """Small landing page so you can check the server is alive."""
    return {
        "service": "Mock EHR System",
        "patients": len(PATIENTS),
        "endpoints": [
            "/patients", "/patients/{patient_id}", "/allergies/{patient_id}",
            "/medications/{patient_id}", "/labs/{patient_id}",
            "/care-plans/{patient_id}", "/guidelines/{icd10}",
            "/ehr/{patient_id}",
        ],
    }


def _must_exist(patient_id: str) -> None:
    """Raises a clean 404 instead of a KeyError when the patient is unknown."""
    if patient_id not in PATIENTS:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not in EHR")


@app.get("/patients")
async def list_patients() -> list[dict]:
    """All patient demographic records."""
    return list(PATIENTS.values())


@app.get("/patients/{patient_id}")
async def get_patient(patient_id: str) -> dict:
    """Demographics of one patient."""
    _must_exist(patient_id)
    return PATIENTS[patient_id]


@app.get("/allergies/{patient_id}")
async def get_allergies(patient_id: str) -> dict:
    """Allergy registry - used by the allergy_contradiction_check rule."""
    _must_exist(patient_id)
    return {"patient_id": patient_id, "allergies": ALLERGIES.get(patient_id, [])}


@app.get("/medications/{patient_id}")
async def get_medications(patient_id: str) -> dict:
    """Inpatient medication orders - used by the med_omission_check rule."""
    _must_exist(patient_id)
    return {"patient_id": patient_id, "medications": MED_ORDERS.get(patient_id, [])}


@app.get("/labs/{patient_id}")
async def get_labs(patient_id: str) -> dict:
    """Lab results - used by the lab_follow_up_mismatch_check rule."""
    _must_exist(patient_id)
    return {"patient_id": patient_id, "labs": LABS.get(patient_id, [])}


@app.get("/care-plans/{patient_id}")
async def get_care_plan(patient_id: str) -> dict:
    """Care plan - used by the follow_up_missing_check rule."""
    _must_exist(patient_id)
    return {"patient_id": patient_id, "care_plan": CARE_PLANS.get(patient_id, {})}


@app.get("/guidelines/{icd10}")
async def get_guideline(icd10: str) -> dict:
    """Clinical pathway for one ICD-10 code."""
    if icd10 not in GUIDELINES:
        raise HTTPException(status_code=404, detail=f"No guideline for {icd10}")
    return GUIDELINES[icd10]


@app.get("/ehr/{patient_id}")
async def get_full_record(patient_id: str) -> dict:
    """
    Everything the validation agent needs in a single call:
    demographics + allergies + medication orders + labs + care plan + guidelines.
    """
    _must_exist(patient_id)
    patient = PATIENTS[patient_id]
    guidelines = {code: GUIDELINES[code] for code in patient.get("primary_dx", [])
                  if code in GUIDELINES}
    return {
        "patient": patient,
        "allergies": ALLERGIES.get(patient_id, []),
        "medications": MED_ORDERS.get(patient_id, []),
        "labs": LABS.get(patient_id, []),
        "care_plan": CARE_PLANS.get(patient_id, {}),
        "guidelines": guidelines,
    }


def main():
    """Entry point for the direct execution server."""
    print(f"Mock EHR System starting on http://{HOST_IP}:{PORT_MOCK_EHR}")
    uvicorn.run(app, host=HOST_IP, port=PORT_MOCK_EHR)


if __name__ == "__main__":
    main()
