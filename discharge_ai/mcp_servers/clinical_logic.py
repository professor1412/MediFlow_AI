"""
discharge_ai/mcp_servers/clinical_logic.py
==========================================

Plain helper functions used by the MCP tools of the Primary Clinical Tools
Server. They contain the actual clinical rules (completeness, cross-validation
against the Mock EHR, risk scoring) so that the tool functions themselves stay
short and readable.

All thresholds and rule switches come from configs/rules.yaml - nothing is
hard-coded here.
"""

import json
import re

from discharge_ai.common.config import load_rules

RULES = load_rules()

# ---------------------------------------------------------------------------
# Language detection (English / Hindi / Spanish / German / Dutch / French)
# ---------------------------------------------------------------------------
LANGUAGE_HINTS = {
    "es": ["resumen de alta", "paciente", "médico", "alta aprobada", "medicamento",
           "diagnóstico", "fecha de ingreso"],
    "de": ["entlassung", "krankenhaus", "medikation", "arzt", "aufnahmedatum",
           "geschlecht", "anweisungen"],
    "nl": ["ontslag", "ziekenhuis", "geneesmiddel", "huisarts", "opnamedatum",
           "patiëntnummer", "geslacht"],
    "fr": ["hôpital", "sortie du patient", "médicaments", "ordonnance",
           "date d'admission"],
    "en": ["discharge summary", "patient name", "discharge diagnosis",
           "follow-up appointment", "discharge instructions"],
}


def detect_language(text: str) -> str:
    """
    Small keyword based language detector - returns an ISO code.
    Hindi is found by its Devanagari script, the others by counting keywords.
    """
    text = text or ""
    if any("ऀ" <= ch <= "ॿ" for ch in text):
        return "hi"

    lowered = text.lower()
    scores = {code: sum(1 for hint in hints if hint in lowered)
              for code, hints in LANGUAGE_HINTS.items()}
    best_language = max(scores, key=scores.get)
    return best_language if scores[best_language] > 0 else "en"


# ---------------------------------------------------------------------------
# Medical abbreviations (also exposed as resource://medical-abbreviations)
# ---------------------------------------------------------------------------
ABBREVIATIONS = {
    "BID": "twice daily",
    "TID": "three times daily",
    "QID": "four times daily",
    "QD": "once daily",
    "QHS": "at bedtime",
    "PRN": "as needed",
    "PO": "by mouth",
    "IV": "intravenous",
    "IM": "intramuscular",
    "SC": "subcutaneous",
    "NKDA": "no known drug allergies",
    "ADR": "adverse drug reaction",
    "T2DM": "type 2 diabetes mellitus",
    "HTN": "hypertension",
    "CHF": "congestive heart failure",
    "COPD": "chronic obstructive pulmonary disease",
    "MI": "myocardial infarction",
    "UTI": "urinary tract infection",
    "PCP": "primary care physician",
    "ED": "emergency department",
    "BP": "blood pressure",
    "BG": "blood glucose",
    "HbA1c": "average blood sugar over 3 months",
    "LDL": "bad cholesterol",
    "BNP": "heart failure blood marker",
    "eGFR": "kidney function",
}


def expand_abbreviations(text: str) -> str:
    """'1 tablet BID PO' -> '1 tablet twice daily by mouth'."""
    result = text or ""
    for short, long in ABBREVIATIONS.items():
        result = re.sub(rf"\b{re.escape(short)}\b", long, result)
    return result


# ---------------------------------------------------------------------------
# Structured field extraction from a raw discharge document
# ---------------------------------------------------------------------------
LABEL_TO_FIELD = {
    # --- English -----------------------------------------------------------
    "patient id": "patient_id",
    "patient name": "patient_name",
    "date of birth": "date_of_birth",
    "sex": "gender",
    "gender": "gender",
    "age": "age",
    "address": "address",
    "admission date": "admission_date",
    "discharge date": "discharge_date",
    "ward": "ward",
    "bed no.": "bed_no",
    "bed no": "bed_no",
    "attending physician": "doctors",
    "consulting doctors": "consulting_doctors",
    "discharge ok": "discharge_approved",
    "discharge approved": "discharge_approved",
    "language of record": "language_of_record",
    "hospital": "hospital_name",
    "hospital name": "hospital_name",
    "billing date": "billing_date",
    "invoice date": "billing_date",
    "total amount": "total_amount",
    "amount due": "total_amount",
    "payment status": "payment_status",
    "insurance guarantee letter": "insurance_guarantee_letter",
    "vendor name": "vendor_name",
    "lab name": "lab_name",
    "report date": "report_date",
    # --- Spanish -----------------------------------------------------------
    "id del paciente": "patient_id",
    "nombre": "patient_name",
    "fecha de nacimiento": "date_of_birth",
    "sexo": "gender",
    "género": "gender",
    "edad": "age",
    "dirección": "address",
    "fecha de ingreso": "admission_date",
    "fecha de alta": "discharge_date",
    "sala": "ward",
    "cama": "bed_no",
    "médico tratante": "doctors",
    "médicos consultores": "consulting_doctors",
    "alta aprobada": "discharge_approved",
    "idioma del registro": "language_of_record",
    "estado de pago": "payment_status",
    "importe total": "total_amount",
    # --- German ------------------------------------------------------------
    "patienten-id": "patient_id",
    "patientennummer": "patient_id",
    "name": "patient_name",
    "geburtsdatum": "date_of_birth",
    "geschlecht": "gender",
    "alter": "age",
    "adresse": "address",
    "aufnahmedatum": "admission_date",
    "entlassungsdatum": "discharge_date",
    "station": "ward",
    "bett": "bed_no",
    "behandelnder arzt": "doctors",
    "entlassung genehmigt": "discharge_approved",
    "sprache der akte": "language_of_record",
    "zahlungsstatus": "payment_status",
    "gesamtbetrag": "total_amount",
    # --- Dutch -------------------------------------------------------------
    "patiëntnummer": "patient_id",
    "naam": "patient_name",
    "geboortedatum": "date_of_birth",
    "geslacht": "gender",
    "leeftijd": "age",
    "adres": "address",
    "opnamedatum": "admission_date",
    "ontslagdatum": "discharge_date",
    "afdeling": "ward",
    "bed": "bed_no",
    "behandelend arts": "doctors",
    "ontslag goedgekeurd": "discharge_approved",
    "taal van dossier": "language_of_record",
    "betaalstatus": "payment_status",
    "totaalbedrag": "total_amount",
}

# Section headers in all supported languages -> the field they fill
SECTION_KEYWORDS = {
    "discharge_diagnosis": ["DIAGNOSIS", "DIAGNÓSTICO", "DIAGNOSE"],
    "adr_allergy_info": ["ALLERG", "ALERG"],
    "follow_up_appointments": ["FOLLOW", "SEGUIMIENTO", "CITA", "NACHSORGE",
                               "TERMIN", "VERVOLG", "AFSPRAAK"],
    "discharge_instructions": ["INSTRUCTION", "INSTRUCCIONES", "ANWEISUNG",
                               "INSTRUCTIE", "HINWEISE"],
    "tests": ["TEST", "RESULT", "RESULTADO", "LABOR", "UITSLAG"],
    "line_items": ["ITEM", "CHARGE", "CONCEPTO", "POSITION", "KOSTEN"],
}

# 'yes' in every language of the dataset
YES_WORDS = ("YES", "SÍ", "SI", "JA", "OUI", "हाँ", "TRUE", "Y")

# JSON documents use their own key names - map them onto our field names
JSON_KEY_ALIASES = {
    "attending_physician": "doctors",
    "discharge_ok": "discharge_approved",
    "discharge_prescriptions": "medications",
    "followup_appointment": "follow_up_appointments",
    "follow_up": "follow_up_appointments",
    "allergies": "adr_allergy_info",
    # bills
    "total_due": "total_amount",
    "issue_date": "billing_date",
    "facility": "hospital_name",
    # lab reports
    "vendor": "vendor_name",
    "laboratory": "lab_name",
}

MEDICATION_ROW = re.compile(
    r"^\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*"
    r"([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*(\S+)\s*$"
)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def parse_document(text: str, doc_type: str) -> dict:
    """
    Best-effort structured extraction from one document.

    JSON documents are used as they are (after renaming the keys);
    plain-text / OCR documents are parsed with simple 'Label: value' rules
    and a table parser for the prescription rows.
    """
    text = text or ""

    # --- JSON documents -----------------------------------------------------
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            record = {}
            for key, value in data.items():
                record[JSON_KEY_ALIASES.get(key, key)] = value
            record["source_format"] = "json"
            record["language"] = detect_language(text)
            return record
        except json.JSONDecodeError:
            pass

    # --- text / OCR documents ----------------------------------------------
    record: dict = {"source_format": "text", "language": detect_language(text)}
    medications: list[dict] = []
    section = ""

    for line in text.splitlines():
        line_stripped = line.strip()
        if not line_stripped or set(line_stripped) <= {"=", "-"}:
            continue

        # Remember which section we are in (DISCHARGE DIAGNOSIS, ALLERGIES, ...)
        if line_stripped.isupper() and ":" not in line_stripped:
            section = line_stripped
            continue

        # 'Label: value' lines
        if ":" in line_stripped:
            label, _, value = line_stripped.partition(":")
            field = LABEL_TO_FIELD.get(_clean(label).lower())
            if field and _clean(value):
                record[field] = _clean(value)
                continue

        # prescription table rows
        row = MEDICATION_ROW.match(line_stripped)
        if row:
            medications.append({
                "sl_no": int(row.group(1)),
                "medicine_name": _clean(row.group(2)),
                "strength": _clean(row.group(3)),
                "dosage": _clean(row.group(4)),
                "frequency": _clean(row.group(5)),
                "route": _clean(row.group(6)),
                "period": _clean(row.group(7)),
                "remarks": _clean(row.group(8)),
                "total_quantity": _clean(row.group(9)),
            })
            continue

        # collect the free-text sections (headers may be in any language)
        for field, keywords in SECTION_KEYWORDS.items():
            if any(keyword in section for keyword in keywords):
                record.setdefault(field, []).append(line_stripped)
                break

    if medications:
        record["medications"] = medications

    # 'YES' / 'SÍ' / 'JA' -> boolean for the discharge approval flag
    approved = record.get("discharge_approved")
    if isinstance(approved, str):
        record["discharge_approved"] = approved.strip().upper().startswith(YES_WORDS)
        record.setdefault("discharge_approved_by", record.get("doctors", ""))

    return record


# ---------------------------------------------------------------------------
# Completeness validation (spec Table 3 / rules.yaml -> completeness)
# ---------------------------------------------------------------------------
def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() in {"null", "none", "n/a"}
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def check_completeness(record: dict, doc_type: str) -> dict:
    """
    Compares one document record against the required / blocking field lists.
    Returns missing_blocking, missing_optional and a completeness score.
    """
    completeness_rules = RULES.get("completeness", {})
    doc_rules = completeness_rules.get(doc_type, {})
    required = doc_rules.get("required", [])
    blocking = doc_rules.get("blocking", [])

    missing = [field for field in required if _is_empty(record.get(field))]
    missing_blocking = [field for field in missing if field in blocking]
    missing_optional = [field for field in missing if field not in blocking]

    score = 100.0 if not required else round(
        (len(required) - len(missing)) / len(required) * 100, 1
    )

    return {
        "doc_type": doc_type,
        "required_fields": required,
        "missing_fields": missing,
        "missing_blocking": missing_blocking,
        "missing_optional": missing_optional,
        "completeness_score": score,
        "blocked": bool(missing_blocking),
    }


def merge_records(records: list[dict]) -> dict:
    """
    Joins the parsed records of one patient (discharge note + lab report + bill)
    into a single record. Non-empty values win, lists are appended.
    """
    merged: dict = {}
    for record in records:
        for key, value in (record or {}).items():
            if _is_empty(value):
                continue
            if key in merged and isinstance(merged[key], list) and isinstance(value, list):
                merged[key] = merged[key] + value
            elif _is_empty(merged.get(key)):
                merged[key] = value
    return merged


# 'paid' / 'unpaid' in every language of the dataset
PAID_WORDS = ("PAID", "PAGADO", "BEZAHLT", "BETAALD", "PAYÉ", "भुगतान", "SETTLED")
UNPAID_WORDS = ("UNPAID", "NO PAGADO", "UNBEZAHLT", "ONBETAALD", "NON PAYÉ",
                "अवैतनिक", "PENDING", "OUTSTANDING", "DUE")


def is_bill_paid(record: dict) -> bool | None:
    """
    True / False / None (= no payment status found at all).
    'UNPAID' is checked first because it also contains the word 'PAID'.
    """
    status = str(record.get("payment_status_en") or record.get("payment_status") or "")
    status_upper = status.upper()
    if not status_upper.strip():
        return None
    if any(word in status_upper for word in UNPAID_WORDS):
        return False
    if any(word in status_upper for word in PAID_WORDS):
        return True
    return False


def elicitation_field_types(fields: list[str]) -> dict:
    """Field -> python type name, used to build the Pydantic elicitation schema."""
    declared = RULES.get("completeness", {}).get("field_types", {})
    return {field: declared.get(field, "string") for field in fields}


# ---------------------------------------------------------------------------
# Medication helpers
# ---------------------------------------------------------------------------
def canonical_med_name(name: str) -> str:
    """
    Brings a medicine name to one common spelling so that the discharge note
    and the EHR can be compared across languages:

        'Metformina (मेटफॉर्मिन) 500mg' -> 'metformin'
        'Amoxicilline'                  -> 'amoxicillin'
        'Metformin'                     -> 'metformin'
    """
    name = re.sub(r"\(.*?\)", " ", str(name or ""))          # drop translations
    name = re.sub(r"[^A-Za-z\- ]", " ", name)                # drop digits/units
    name = _clean(name).lower()
    name = name.split(" ")[0] if name else ""

    # Spanish '-ina' and Dutch/French '-ine' endings become the English '-in'
    if len(name) > 6 and name.endswith(("a", "e")):
        name = name[:-1]
    return name


def medication_names(record: dict) -> list[str]:
    """All medicine names of a discharge record, canonicalised."""
    names = []
    for med in record.get("medications", []) or []:
        if isinstance(med, dict):
            raw = med.get("medicine_name") or med.get("name") or ""
        else:
            raw = str(med)
        canonical = canonical_med_name(raw)
        if canonical:
            names.append(canonical)
    return names


def allergy_conflicts(record: dict, ehr_allergies: list[str]) -> list[dict]:
    """
    Uses rules.yaml -> reconciliation.allergies.cross_reactivity to detect a
    prescribed drug that conflicts with a documented allergy.
    """
    cross = RULES.get("reconciliation", {}).get("allergies", {}).get("cross_reactivity", {})
    conflicts = []
    prescribed = medication_names(record)

    for allergy in ehr_allergies or []:
        unsafe = [canonical_med_name(allergy)] + [
            canonical_med_name(drug) for drug in cross.get(allergy, [])
        ]
        for med in prescribed:
            if med and med in unsafe:
                conflicts.append({"allergy": allergy, "prescribed_medicine": med})
    return conflicts


# ---------------------------------------------------------------------------
# Cross-validation against the Mock EHR (spec Table 4)
# ---------------------------------------------------------------------------
def cross_validate(record: dict, ehr: dict) -> list[dict]:
    """
    Applies the seven Table-4 rules and returns one issue dict per finding:
        {rule_id, severity, description, action, flag}
    """
    issues: list[dict] = []
    reconciliation = RULES.get("reconciliation", {})
    business = RULES.get("business_rules", {})

    def add(rule_id, severity, description, action, flag):
        issues.append({"rule_id": rule_id, "severity": severity,
                       "description": description, "action": action, "flag": flag})

    # --- 1. med_omission_check ---------------------------------------------
    discharge_meds = set(medication_names(record))
    ehr_meds = {canonical_med_name(m.get("name", "")) for m in ehr.get("medications", [])}
    omitted = sorted(ehr_meds - discharge_meds - {""})
    added = sorted(discharge_meds - ehr_meds - {""})

    if omitted:
        high_risk = [m.lower() for m in reconciliation.get("medications", {})
                     .get("high_risk_meds", [])]
        flag = ("high_risk_med_missing_in_ehr"
                if any(m in high_risk for m in omitted) else "medication_omission")
        add("med_omission_check", "Warning",
            f"Medications in the EHR but not on the discharge note: {', '.join(omitted)}",
            "Flag for review", flag)

    if added:
        high_risk = [m.lower() for m in reconciliation.get("medications", {})
                     .get("high_risk_meds", [])]
        severity = "Critical" if any(m in high_risk for m in added) else "Warning"
        flag = ("high_risk_med_missing_in_ehr"
                if any(m in high_risk for m in added) else "medication_added")
        add("med_omission_check", severity,
            f"Medications on the discharge note but not in the EHR: {', '.join(added)}",
            "Block discharge" if severity == "Critical" else "Flag for review", flag)

    # --- 2. allergy_contradiction_check ------------------------------------
    for conflict in allergy_conflicts(record, ehr.get("allergies", [])):
        add("allergy_contradiction_check", "Critical",
            f"Prescribed {conflict['prescribed_medicine']} conflicts with the "
            f"documented {conflict['allergy']} allergy",
            "Block discharge", "allergy_contradiction")

    # --- 3. diagnosis_mismatch_check ---------------------------------------
    if reconciliation.get("diagnosis", {}).get("require_match_with_ehr", True):
        note_text = json.dumps(record.get("discharge_diagnosis", ""), ensure_ascii=False).lower()
        ehr_codes = ehr.get("patient", {}).get("primary_dx", [])
        missing_codes = [code for code in ehr_codes if code.lower() not in note_text]
        if ehr_codes and missing_codes:
            add("diagnosis_mismatch_check", "Warning",
                f"EHR care-plan diagnoses not found on the discharge note: "
                f"{', '.join(missing_codes)}",
                "Flag for review", "diagnosis_mismatch")

    # --- 4. follow_up_missing_check ----------------------------------------
    care_plan = ehr.get("care_plan", {})
    if care_plan.get("followup_required") and reconciliation.get("followup", {}).get(
            "require_when_care_plan_mandates", True):
        if _is_empty(record.get("follow_up_appointments")):
            add("follow_up_missing_check", "Critical",
                f"Care plan requires {care_plan.get('speciality')} follow-up within "
                f"{care_plan.get('window_days')} days but none is documented",
                "Block discharge", "followup_missing")

    # --- 5. lab_follow_up_mismatch_check -----------------------------------
    if reconciliation.get("labs", {}).get("require_action_for_abnormal", True):
        note_blob = json.dumps(record, ensure_ascii=False, default=str).lower()
        for lab in ehr.get("labs", []):
            if lab.get("abnormal") and lab.get("test", "").lower() not in note_blob:
                add("lab_follow_up_mismatch_check", "Warning",
                    f"Abnormal lab {lab.get('test')} = {lab.get('value')} has no "
                    f"documented action on the discharge note",
                    "Flag for review", "abnormal_lab_unresolved")

    # --- 6. discharge_approval_check ---------------------------------------
    if business.get("discharge_ok_field_required", True):
        approved = record.get("discharge_approved")
        if isinstance(approved, str):
            approved = approved.strip().upper().startswith(YES_WORDS)
        if not approved:
            add("discharge_approval_check", "Critical",
                "Discharge is not approved by the treating physician "
                "(discharge_approved is missing or NO)",
                "Block discharge", "discharge_ok_missing")

    # --- 7. bill_settlement_check ------------------------------------------
    if business.get("bill_must_be_paid_before_release", True):
        paid = is_bill_paid(record)
        guarantee = str(record.get("insurance_guarantee_letter", "")).upper()
        has_guarantee = "YES" in guarantee or "RECEIVED" in guarantee
        if paid is False and not has_guarantee:
            add("bill_settlement_check", "Critical",
                f"Bill payment status is '{record.get('payment_status')}' and no "
                f"insurance guarantee letter is on file",
                "Block discharge", "bill_unpaid")
        elif paid is None and not has_guarantee:
            add("bill_settlement_check", "Warning",
                "No payment status found on the hospital bill",
                "Flag for review", "bill_unpaid")

    return issues


# ---------------------------------------------------------------------------
# Risk scoring and routing (rules.yaml -> risk)
# ---------------------------------------------------------------------------
def score_risk(flags: list[str], has_blocking_issue: bool = False) -> dict:
    """
    Adds up the per-flag weights, applies the hard stops and returns the
    risk level plus the recommendation shown to the clinician.

    has_blocking_issue is True when any cross-validation rule of Table 4
    returned the action "Block discharge" - such a case can never be
    auto-approved, whatever the numeric score says.
    """
    risk_rules = RULES.get("risk", {})
    weights = risk_rules.get("weights", {})
    hard_stops = risk_rules.get("hard_stops", [])
    routing = risk_rules.get("routing", {})

    unique_flags = sorted(set(flags))
    risk_score = sum(weights.get(flag, 1) for flag in unique_flags)
    triggered_hard_stops = [flag for flag in unique_flags if flag in hard_stops]

    if triggered_hard_stops:
        risk_level, tier = "High", "hitl_urgent"
    elif risk_score <= routing.get("auto_approve", {}).get("max_score", 2):
        risk_level, tier = "Low", "auto_approve"
    elif risk_score <= routing.get("hitl_standard", {}).get("max_score", 8):
        risk_level, tier = "Medium", "hitl_standard"
    else:
        risk_level, tier = "High", "hitl_urgent"

    # A Table-4 rule with the action "Block discharge" always needs a human
    if has_blocking_issue and tier == "auto_approve":
        risk_level, tier = "Medium", "hitl_standard"

    recommendation = {"auto_approve": "Approve",
                      "hitl_standard": "Edit",
                      "hitl_urgent": "Reject"}[tier]

    return {
        "flags": unique_flags,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "routing_tier": tier,
        "hard_stops": triggered_hard_stops,
        "recommendation": recommendation,
        "action": routing.get(tier, {}).get("action", ""),
        "discharge_blocked": (bool(triggered_hard_stops) or risk_level == "High"
                              or has_blocking_issue),
    }


if __name__ == "__main__":
    from rich import print as cprint

    from discharge_ai.common.documents import read_patient_documents

    docs = read_patient_documents("P1019")
    parsed = parse_document(docs["doctor_report"], "doctor_report")
    cprint("[cyan1]Parsed fields:[/cyan1]", list(parsed.keys()))
    cprint("[cyan1]Completeness:[/cyan1]", check_completeness(parsed, "discharge_report"))
    cprint("[cyan1]Meds:[/cyan1]", medication_names(parsed))
