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

from discharge_ai.common import rules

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
    Only the codes of normalization_standards.language_codes_supported are used.
    """
    text = text or ""
    supported = set(rules.SUPPORTED_LANGUAGES) or {"en"}

    if any("ऀ" <= ch <= "ॿ" for ch in text) and "hi" in supported:
        return "hi"

    lowered = text.lower()
    scores = {code: sum(1 for hint in hints if hint in lowered)
              for code, hints in LANGUAGE_HINTS.items() if code in supported}
    if not scores:
        return "en"
    best_language = max(scores, key=scores.get)
    return best_language if scores[best_language] > 0 else "en"


# ---------------------------------------------------------------------------
# Medical abbreviations (also exposed as resource://medical-abbreviations)
#
# rules.yaml -> normalization_standards.abbreviation_map is the standard; the
# entries below cover the route / lab shorthand the dataset also uses and that
# the standard does not list. rules.yaml always wins on a shared key.
# ---------------------------------------------------------------------------
LOCAL_ABBREVIATIONS = {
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

ABBREVIATIONS = {**LOCAL_ABBREVIATIONS, **rules.ABBREVIATION_MAP}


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
    "service line": "service_line",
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
    "línea de servicio": "service_line",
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
    "fachabteilung": "service_line",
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
    "specialisme": "service_line",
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
    "performing_lab": "lab_name",
    "laboratory_results": "tests",
    "lab_results": "tests",
    "test_results": "tests",
}

# 'DISCHARGE DIAGNOSIS' is a section header because it is written in capitals;
# '---- Laboratory Results ----' is one because it is fenced. A bullet line
# ('- take with food') is not, which is why both fences are required.
DECORATED_HEADER = re.compile(r"^[-=~*]{2,}\s*(.+?)\s*[-=~*]{2,}$")

MEDICATION_ROW = re.compile(
    r"^\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*"
    r"([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*(\S+)\s*$"
)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def _section_header(line: str) -> str:
    """The section this line opens, upper-cased, or '' when it opens none."""
    if ":" in line:
        return ""
    fenced = DECORATED_HEADER.match(line)
    if fenced:
        return _clean(fenced.group(1)).upper()
    return line if line.isupper() else ""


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
        header = _section_header(line_stripped)
        if header:
            section = header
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
# Completeness validation
# (rules.yaml -> mandatory_clinical_fields / mandatory_prescription_fields)
# ---------------------------------------------------------------------------
def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() in {"null", "none", "n/a"}
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def _field_value(record: dict, field: str):
    """First non-empty value among the record keys that satisfy a rule field."""
    for key in rules.record_keys(field):
        if not _is_empty(record.get(key)):
            return record.get(key)
    return None


def check_prescription_completeness(record: dict) -> dict:
    """
    rules.yaml: "every discharge prescription row must populate these columns".

    A row with a gap raises `incomplete_prescription_fields`, which is one of
    the hitl_hard_guardrails - such a case can never be auto-released. Only the
    four columns of rules.yaml -> blocking_fields.prescription (spec Table 3)
    actually stop the discharge; a missing remark is a gap, not a stop.
    """
    required = rules.MANDATORY_PRESCRIPTION_FIELDS
    blocking = rules.blocking_fields("prescription")
    rows = [med for med in (record.get("medications") or []) if isinstance(med, dict)]

    incomplete = []
    for index, row in enumerate(rows):
        missing = [field for field in required if _is_empty(_field_value(row, field))]
        if missing:
            incomplete.append({
                "sl_no": row.get("sl_no", index + 1),
                "medicine_name": _field_value(row, "medicine_name") or "?",
                "missing_fields": missing,
                "blocking_fields": [field for field in missing if field in blocking],
            })

    return {
        "required_fields": required,
        "blocking_fields": blocking,
        "row_count": len(rows),
        "incomplete_rows": incomplete,
        "blocking_rows": [row for row in incomplete if row["blocking_fields"]],
        "complete": not incomplete,
    }


def check_completeness(record: dict, doc_type: str = "discharge_report") -> dict:
    """
    Compares one document record against the mandatory field list of rules.yaml.

    rules.yaml -> blocking_fields lists the gaps that stop a discharge outright
    (spec Table 3, "Blocking If Missing"). Everything else that is mandatory is
    a scored gap, not a stop: it raises `missing_mandatory_field` in the risk
    matrix (with the smaller weights of `missing_address` / `missing_gender`)
    and can be filled in by the reviewer through the Elicitation form.
    """
    required = rules.mandatory_fields(doc_type)
    blocking = rules.blocking_fields(doc_type)

    missing = [field for field in required if _is_empty(_field_value(record, field))]

    # A blocking field is checked even when it is not on the mandatory list -
    # `discharge_approved` is a stop condition without being a form field.
    missing_blocking = [field for field in blocking
                        if _is_empty(_field_value(record, field))]

    prescriptions = {}
    if doc_type in ("discharge_report", "doctor_report"):
        prescriptions = check_prescription_completeness(record)
        missing_blocking += sorted({
            f"prescription row {row['sl_no']}: {field}"
            for row in prescriptions["blocking_rows"]
            for field in row["blocking_fields"]
        })

    missing_optional = [field for field in missing if field not in missing_blocking]

    score = 100.0 if not required else round(
        (len(required) - len(missing)) / len(required) * 100, 1
    )

    return {
        "doc_type": doc_type,
        "required_fields": required,
        "blocking_fields": blocking,
        "missing_fields": missing,
        "missing_blocking": missing_blocking,
        "missing_optional": missing_optional,
        "prescription_completeness": prescriptions,
        "completeness_score": score,
        "blocked": bool(missing_blocking),
        "rules_version": rules.rules_version(),
    }


def completeness_flags(record: dict, doc_type: str = "discharge_report") -> list[str]:
    """
    The risk flags of the completeness check, so that every caller of
    score_risk() (validator, analytics tools, heat map) scores the same gaps.
    """
    completeness = check_completeness(record, doc_type)
    flags = [rules.missing_field_flag(field)
             for field in completeness["missing_fields"]]

    # `incomplete_prescription_fields` is a hard guardrail, so it is raised only
    # for the four columns that really block a discharge (spec Table 3). A row
    # that is only missing its remark is scored like any other mandatory gap.
    prescriptions = completeness.get("prescription_completeness", {})
    if prescriptions.get("blocking_rows"):
        flags.append("incomplete_prescription_fields")
    elif prescriptions.get("incomplete_rows"):
        flags.append("missing_mandatory_field")
    return flags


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
    return rules.field_types(fields)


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
    rules.yaml -> clinical_validation_policies.allergy_must_not_match_prescription:
    a prescribed drug may never collide with a documented allergy (the drug
    families themselves come from the cross-reactivity table in common/rules.py).
    """
    if not rules.ALLERGY_MUST_NOT_MATCH_PRESCRIPTION:
        return []

    cross = rules.CROSS_REACTIVITY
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
# Service lines that always need a human
# (rules.yaml -> clinical_validation_policies.*_always_hitl)
# ---------------------------------------------------------------------------
SERVICE_LINE_KEYWORDS = {
    "pediatric": ["pediatric", "paediatric", "pediatría", "pediatria", "pédiatrie",
                  "kinderklinik", "kindergeneeskunde", "neonat", "nicu", "बाल रोग"],
    "obstetric": ["obstetric", "obstetricia", "geburtshilfe", "verloskunde",
                  "maternity", "antenatal", "prenatal", "postpartum", "प्रसूति"],
    "oncology": ["oncolog", "oncología", "onkologie", "oncologie", "chemotherap",
                 "cancer", "carcinoma", "tumor", "tumour", "कैंसर"],
}

# ICD-10 chapters: C00-D49 = neoplasms, O00-O9A / Z34-Z39 = pregnancy & childbirth
ONCOLOGY_CODE = re.compile(r"\b(C\d{2}|D[0-4]\d)", re.IGNORECASE)
OBSTETRIC_CODE = re.compile(r"\b(O\d{2}|Z3[4-9])", re.IGNORECASE)
PEDIATRIC_MAX_AGE = 18


def _age_of(record: dict) -> int | None:
    """The patient age as a number, whatever the source format wrote."""
    match = re.search(r"\d{1,3}", str(record.get("age", "")))
    return int(match.group(0)) if match else None


def detect_service_lines(record: dict, ehr: dict | None = None) -> list[str]:
    """
    Returns the always-HITL service lines this case belongs to
    ('pediatric' / 'obstetric' / 'oncology'), based on the service line and
    ward on the note, the EHR speciality and the ICD-10 chapter.
    """
    ehr = ehr or {}
    haystack = " ".join(str(value) for value in (
        record.get("service_line", ""),
        record.get("ward", ""),
        json.dumps(record.get("discharge_diagnosis", ""), ensure_ascii=False),
        (ehr.get("care_plan") or {}).get("speciality", ""),
    )).lower()

    codes = " ".join((ehr.get("patient") or {}).get("primary_dx", []) or []) \
        + " " + haystack

    found = []
    for line, keywords in SERVICE_LINE_KEYWORDS.items():
        if any(keyword in haystack for keyword in keywords):
            found.append(line)

    age = _age_of(record)
    if age is not None and age < PEDIATRIC_MAX_AGE and "pediatric" not in found:
        found.append("pediatric")
    if ONCOLOGY_CODE.search(codes) and "oncology" not in found:
        found.append("oncology")
    if OBSTETRIC_CODE.search(codes) and "obstetric" not in found:
        found.append("obstetric")

    # Only the lines rules.yaml really marks as always-HITL
    return [line for line in found if rules.ALWAYS_HITL_SERVICE_LINES.get(line)]


# ---------------------------------------------------------------------------
# Cross-validation against the Mock EHR (spec Table 4)
# ---------------------------------------------------------------------------
def cross_validate(record: dict, ehr: dict) -> list[dict]:
    """
    Applies the Table-4 rules plus the rules.yaml clinical policies and returns
    one issue dict per finding:
        {rule_id, severity, description, action, flag}
    """
    issues: list[dict] = []
    high_risk = [med.lower() for med in rules.HIGH_RISK_MEDS]

    def add(rule_id, severity, description, action, flag):
        issues.append({"rule_id": rule_id, "severity": severity,
                       "description": description, "action": action, "flag": flag})

    # --- 1. med_omission_check ---------------------------------------------
    # Any discrepancy on a high-risk medication (dropped from the note or added
    # without an EHR order) pages the pharmacist: rules.yaml scores it 9 and
    # lists it under hitl_hard_guardrails.
    discharge_meds = set(medication_names(record))
    ehr_meds = {canonical_med_name(m.get("name", "")) for m in ehr.get("medications", [])}
    omitted = sorted(ehr_meds - discharge_meds - {""})
    added = sorted(discharge_meds - ehr_meds - {""})

    if omitted:
        flag = ("high_risk_med_missing_in_ehr"
                if any(m in high_risk for m in omitted) else "medication_omission")
        add("med_omission_check", "Warning",
            f"Medications in the EHR but not on the discharge note: {', '.join(omitted)}",
            "Flag for review", flag)

    if added:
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
    # normalization_standards.icd10_map lets a note that spells the diagnosis
    # out ("Type 2 Diabetes Mellitus") match the EHR code (E11.9).
    note_text = json.dumps(record.get("discharge_diagnosis", ""),
                           ensure_ascii=False).lower()
    ehr_codes = ehr.get("patient", {}).get("primary_dx", [])
    missing_codes = [
        code for code in ehr_codes
        if code.lower() not in note_text
        and rules.ICD10_TO_NAME.get(code, "\0").lower() not in note_text
    ]
    if ehr_codes and missing_codes:
        add("diagnosis_mismatch_check", "Warning",
            f"EHR care-plan diagnoses not found on the discharge note: "
            f"{', '.join(missing_codes)}",
            "Flag for review", "diagnosis_mismatch")

    # --- 4. follow_up_missing_check ----------------------------------------
    care_plan = ehr.get("care_plan", {})
    if care_plan.get("followup_required"):
        if _is_empty(_field_value(record, "follow_up_appointment")):
            add("follow_up_missing_check", "Critical",
                f"Care plan requires {care_plan.get('speciality')} follow-up within "
                f"{care_plan.get('window_days')} days but none is documented",
                "Block discharge", "followup_missing")

    # --- 5. lab_follow_up_mismatch_check -----------------------------------
    if rules.ABNORMAL_LAB_REQUIRES_FOLLOWUP:
        note_blob = json.dumps(record, ensure_ascii=False, default=str).lower()
        for lab in ehr.get("labs", []):
            if lab.get("abnormal") and lab.get("test", "").lower() not in note_blob:
                add("lab_follow_up_mismatch_check", "Warning",
                    f"Abnormal lab {lab.get('test')} = {lab.get('value')} has no "
                    f"documented action on the discharge note",
                    "Flag for review", "abnormal_lab_unresolved")

    # --- 6. discharge_approval_check ---------------------------------------
    if rules.DISCHARGE_OK_REQUIRED:
        approved = record.get("discharge_approved")
        if isinstance(approved, str):
            approved = approved.strip().upper().startswith(YES_WORDS)
        if not approved:
            add("discharge_approval_check", "Critical",
                "Discharge is not approved by the treating physician "
                "(discharge_approved is missing or NO)",
                "Block discharge", "missing_discharge_approval")

    # --- 7. bill_settlement_check ------------------------------------------
    if rules.BILL_MUST_BE_PAID:
        paid = is_bill_paid(record)
        guarantee = str(record.get("insurance_guarantee_letter", "")).upper()
        has_guarantee = "YES" in guarantee or "RECEIVED" in guarantee
        if paid is False and not has_guarantee:
            add("bill_settlement_check", "Critical",
                f"Bill payment status is '{record.get('payment_status')}' and no "
                f"insurance guarantee letter is on file",
                "Block discharge", "bill_unpaid_with_discharge_ok")
        elif paid is None and not has_guarantee:
            add("bill_settlement_check", "Warning",
                "No payment status found on the hospital bill",
                "Flag for review", "bill_unpaid_with_discharge_ok")

    # --- 8. prescription_completeness_check --------------------------------
    prescriptions = check_prescription_completeness(record)
    for row in prescriptions["incomplete_rows"]:
        add("prescription_completeness_check", "Critical",
            f"Prescription row {row['sl_no']} ({row['medicine_name']}) is missing: "
            f"{', '.join(row['missing_fields'])}",
            "Block discharge", "incomplete_prescription_fields")

    # --- 9. high_risk_med_counseling_check ---------------------------------
    instructions = json.dumps(record.get("discharge_instructions", ""),
                              ensure_ascii=False).lower()
    counseling_documented = any(
        word in instructions for word in
        ("counsel", "asesoramiento", "beratung", "voorlichting", "conseil", "परामर्श")
    )
    for med in rules.HIGH_RISK_MEDS:
        canonical = canonical_med_name(med)
        if canonical and canonical in discharge_meds and not counseling_documented:
            add("high_risk_med_counseling_check", "Warning",
                f"{med} is prescribed but no pharmacist counseling is documented "
                f"in the discharge instructions",
                "Flag for review", "high_risk_med_no_counseling")

    # --- 10. service_line_check --------------------------------------------
    for line in detect_service_lines(record, ehr):
        add("service_line_check", "Critical",
            f"{line.title()} case - rules.yaml requires human review for this "
            f"service line",
            "Block discharge", f"service_line_{line}")

    return issues


# ---------------------------------------------------------------------------
# Risk scoring and routing (rules.yaml -> risk_scoring_matrix + reporting)
# ---------------------------------------------------------------------------
def score_risk(flags: list[str], has_blocking_issue: bool = False) -> dict:
    """
    Adds up the per-flag weights of risk_scoring_matrix.weights, applies the
    hitl_hard_guardrails and maps the score onto a tier with the thresholds:

        score <= low_max     -> Low    / auto_approve
        score <= medium_max  -> Medium / hitl_standard
        otherwise            -> High   / hitl_urgent

    Any flag listed under hitl_hard_guardrails forces the High tier whatever
    the numeric score says. has_blocking_issue is True when a cross-validation
    rule returned the action "Block discharge" - such a case can never be
    auto-approved either.
    """
    unique_flags = sorted(set(flags))
    risk_score = sum(rules.weight_for(flag) for flag in unique_flags)
    triggered_guardrails = [flag for flag in unique_flags if rules.is_hard_guardrail(flag)]

    if triggered_guardrails:
        risk_level, tier = "High", "hitl_urgent"
    elif risk_score <= rules.LOW_MAX:
        risk_level, tier = "Low", "auto_approve"
    elif risk_score <= rules.MEDIUM_MAX:
        risk_level, tier = "Medium", "hitl_standard"
    else:
        risk_level, tier = "High", "hitl_urgent"

    # A rule with the action "Block discharge" always needs a human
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
        "hard_stops": triggered_guardrails,
        "hitl_hard_guardrails": triggered_guardrails,
        "recommendation": recommendation,
        "action": rules.recommendation_text(risk_level),
        "sla_seconds": rules.SLA_SECONDS.get(tier),
        "rules_version": rules.rules_version(),
        "discharge_blocked": (bool(triggered_guardrails) or risk_level == "High"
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
