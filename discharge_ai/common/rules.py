"""
discharge_ai/common/rules.py
============================

The single reader of configs/rules.yaml.

rules.yaml is the source of truth for the mandatory fields, the normalization
standards, the clinical policies, the risk matrix, the quality thresholds and
the business rules. Every other module asks this module instead of digging
through the YAML itself, so a change in the file layout is handled in one place.

The file header also asks for a `rules_version`: every audit report stamps the
SHA-256 of rules.yaml so that a decision can be reproduced later.
"""

import hashlib

from discharge_ai.common.config import CONFIG_DIR, load_rules

RULES_FILE = CONFIG_DIR / "rules.yaml"
RULES = load_rules()


def rules_version() -> str:
    """SHA-256 of configs/rules.yaml - stamped on every audit report."""
    try:
        return hashlib.sha256(RULES_FILE.read_bytes()).hexdigest()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# 1. Mandatory fields  (rules.yaml sections 1)
# ---------------------------------------------------------------------------
MANDATORY_CLINICAL_FIELDS: list[str] = list(RULES.get("mandatory_clinical_fields", []))
MANDATORY_PRESCRIPTION_FIELDS: list[str] = list(
    RULES.get("mandatory_prescription_fields", [])
)

# rules.yaml names the fields the way the discharge form does; the document
# parser stores a few of them under a different key (and the JSON records use
# their own spelling again). A rule field counts as present when ANY of these
# record keys is filled.
FIELD_ALIASES: dict[str, list[str]] = {
    "attending_physician": ["attending_physician", "doctors"],
    "consulting_doctors": ["consulting_doctors", "doctors"],
    "allergies": ["allergies", "adr_allergy_info"],
    "follow_up_appointment": ["follow_up_appointment", "follow_up_appointments"],
    "medications": ["medications", "discharge_prescriptions"],
    "total_quantity": ["total_quantity", "total_qty"],
    "medicine_name": ["medicine_name", "name"],
}

# rules.yaml only describes the discharge record and the prescription table.
# The two supporting document types (spec Table 3), with the same fallback the
# discharge list has, so an older rules.yaml still validates them.
OTHER_DOC_FIELDS: dict[str, list[str]] = {
    "lab_report": list(RULES.get("mandatory_lab_report_fields", [])
                       or ["patient_id", "vendor_name", "lab_name", "report_date",
                           "tests"]),
    "bill": list(RULES.get("mandatory_bill_fields", [])
                 or ["patient_id", "hospital_name", "billing_date", "line_items",
                     "total_amount", "payment_status"]),
}

# rules.yaml -> blocking_fields (spec Table 3, "Blocking If Missing"). A gap in
# one of these stops the discharge; every other mandatory gap is only scored.
BLOCKING_FIELDS: dict[str, list[str]] = {
    doc_type: list(fields)
    for doc_type, fields in (RULES.get("blocking_fields", {}) or {}).items()
}

# Types for the Pydantic schema that the MCP Elicitation primitive builds on
# the fly for the missing fields (a UI detail, not a clinical rule).
FIELD_TYPES: dict[str, str] = {
    "age": "integer",
    "address": "string",
    "gender": "string",
    "attending_physician": "string",
    "consulting_doctors": "string",
    "follow_up_appointment": "string",
    "admission_date": "string",
    "discharge_date": "string",
    "ward": "string",
    "bed_no": "string",
    "discharge_approved": "boolean",
    "discharge_approved_by": "string",
}


def record_keys(field: str) -> list[str]:
    """Every record key that can satisfy one rules.yaml field name."""
    return FIELD_ALIASES.get(field, [field])


def mandatory_fields(doc_type: str) -> list[str]:
    """The mandatory field list of one document type."""
    if doc_type in ("discharge_report", "doctor_report"):
        return MANDATORY_CLINICAL_FIELDS
    if doc_type == "prescription":
        return MANDATORY_PRESCRIPTION_FIELDS
    return OTHER_DOC_FIELDS.get(doc_type, [])


def blocking_fields(doc_type: str) -> list[str]:
    """The fields of one document type whose absence blocks the discharge."""
    if doc_type == "doctor_report":
        doc_type = "discharge_report"
    return BLOCKING_FIELDS.get(doc_type, [])


def field_types(fields: list[str]) -> dict[str, str]:
    """Field -> python type name for the elicitation schema."""
    return {field: FIELD_TYPES.get(field, "string") for field in fields}


# ---------------------------------------------------------------------------
# 2. Normalization standards  (rules.yaml section 2)
# ---------------------------------------------------------------------------
_NORMALIZATION = RULES.get("normalization_standards", {}) or {}
ABBREVIATION_MAP: dict[str, str] = dict(_NORMALIZATION.get("abbreviation_map", {}))
ICD10_MAP: dict[str, str] = dict(_NORMALIZATION.get("icd10_map", {}))
SUPPORTED_LANGUAGES: list[str] = list(
    _NORMALIZATION.get("language_codes_supported", ["en"])
)

# diagnosis name -> code and code -> diagnosis name, both directions are needed
# when the discharge note writes the diagnosis out instead of the ICD-10 code.
ICD10_TO_NAME: dict[str, str] = {code: name for name, code in ICD10_MAP.items()}


# ---------------------------------------------------------------------------
# 3. Clinical validation policies  (rules.yaml section 3)
# ---------------------------------------------------------------------------
_POLICIES = RULES.get("clinical_validation_policies", {}) or {}

HIGH_RISK_MEDS: list[str] = list(_POLICIES.get("high_risk_meds_need_counseling", []))
ABNORMAL_LAB_REQUIRES_FOLLOWUP = bool(_POLICIES.get("abnormal_lab_requires_followup", True))
ALLERGY_MUST_NOT_MATCH_PRESCRIPTION = bool(
    _POLICIES.get("allergy_must_not_match_prescription", True)
)

# Service lines that always need a human, whatever the numeric score says.
ALWAYS_HITL_SERVICE_LINES: dict[str, bool] = {
    "pediatric": bool(_POLICIES.get("pediatric_always_hitl", True)),
    "obstetric": bool(_POLICIES.get("obstetric_always_hitl", True)),
    "oncology": bool(_POLICIES.get("oncology_always_hitl", True)),
}

# rules.yaml states the policy (allergy_must_not_match_prescription) but not the
# drug families it applies to, so the cross-reactivity table stays in code.
CROSS_REACTIVITY: dict[str, list[str]] = {
    "Penicillin": ["Amoxicillin", "Amoxicilline", "Amoxicillin-Clavulanate",
                   "Ampicillin", "Penicilline"],
}


# ---------------------------------------------------------------------------
# 4. Risk scoring matrix  (rules.yaml section 4)
# ---------------------------------------------------------------------------
_RISK = RULES.get("risk_scoring_matrix", {}) or {}
WEIGHTS: dict[str, int] = dict(_RISK.get("weights", {}))
HITL_HARD_GUARDRAILS: list[str] = list(_RISK.get("hitl_hard_guardrails", []))

_THRESHOLDS = _RISK.get("thresholds", {}) or {}
LOW_MAX: int = int(_THRESHOLDS.get("low_max", 2))
MEDIUM_MAX: int = int(_THRESHOLDS.get("medium_max", 8))

MISSING_FIELD_WEIGHT: int = int(WEIGHTS.get("missing_mandatory_field", 3))


def weight_for(flag: str) -> int:
    """
    Weight of one risk flag.

    A `missing_<field>` flag without its own entry costs
    `missing_mandatory_field`; only the soft demographic gaps (`missing_address`
    and `missing_gender`) carry their own smaller weight in rules.yaml.
    """
    if flag in WEIGHTS:
        return int(WEIGHTS[flag])
    if flag.startswith("missing_"):
        return MISSING_FIELD_WEIGHT
    return 1


# A few mandatory fields already have a dedicated weight in the risk matrix.
# Using it keeps the same gap from being scored twice (once by the completeness
# check and once by the cross-validation rule that looks at the same field).
FIELD_RISK_FLAGS: dict[str, str] = {
    "follow_up_appointment": "followup_missing",
}


def missing_field_flag(field: str) -> str:
    """'gender' -> 'missing_gender' (the flag name the risk matrix scores)."""
    return FIELD_RISK_FLAGS.get(field, f"missing_{field}")


def is_hard_guardrail(flag: str) -> bool:
    """True when a flag forces HITL regardless of the numeric score."""
    return flag in HITL_HARD_GUARDRAILS


# ---------------------------------------------------------------------------
# 5. Translation / RAG quality thresholds  (rules.yaml section 5)
# ---------------------------------------------------------------------------
_QUALITY = RULES.get("quality_thresholds", {}) or {}
TRANSLATION_CONFIDENCE_MIN = float(_QUALITY.get("translation_confidence_min", 0.70))
RAG_GROUNDEDNESS_MIN = float(_QUALITY.get("rag_groundedness_min", 0.75))
RAG_RELEVANCE_MIN = float(_QUALITY.get("rag_relevance_min", 0.70))
RAG_SAFETY_REQUIRED = bool(_QUALITY.get("rag_safety_required", True))


# ---------------------------------------------------------------------------
# 6. Reporting  (rules.yaml section 6)
# ---------------------------------------------------------------------------
_REPORTING = RULES.get("reporting", {}) or {}
REPORT_FORMATS: list[str] = list(_REPORTING.get("formats", ["json", "html"]))
INCLUDE_AUDIT_TRAIL = bool(_REPORTING.get("include_audit_trail", True))
INCLUDE_TOOL_CALLS = bool(_REPORTING.get("include_tool_calls", True))
RECOMMENDATIONS: dict[str, str] = dict(_REPORTING.get("recommendations", {}))


def recommendation_text(risk_level: str) -> str:
    """'High' -> 'Urgent Attention — Block release' (rules.yaml wording)."""
    return RECOMMENDATIONS.get(str(risk_level).lower(), "")


# ---------------------------------------------------------------------------
# 7. Business rules  (rules.yaml section 8)
# ---------------------------------------------------------------------------
_BUSINESS = RULES.get("business_rules", {}) or {}
BILL_MUST_BE_PAID = bool(_BUSINESS.get("bill_must_be_paid_before_release", True))
DISCHARGE_OK_REQUIRED = bool(_BUSINESS.get("discharge_ok_field_required", True))
AUTO_APPROVE_MAX_RISK_SCORE = int(_BUSINESS.get("auto_approve_max_risk_score", LOW_MAX))
HITL_STANDARD_MAX_RISK_SCORE = int(_BUSINESS.get("hitl_standard_max_risk_score", MEDIUM_MAX))
SLA_SECONDS: dict[str, int] = dict(_BUSINESS.get("sla_seconds", {}))


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]rules_version   :[/cyan1]", rules_version()[:16])
    cprint("[cyan1]Mandatory fields:[/cyan1]", len(MANDATORY_CLINICAL_FIELDS))
    cprint("[cyan1]Prescription    :[/cyan1]", MANDATORY_PRESCRIPTION_FIELDS)
    cprint("[cyan1]Thresholds      :[/cyan1]", f"low<={LOW_MAX}, medium<={MEDIUM_MAX}")
    cprint("[cyan1]Hard guardrails :[/cyan1]", HITL_HARD_GUARDRAILS)
    cprint("[cyan1]Quality         :[/cyan1]",
           {"translation": TRANSLATION_CONFIDENCE_MIN,
            "groundedness": RAG_GROUNDEDNESS_MIN,
            "relevance": RAG_RELEVANCE_MIN})
