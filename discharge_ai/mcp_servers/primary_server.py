"""
discharge_ai/mcp_servers/primary_server.py
==========================================

PRIMARY MCP SERVER - "Clinical Tools Server"
    http://127.0.0.1:8200/clinicaltools   (streamable-http)

This one server demonstrates ALL SIX MCP primitives (spec Table 9):

    Tools        - the 6 clinical tools of Table 7
    Resources    - the 6 resources of Table 1
    Prompts      - the 5 prompt templates of Table 2
    Sampling     - Medical Lang Bridge Tool -> ctx.session.create_message()
    Elicitation  - Clinical Rules Engine Tool -> ctx.elicit()
    Roots        - Clinical Watcher Tool -> ctx.session.list_roots()

Run:
    python -m discharge_ai.mcp_servers.primary_server
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated

import httpx
from mcp.server.fastmcp import Context as mcpContext
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.resources import FileResource, TextResource
from mcp.server.session import ServerSession
from mcp.types import ModelHint, ModelPreferences, PromptMessage, SamplingMessage, TextContent
from pydantic import Field, create_model
from rich import print as cprint

from discharge_ai.common.config import (
    HOST_IP,
    INPUT_ROOT,
    MOCK_EHR_URL,
    OUTPUT_DIR,
    PORT_MCP_PRIMARY,
    PROJECT_ROOT,
    load_prompts,
    load_rules,
)
from discharge_ai.common.documents import (
    is_inside_root,
    list_patient_files,
    list_patient_ids,
    patient_id_from_filename,
    read_document_text,
    read_patient_file_texts,
)
from discharge_ai.common.llm import complete, pick_model_for_hints
from discharge_ai.common.rules import rules_version
from discharge_ai.common.tracing import SpanTimer, langfuse_trace_url
from discharge_ai.mcp_servers.clinical_logic import (
    ABBREVIATIONS,
    check_completeness,
    completeness_flags,
    cross_validate,
    detect_language,
    elicitation_field_types,
    expand_abbreviations,
    merge_records,
    parse_document,
    score_risk,
)

# Create the MCP server (streamable-HTTP transport, as in the course reference)
mcp = FastMCP(
    name="Clinical Tools Server",
    instructions="Primary MCP server of the hospital discharge system. Exposes "
                 "clinical tools, resources and prompts, plus the Sampling, "
                 "Elicitation and Roots primitives.",
    port=PORT_MCP_PRIMARY,
    host=HOST_IP,
    stateless_http=False,
    streamable_http_path="/clinicaltools",
    warn_on_duplicate_tools=True,
    warn_on_duplicate_resources=True,
)

RULES = load_rules()
PROMPTS = load_prompts()
TEMPLATE_PATH = PROJECT_ROOT / "discharge_ai" / "templates" / "report_template.html"

DOC_TYPE_TO_RULE = {
    "doctor_report": "discharge_report",
    "lab_report": "lab_report",
    "bill": "bill",
}


# ===========================================================================
# RESOURCES  (spec Table 1)
# ===========================================================================
completeness_resource = TextResource(
    uri="resource://clinical-rules/completeness",
    name="completeness_rules",
    title="Clinical Completeness Rules",
    description="Mandatory clinical and prescription fields (rules.yaml).",
    text=json.dumps(
        {
            "mandatory_clinical_fields": RULES.get("mandatory_clinical_fields", []),
            "mandatory_prescription_fields": RULES.get("mandatory_prescription_fields", []),
            "rules_version": rules_version(),
        },
        indent=2,
    ),
)
mcp.add_resource(completeness_resource)

cross_validation_resource = TextResource(
    uri="resource://clinical-rules/cross-validation",
    name="cross_validation_rules",
    title="EHR Cross-Validation Rules",
    description="Clinical policies, risk matrix, quality thresholds and business "
                "rules (rules.yaml).",
    text=json.dumps(
        {
            "clinical_validation_policies": RULES.get("clinical_validation_policies", {}),
            "risk_scoring_matrix": RULES.get("risk_scoring_matrix", {}),
            "quality_thresholds": RULES.get("quality_thresholds", {}),
            "business_rules": RULES.get("business_rules", {}),
            "rules_version": rules_version(),
        },
        indent=2,
    ),
)
mcp.add_resource(cross_validation_resource)

abbreviations_resource = TextResource(
    uri="resource://medical-abbreviations",
    name="medical_abbreviations",
    title="Medical Abbreviation Dictionary",
    description="Expansion dictionary used by the Normalizer Agent (BID, PO, QHS, ...).",
    text=json.dumps(ABBREVIATIONS, indent=2),
)
mcp.add_resource(abbreviations_resource)

if TEMPLATE_PATH.exists():
    report_template_resource = FileResource(
        uri="resource://report-template/html",
        path=TEMPLATE_PATH,
        name="report_template_html",
        title="HTML Discharge Summary Template",
        description="HTML template used by the Clinical Insight Reporter Tool.",
        mime_type="text/html",
    )
    mcp.add_resource(report_template_resource)


@mcp.resource(
    uri="resource://discharge-report/{patient_id}",
    name="discharge_report",
    title="Raw Discharge Report",
    description="Raw discharge document text of one patient.",
    mime_type="text/plain",
)
async def discharge_report_resource(patient_id: str) -> str:
    """Raw discharge document text (resource template with a patient id)."""
    files = list_patient_files(patient_id).get("doctor_report", [])
    if not files:
        return f"No discharge report found for {patient_id}."
    return "\n\n".join(read_document_text(path) for path in files)


@mcp.resource(
    uri="resource://lab-report/{patient_id}",
    name="lab_report",
    title="Raw Lab Report",
    description="Raw lab report text of one patient.",
    mime_type="text/plain",
)
async def lab_report_resource(patient_id: str) -> str:
    """Raw lab report text (resource template with a patient id)."""
    files = list_patient_files(patient_id).get("lab_report", [])
    if not files:
        return f"No lab report found for {patient_id}."
    return "\n\n".join(read_document_text(path) for path in files)


# ===========================================================================
# PROMPTS  (spec Table 2 - templates live in configs/prompts.yaml)
# ===========================================================================
def _prompt_text(prompt_name: str, **values) -> str:
    """Fills one template from configs/prompts.yaml with the given values."""
    template = PROMPTS.get(prompt_name, {}).get("template", "")
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


@mcp.prompt(
    name="discharge-extraction-prompt",
    title="Discharge Extraction Prompt",
    description="Asks the LLM to extract structured discharge fields from documents.",
)
def discharge_extraction_prompt(language: str = "English", doc_types: str = "discharge report") -> str:
    """Used by the Clinical Extractor Agent (LangGraph, port 8100)."""
    return _prompt_text("discharge-extraction-prompt", language=language, doc_types=doc_types)


@mcp.prompt(
    name="ehr-cross-validation-prompt",
    title="EHR Cross-Validation Prompt",
    description="Asks the LLM to cross-validate a discharge record against the EHR.",
)
def ehr_cross_validation_prompt(patient_id: str) -> str:
    """Used by the Clinical Validation Agent (LangGraph, port 8101)."""
    return _prompt_text("ehr-cross-validation-prompt", patient_id=patient_id)


@mcp.prompt(
    name="abbreviation-normalization-prompt",
    title="Abbreviation Normalization Prompt",
    description="Asks the LLM to translate to English and expand abbreviations.",
)
def abbreviation_normalization_prompt(source_language: str = "English") -> str:
    """Used by the Clinical Normalizer Agent (LangGraph, port 8102)."""
    return _prompt_text("abbreviation-normalization-prompt", source_language=source_language)


@mcp.prompt(
    name="summary-generation-prompt",
    title="Summary Generation Prompt",
    description="Asks the LLM for a patient-friendly discharge summary.",
)
def summary_generation_prompt(risk_level: str = "Low", audience: str = "patient") -> PromptMessage:
    """Used by the Discharge Summary Generator Agent (Google ADK, port 8104)."""
    content = _prompt_text("summary-generation-prompt", risk_level=risk_level, audience=audience)
    return PromptMessage(role="user", content=TextContent(type="text", text=content))


@mcp.prompt(
    name="rag-answer-prompt",
    title="RAG Answer Prompt",
    description="Grounded answering prompt for the Agno RAG Generation Agent.",
)
def rag_answer_prompt(context_length: str = "4000", context: str = "", question: str = "") -> str:
    """Used by the Agno RAG Generation Agent (port 8105) - never hardcoded there."""
    return _prompt_text("rag-answer-prompt", context_length=context_length,
                        context=context, question=question)


# ===========================================================================
# TOOLS  (spec Table 7)
# ===========================================================================

# --- 1. Clinical Watcher Tool  (Tool + ROOTS) ------------------------------
@mcp.tool(
    name="clinical_watcher_tool",
    title="Clinical Watcher Tool",
    description="Detects new discharge files inside the Roots-scoped workspace.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": False},
)
async def clinical_watcher_tool(
    ctx: mcpContext[ServerSession, None],
    patient_id: Annotated[str | None, "optional patient id filter"] = None,
) -> dict:
    """
    Lists the discharge documents that are waiting to be processed.

    ROOTS primitive: the folder is NOT passed as a parameter. The tool asks the
    connected agent for its declared roots with ctx.session.list_roots() and
    only reads inside them (path-traversal prevention with Path.relative_to()).
    """
    trace_id = f"watcher-{datetime.now().strftime('%H%M%S')}"
    with SpanTimer(trace_id, "tool", "clinical_watcher_tool") as span:
        span.inputs = {"patient_id": patient_id}

        # --- ask the client which folders we are allowed to look at ---------
        allowed_roots: list[str] = []
        try:
            roots_result = await ctx.session.list_roots()
            allowed_roots = [str(root.uri) for root in roots_result.roots]
            await ctx.info(f"Roots declared by the agent: {allowed_roots}")
        except Exception as error:      # noqa: BLE001 - client may not send roots
            await ctx.warning(f"No roots from client ({error}); using the server default root")

        root_paths = []
        for uri in allowed_roots:
            path = Path(uri.replace("file://", ""))
            root_paths.append(path if path.is_absolute() else INPUT_ROOT)
        if not root_paths:
            root_paths = [INPUT_ROOT]

        # --- collect the files, rejecting anything outside the root ---------
        discovered, rejected = [], []
        for root in root_paths:
            for file_path in sorted(root.rglob("*")):
                if file_path.is_dir() or file_path.name.endswith(".ocr.txt"):
                    continue
                if not is_inside_root(file_path, INPUT_ROOT):
                    rejected.append(str(file_path))     # path traversal blocked
                    continue
                file_patient = patient_id_from_filename(file_path)
                if not file_patient:
                    continue
                if patient_id and file_patient != patient_id:
                    continue
                discovered.append({
                    "patient_id": file_patient,
                    "file_name": file_path.name,
                    "doc_type": file_path.parent.name,
                    "format": file_path.suffix.lstrip("."),
                    "size_bytes": file_path.stat().st_size,
                })

        result = {
            "roots_declared": allowed_roots or [f"file://{INPUT_ROOT}"],
            "root_used": [str(path) for path in root_paths],
            "new_documents": discovered,
            "document_count": len(discovered),
            "patients": sorted({doc["patient_id"] for doc in discovered}),
            "rejected_outside_root": rejected,
        }
        span.outputs = {"document_count": len(discovered), "patients": result["patients"]}
    return result


# --- 2. Clinical Data Harvester Tool  (Tool) -------------------------------
@mcp.tool(
    name="clinical_data_harvester_tool",
    title="Clinical Data Harvester Tool",
    description="Extracts text, tables and structured fields from clinical documents.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": False},
)
async def clinical_data_harvester_tool(
    patient_id: Annotated[str, "patient id, e.g. P1019"],
) -> dict:
    """
    Reads every document of one patient (txt / json / pdf+OCR / png+OCR),
    detects the language and pulls out the structured fields.
    """
    trace_id = f"harvester-{patient_id}"
    with SpanTimer(trace_id, "tool", "clinical_data_harvester_tool") as span:
        span.inputs = {"patient_id": patient_id}

        documents, records = [], []
        for entry in read_patient_file_texts(patient_id):
            record = parse_document(entry["text"], entry["doc_type"])
            records.append(record)
            documents.append({
                "doc_type": entry["doc_type"],
                "file_name": entry["file_name"],
                "format": entry["format"],
                "language": record.get("language", "en"),
                "characters": len(entry["text"]),
                "raw_text": entry["text"],
                "structured": record,
            })

        merged = merge_records(records)
        result = {
            "patient_id": patient_id,
            "document_count": len(documents),
            "documents": documents,
            "merged_record": merged,
            "languages": sorted({doc["language"] for doc in documents}),
        }
        span.outputs = {"document_count": len(documents), "languages": result["languages"]}
    return result


def _translation_confidence(text: str, source_language: str,
                            source_length: int) -> tuple[float, str]:
    """
    Pulls the 'translation_confidence: 0.95' line out of the model answer.
    Returns (confidence, text_without_that_line).
    """
    if source_language == "en":
        return 1.0, text

    match = re.search(r"translation[_ ]confidence\D{0,4}([01](?:\.\d+)?)", text or "",
                      re.IGNORECASE)
    if match:
        confidence = round(min(1.0, max(0.0, float(match.group(1)))), 2)
        cleaned = re.sub(r"\n?.*translation[_ ]confidence.*", "", text,
                         flags=re.IGNORECASE).strip()
        return confidence, cleaned

    # No score from the model: a translation is never treated as certain
    ratio = len(text or "") / max(source_length, 1)
    return round(min(0.9, max(0.6, 0.6 + 0.3 * min(ratio, 1.0))), 2), text


# --- 3. Medical Lang Bridge Tool  (Tool + SAMPLING) ------------------------
@mcp.tool(
    name="medical_lang_bridge_tool",
    title="Medical Lang Bridge Tool",
    description="Translates clinical text to English and expands medical abbreviations.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": False, "openWorldHint": False},
)
async def medical_lang_bridge_tool(
    ctx: mcpContext[ServerSession, None],
    text: Annotated[str, "clinical text to translate"],
    source_language: Annotated[str, "iso code of the source language"] = "auto",
) -> dict:
    """
    SAMPLING primitive: the server does NOT own an LLM. It sends a sampling
    request (ctx.session.create_message) with ModelPreferences hints back to the
    calling agent, which runs the model through LiteLLM and returns the text.
    """
    trace_id = f"langbridge-{datetime.now().strftime('%H%M%S')}"
    with SpanTimer(trace_id, "sampling", "medical_lang_bridge_tool") as span:
        if source_language in ("auto", "", None):
            source_language = detect_language(text)
        span.inputs = {"source_language": source_language, "chars": len(text or "")}

        instruction = _prompt_text("abbreviation-normalization-prompt",
                                   source_language=source_language)
        sampling_prompt = f"{instruction}\n\nTEXT:\n{text}"

        # Model hints: nova-lite for multilingual text, command-r-plus for English
        hints = ([ModelHint(name="nova-lite")] if source_language != "en"
                 else [ModelHint(name="command-r-plus"), ModelHint(name="nova-lite")])
        preferences = ModelPreferences(hints=hints, costPriority=0.3,
                                       speedPriority=0.6, intelligencePriority=0.8)

        translated, model_used, sampling_used = "", "", False
        try:
            sampling_result = await ctx.session.create_message(
                messages=[SamplingMessage(
                    role="user",
                    content=TextContent(type="text", text=sampling_prompt),
                )],
                max_tokens=2000,
                temperature=0.0,
                system_prompt="You are a clinical translator. Answer with the "
                              "English text only.",
                model_preferences=preferences,
            )
            translated = getattr(sampling_result.content, "text", "")
            model_used = sampling_result.model
            sampling_used = True
        except Exception as error:      # noqa: BLE001 - client without sampling support
            await ctx.warning(f"Sampling not available ({error}); using the server LLM")
            model_used = pick_model_for_hints([hint.name for hint in hints])
            translated = complete(sampling_prompt, model=model_used)

        # Expand the abbreviations that the LLM may have left behind
        english_text = expand_abbreviations(translated or text)

        # The prompt asks the model for its own translation_confidence; use it
        # when it is there, otherwise fall back to a length based estimate.
        confidence, english_text = _translation_confidence(
            english_text, source_language, len(text or "")
        )

        result = {
            "source_language": source_language,
            "english_text": english_text,
            "translation_confidence": confidence,
            "sampling_used": sampling_used,
            "model_used": model_used,
            "model_hints_sent": [hint.name for hint in hints],
        }
        span.outputs = {"confidence": confidence, "sampling_used": sampling_used,
                        "model_used": model_used}
    return result


# --- 4. Clinical Rules Engine Tool  (Tool + ELICITATION) -------------------
@mcp.tool(
    name="clinical_rules_engine_tool",
    title="Clinical Rules Engine Tool",
    description="Validates completeness and elicits missing fields from the reviewer.",
    annotations={"readOnlyHint": False, "destructiveHint": False,
                 "idempotentHint": False, "openWorldHint": False},
)
async def clinical_rules_engine_tool(
    ctx: mcpContext[ServerSession, None],
    patient_id: Annotated[str, "patient id, e.g. P1019"],
    record_json: Annotated[str, "extracted record as a JSON string"] = "",
    doc_type: Annotated[str, "discharge_report | lab_report | bill"] = "discharge_report",
) -> dict:
    """
    ELICITATION primitive: blocking gaps stop the pipeline, but for the
    non-blocking gaps the tool builds a Pydantic schema on the fly and calls
    ctx.elicit(). All three outcomes are handled: accept / decline / cancel.
    """
    trace_id = f"rules-{patient_id}"
    with SpanTimer(trace_id, "elicitation", "clinical_rules_engine_tool") as span:
        span.inputs = {"patient_id": patient_id, "doc_type": doc_type}

        # Use the record we were given, or harvest it ourselves
        record = json.loads(record_json) if record_json.strip() else {}
        if not record:      # no record given -> read the documents ourselves
            harvested = await clinical_data_harvester_tool(patient_id)
            record = harvested["merged_record"]

        completeness = check_completeness(record, doc_type)
        elicited_values: dict = {}
        elicitation_action = "not_needed"

        if completeness["missing_optional"]:
            field_types = elicitation_field_types(completeness["missing_optional"])
            python_types = {"integer": int, "number": float, "boolean": bool}

            # Build the Pydantic schema for exactly the fields that are missing
            schema_fields = {
                field: (python_types.get(type_name, str) | None,
                        Field(default=None, description=f"Missing {field}"))
                for field, type_name in field_types.items()
            }
            ElicitSchema = create_model("MissingFieldsSchema", **schema_fields)

            message = (f"Patient {patient_id}: please fill the missing "
                       f"{doc_type} fields: {', '.join(completeness['missing_optional'])}")
            try:
                elicit_result = await ctx.elicit(message=message, schema=ElicitSchema)
                elicitation_action = elicit_result.action

                if elicit_result.action == "accept" and elicit_result.data:
                    elicited_values = {
                        key: value
                        for key, value in elicit_result.data.model_dump().items()
                        if value not in (None, "")
                    }
                    record.update(elicited_values)          # accept -> continue
                elif elicit_result.action == "decline":
                    await ctx.info("Reviewer declined - fields stay unresolved (HITL)")
                else:
                    await ctx.info("Reviewer cancelled - the case is escalated")
            except Exception as error:      # noqa: BLE001 - client without elicitation
                await ctx.warning(f"Elicitation not available ({error})")
                elicitation_action = "unavailable"

        # Re-check after the reviewer filled fields in
        completeness_after = check_completeness(record, doc_type)

        # Spec Table 3 covers three document types, not only the discharge
        # report. The lab report and the bill are checked against their own
        # field lists - but only for a patient who actually has that document,
        # so a discharge without labs is not blocked for missing lab values.
        supporting = {}
        present = {kind for kind, files in list_patient_files(patient_id).items()
                   if files}
        for other in ("lab_report", "bill"):
            if other in present:
                supporting[other] = check_completeness(record, other)
                completeness_after["missing_blocking"] += [
                    f"{other.replace('_', ' ')}: {field}"
                    for field in supporting[other]["missing_blocking"]
                ]
        completeness_after["blocked"] = bool(completeness_after["missing_blocking"])

        result = {
            "patient_id": patient_id,
            "doc_type": doc_type,
            "completeness_before": completeness,
            "completeness_after": completeness_after,
            "supporting_documents": supporting,
            "elicitation_action": elicitation_action,
            "elicited_values": elicited_values,
            "blocked": completeness_after["blocked"],
            "hitl_required": (completeness_after["blocked"]
                              or elicitation_action in ("decline", "cancel")),
            "record": record,
        }
        span.outputs = {"elicitation_action": elicitation_action,
                        "blocked": result["blocked"],
                        "completeness_score": completeness_after["completeness_score"]}
    return result


# --- 5. EHR Validation Tool  (Tool) ----------------------------------------
@mcp.tool(
    name="ehr_validation_tool",
    title="EHR Validation Tool",
    description="Cross-checks a discharge record against the Mock EHR REST API.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": True},
)
async def ehr_validation_tool(
    patient_id: Annotated[str, "patient id, e.g. P1019"],
    record_json: Annotated[str, "extracted record as a JSON string"] = "",
) -> dict:
    """
    Calls the Mock EHR (port 8050) and applies the seven cross-validation
    rules of Table 4, then scores the case with the rules.yaml risk model.
    """
    trace_id = f"ehrval-{patient_id}"
    with SpanTimer(trace_id, "tool", "ehr_validation_tool") as span:
        span.inputs = {"patient_id": patient_id}

        record = json.loads(record_json) if record_json.strip() else {}
        if not record:      # no record given -> read the documents ourselves
            harvested = await clinical_data_harvester_tool(patient_id)
            record = harvested["merged_record"]

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(f"{MOCK_EHR_URL}/ehr/{patient_id}")
                response.raise_for_status()
                ehr = response.json()
        except Exception as error:      # noqa: BLE001
            span.outputs = {"error": str(error)}
            return {"patient_id": patient_id, "error": f"Mock EHR not reachable: {error}",
                    "issues": [], "risk": {}}

        issues = cross_validate(record, ehr)
        has_blocking = any(issue["action"] == "Block discharge" for issue in issues)

        # The completeness gaps carry their own weights in the risk matrix, so
        # they are scored together with the cross-validation flags.
        flags = [issue["flag"] for issue in issues] + completeness_flags(record)
        risk = score_risk(flags, has_blocking)

        result = {
            "patient_id": patient_id,
            "ehr_snapshot": {
                "allergies": ehr.get("allergies", []),
                "medication_orders": ehr.get("medications", []),
                "care_plan": ehr.get("care_plan", {}),
                "abnormal_labs": [lab for lab in ehr.get("labs", []) if lab.get("abnormal")],
            },
            "issues": issues,
            "critical_issues": [i for i in issues if i["severity"] == "Critical"],
            "risk": risk,
            "discharge_blocked": risk["discharge_blocked"],
        }
        span.outputs = {"issue_count": len(issues), "risk_level": risk["risk_level"],
                        "discharge_blocked": risk["discharge_blocked"]}
    return result


# --- 6. Clinical Insight Reporter Tool  (Tool + RESOURCES) -----------------
@mcp.tool(
    name="clinical_insight_reporter_tool",
    title="Clinical Insight Reporter Tool",
    description="Generates the JSON and HTML discharge audit / risk report.",
    annotations={"readOnlyHint": False, "destructiveHint": False,
                 "idempotentHint": False, "openWorldHint": False},
)
async def clinical_insight_reporter_tool(
    ctx: mcpContext[ServerSession, None],
    patient_id: Annotated[str, "patient id, e.g. P1019"],
    validation_json: Annotated[str, "output of ehr_validation_tool as JSON"] = "",
    completeness_json: Annotated[str, "output of clinical_rules_engine_tool as JSON"] = "",
    trace_id: Annotated[str, "LangFuse end-to-end trace id"] = "",
    translation_confidence: Annotated[float, "confidence of the translation step"] = 1.0,
) -> dict:
    """
    Builds the audit report (spec 2.5). The HTML skeleton is read through the
    RESOURCES primitive: ctx.read_resource("resource://report-template/html").
    Both files are written to data/output/.
    """
    with SpanTimer(trace_id or f"report-{patient_id}", "tool",
                   "clinical_insight_reporter_tool") as span:
        span.inputs = {"patient_id": patient_id}

        validation = json.loads(validation_json) if validation_json.strip() else \
            await ehr_validation_tool(patient_id)
        completeness = json.loads(completeness_json) if completeness_json.strip() else {}

        record = completeness.get("record", {})
        if not record:
            harvested = await clinical_data_harvester_tool(patient_id)
            record = harvested["merged_record"]

        completeness_after = completeness.get("completeness_after") or \
            check_completeness(record, "discharge_report")
        risk = validation.get("risk", {})
        issues = validation.get("issues", [])

        report = {
            "patient_id": patient_id,
            "patient_name": record.get("patient_name", ""),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            # rules.yaml header: stamp the file hash for compliance reproducibility
            "rules_version": rules_version(),
            "missing_fields": completeness_after.get("missing_fields", []),
            "missing_blocking": completeness_after.get("missing_blocking", []),
            "missing_optional": completeness_after.get("missing_optional", []),
            "prescription_completeness": completeness_after.get(
                "prescription_completeness", {}),
            "completeness_score": completeness_after.get("completeness_score", 0),
            "ehr_discrepancies": issues,
            "medication_conflicts": [i for i in issues
                                     if i["rule_id"] == "allergy_contradiction_check"],
            "translation_confidence": translation_confidence,
            "risk_level": risk.get("risk_level", "Unknown"),
            "risk_score": risk.get("risk_score", 0),
            "risk_flags": risk.get("flags", []),
            "hitl_hard_guardrails": risk.get("hard_stops", []),
            "recommendation": risk.get("recommendation", "Edit"),
            "recommended_action": risk.get("action", ""),
            "sla_seconds": risk.get("sla_seconds"),
            "discharge_blocked": risk.get("discharge_blocked", True),
            "bill_amount": record.get("total_amount", ""),
            "payment_status": record.get("payment_status", ""),
            "language": record.get("language", "en"),
            "audit_trail": {
                "trace_id": trace_id,
                "langfuse_url": langfuse_trace_url(trace_id) if trace_id else "",
            },
            "medications": record.get("medications", []),
        }

        # --- HTML report from the MCP resource template ---------------------
        template = ""
        try:
            contents = await ctx.read_resource("resource://report-template/html")
            for block in contents:
                template = getattr(block, "content", "") or ""
                if template:
                    break
        except Exception as error:      # noqa: BLE001
            await ctx.warning(f"Could not read the HTML template resource: {error}")
        if not template and TEMPLATE_PATH.exists():
            template = TEMPLATE_PATH.read_text(encoding="utf-8")

        issue_rows = "".join(
            f"<tr><td>{i['rule_id']}</td><td class='{i['severity']}'>{i['severity']}</td>"
            f"<td>{i['description']}</td><td>{i['action']}</td></tr>"
            for i in issues
        ) or "<tr><td colspan='4'>No cross-validation issues found.</td></tr>"

        medication_rows = "".join(
            f"<tr><td>{med.get('sl_no', '')}</td><td>{med.get('medicine_name', '')}</td>"
            f"<td>{med.get('strength', '')}</td><td>{med.get('frequency', '')}</td>"
            f"<td>{med.get('route', '')}</td><td>{med.get('period', '')}</td></tr>"
            for med in report["medications"] if isinstance(med, dict)
        ) or "<tr><td colspan='6'>No medications extracted.</td></tr>"

        html = template
        for key, value in {
            "patient_id": patient_id,
            "patient_name": report["patient_name"],
            "risk_level": report["risk_level"],
            "risk_score": report["risk_score"],
            "recommendation": report["recommendation"],
            "discharge_blocked": report["discharge_blocked"],
            "completeness_score": report["completeness_score"],
            "missing_blocking": ", ".join(report["missing_blocking"]) or "none",
            "missing_optional": ", ".join(report["missing_optional"]) or "none",
            "issue_rows": issue_rows,
            "medication_rows": medication_rows,
            "total_amount": report["bill_amount"],
            "payment_status": report["payment_status"],
            "language": report["language"],
            "translation_confidence": report["translation_confidence"],
            "trace_id": trace_id or "-",
            "trace_url": report["audit_trail"]["langfuse_url"] or "-",
            "generated_at": report["generated_at"],
            "rules_version": report["rules_version"],
        }.items():
            html = html.replace("{{" + key + "}}", str(value))

        json_path = OUTPUT_DIR / f"{patient_id}_audit_report.json"
        html_path = OUTPUT_DIR / f"{patient_id}_audit_report.html"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                             encoding="utf-8")
        html_path.write_text(html, encoding="utf-8")

        report["json_report_path"] = str(json_path)
        report["html_report_path"] = str(html_path)
        span.outputs = {"risk_level": report["risk_level"],
                        "json_report_path": str(json_path)}
    return report


# ===========================================================================
def main():
    """Entry point for the direct execution server."""
    cprint(f"[cyan1]Primary MCP Server (Clinical Tools) on "
           f"http://{HOST_IP}:{PORT_MCP_PRIMARY}/clinicaltools[/cyan1]")
    cprint(f"[green_yellow]Patients available:[/green_yellow] {list_patient_ids()}")
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
