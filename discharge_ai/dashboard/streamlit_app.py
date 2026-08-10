"""
discharge_ai/dashboard/streamlit_app.py
=======================================

HITL Dashboard - Streamlit (spec Table 13) - http://127.0.0.1:8501

Layout:
    top navigation bar  - the pages
    left context rail   - document upload, patient picker, live case status
    main area           - one page at a time

    1. Documents  - what paperwork arrived, in which language, key details
    2. Validation - the verdict, the HTML audit report, what to do about it
    3. Review     - correct the data, answer the elicitation, record a decision
    4. Ask        - Q&A over the discharge records, with session memory
    5. Summary    - the patient-friendly summary and the exports
    6. Heat map   - the risk of every patient in the ward, hottest first

Everything a clinician needs is on the surface; the developer detail (traces,
spans, agent ports, raw records) lives behind "Technical details" expanders.
Colours come from Streamlit's own theme primitives, so the dashboard follows
whichever theme the user has chosen - nothing is hard-coded light or dark.

Every page talks to the A2A agents; the local parser is only used to preview a
document before the pipeline has run.

Run:
    streamlit run discharge_ai/dashboard/streamlit_app.py --server.port 8501
"""

import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

# `streamlit run` puts THIS file's folder on sys.path, not the project root, so
# `import discharge_ai` would fail. Add the project root before our own imports.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st        # noqa: E402 - after the sys.path fix above
import streamlit.components.v1 as components        # noqa: E402

from discharge_ai.agents.a2a_common import (  # noqa: E402
    parse_final_json,
    send_message,
    send_message_streaming,
)
from discharge_ai.common.config import (  # noqa: E402
    DOC_TYPE_FOLDERS,
    OUTPUT_DIR,
    load_a2a_servers,
)
from discharge_ai.common.documents import (  # noqa: E402
    SUPPORTED_UPLOAD_FORMATS,
    guess_doc_type,
    list_patient_ids,
    read_patient_file_texts,
    save_uploaded_document,
)
from discharge_ai.common.guardrails import GuardrailManager  # noqa: E402
from discharge_ai.common.hitl import (  # noqa: E402
    read_feedback,
    save_feedback,
    summary_release_gate,
)
from discharge_ai.common.mcp_client import (  # noqa: E402
    call_mcp_tool,
    read_elicitation_answer,
    save_elicitation_answer,
)
from discharge_ai.common.rules import record_keys  # noqa: E402
from discharge_ai.common.tracing import langfuse_trace_url, read_trace  # noqa: E402
from discharge_ai.dashboard.pdf_export import summary_to_pdf  # noqa: E402
from discharge_ai.mcp_servers.clinical_logic import (  # noqa: E402
    canonical_med_name,
    check_completeness,
    detect_language,
    merge_records,
    parse_document,
)

A2A = load_a2a_servers()
GUARDRAILS = GuardrailManager()

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "es": "Spanish",
                  "de": "German", "nl": "Dutch", "fr": "French"}

# Streamlit's own semantic colours - they are resolved per theme, so a badge
# stays readable in light mode and in dark mode.
RISK_COLOUR = {"Low": "green", "Medium": "orange", "High": "red"}
SEVERITY_COLOUR = {"Critical": "red", "Warning": "orange"}
DECISION_COLOUR = {"Approve": "green", "Edit": "orange", "Reject": "red"}

DOC_TYPE_LABEL = {"doctor_report": "Discharge letter", "lab_report": "Lab report",
                  "bill": "Hospital bill",
                  "reviewer_correction": "Reviewer correction"}
DOC_TYPE_ICON = {"doctor_report": ":material/clinical_notes:",
                 "lab_report": ":material/science:",
                 "bill": ":material/receipt_long:",
                 "reviewer_correction": ":material/edit_note:"}

st.set_page_config(page_title="Discharge AI", page_icon="🏥", layout="wide")

# Only layout lives in CSS - no colours, so the user's theme stays in charge.
st.markdown(
    """
    <style>
      [data-testid="stMain"] .block-container { padding-top: 2.4rem; }
      /* A calmer rhythm between the cards */
      [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 0.6rem; }
      /* Clinicians do not deploy anything */
      [data-testid="stAppDeployButton"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def run_async(coroutine):
    """Streamlit is synchronous, our A2A client is not."""
    return asyncio.run(coroutine)


def call_agent(agent_key: str, message: str) -> dict:
    """One non-streaming A2A call, JSON decoded."""
    answer = run_async(send_message(A2A[agent_key], message))
    try:
        return json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return {"text": answer}


def get_state(key: str, default=None):
    return st.session_state.get(key, default)


def current_patient() -> str:
    return st.session_state.get("patient", "")


@st.cache_data(show_spinner=False)
def patient_documents(patient_id: str) -> list[dict]:
    """The document files of one patient (cached so the tabs stay fast)."""
    return read_patient_file_texts(patient_id)


@st.cache_data(show_spinner=False)
def preview_record(patient_id: str) -> dict:
    """Local preview of the merged record, used before the pipeline has run."""
    records = [parse_document(entry["text"], entry["doc_type"])
               for entry in patient_documents(patient_id)]
    return merge_records(records)


def record_for(patient_id: str) -> dict:
    """The extracted record if the pipeline ran, otherwise the local preview."""
    extraction = get_state(f"extraction-{patient_id}", {}) or {}
    return extraction.get("record") or preview_record(patient_id)


def show(value) -> str:
    """Any parsed value as one readable string ('—' when it is empty)."""
    if value is None or value == "" or value == [] or value == {}:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, list):
        parts = [show(item) for item in value if item not in (None, "")]
        return "\n".join(f"- {part.lstrip('- ')}" for part in parts) or "—"
    if isinstance(value, dict):
        return ", ".join(f"{key}: {val}" for key, val in value.items())
    return str(value)


def first_of(record: dict, *keys):
    """The first key of the record that actually holds something."""
    for key in keys:
        value = record.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def field_rows(container, rows: list[tuple[str, object]], columns: int = 2) -> None:
    """A compact label / value grid that reads like a form."""
    cells = container.columns(columns)
    for index, (label, value) in enumerate(rows):
        with cells[index % columns]:
            st.caption(label)
            st.markdown(show(value))


def medication_rows(record: dict) -> list[dict]:
    return [med for med in (record.get("medications") or []) if isinstance(med, dict)]


def text_cell(value) -> str:
    """
    One prescription cell as text. st.data_editor infers the column type from
    the data, so a single numeric `total_quantity` would turn the whole column
    numeric and clash with its TextColumn config.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        return ", ".join(f"{key}: {val}" for key, val in value.items())
    return str(value)


def row_number(value, default: int) -> int:
    """`sl_no` as an int - the documents sometimes write it as '1' or '1.'."""
    try:
        return int(str(value).strip().rstrip("."))
    except (TypeError, ValueError):
        return default


def medicines_in_findings(medicines: list[dict], issues: list[dict]) -> set[int]:
    """
    The `sl_no` of every medicine a cross-validation finding talks about.

    The findings name the drug inside their description ("Prescribed amoxicillin
    conflicts with the documented Penicillin allergy") and the discharge note may
    spell it in another language, so both sides are canonicalised before they are
    compared - 'Amoxicilline' and 'amoxicillin' are the same medicine.
    """
    text = " ".join(str(issue.get("description", "")) for issue in issues or []).lower()
    if not text.strip():
        return set()

    flagged = set()
    for index, med in enumerate(medicines):
        name = str(med.get("medicine_name") or med.get("name") or "")
        canonical = canonical_med_name(name)
        plain = name.split("(")[0].strip().lower()
        if (canonical and canonical in text) or (len(plain) > 3 and plain in text):
            flagged.add(row_number(med.get("sl_no"), index + 1))
    return flagged


def merge_medicine_edits(medicines: list[dict], shown: set[int],
                         edited: list[dict]) -> list[dict]:
    """
    Puts an edited subset of the prescription back into the full list.

    The table can show only the flagged rows, so the rows the reviewer never saw
    have to survive untouched, a row they deleted has to disappear, and a row
    they added has to be kept - otherwise re-running the check would silently
    drop the rest of the prescription.
    """
    edited_by_sl, added = {}, []
    for row in edited:
        sl_no = row_number(row.get("sl_no"), -1)
        if sl_no in shown and sl_no not in edited_by_sl:
            edited_by_sl[sl_no] = row
        else:
            added.append(row)

    merged = []
    for index, med in enumerate(medicines):
        sl_no = row_number(med.get("sl_no"), index + 1)
        if sl_no not in shown:
            merged.append(med)                          # never shown - untouched
        elif sl_no in edited_by_sl:
            merged.append({**med, **edited_by_sl[sl_no]})
        # a shown row that did not come back was deleted by the reviewer
    return merged + added


def saved_answer_for(saved: dict, field: str) -> str:
    """
    An answer the reviewer saved earlier, under whichever spelling it was
    stored: rules.yaml says `follow_up_appointment`, the parser writes
    `follow_up_appointments`.
    """
    for key in record_keys(field):
        if saved.get(key) not in (None, ""):
            return str(saved[key])
    return ""


def risk_of(patient_id: str) -> dict:
    validation = get_state(f"validation-{patient_id}", {}) or {}
    return validation.get("risk", {}) or {}


# ---------------------------------------------------------------------------
# Header - the same case context on every page
# ---------------------------------------------------------------------------
def render_header() -> None:
    patient_id = current_patient()
    if not patient_id:
        return

    record = record_for(patient_id)
    risk = risk_of(patient_id)
    name = first_of(record, "patient_name") or "Name not documented"

    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.markdown(f"### {name}")
        age = first_of(record, "age")
        gender = first_of(record, "gender", "sex")
        details = " · ".join(str(part) for part in (
            patient_id,
            f"{age} years" if age else None,
            gender,
            f"Ward {record.get('ward')}" if record.get("ward") else None,
        ) if part)
        st.caption(details)

    with right:
        chips = st.container(horizontal=True, horizontal_alignment="right")
        level = risk.get("risk_level")
        if level:
            chips.badge(f"{level} risk", color=RISK_COLOUR.get(level, "gray"),
                        icon=":material/monitoring:")
        if risk.get("discharge_blocked"):
            chips.badge("Discharge blocked", color="red", icon=":material/block:")
        elif risk:
            chips.badge("Ready to release", color="green",
                        icon=":material/check_circle:")
        feedback = read_feedback(patient_id)
        decision = feedback.get("decision")
        if decision:
            # An approval that overrode a block is not the same thing as a
            # clean approval, and the header is where that has to be visible.
            override = feedback.get("override_of_blocked_discharge")
            chips.badge(f"Reviewer: {decision}" + (" (override)" if override else ""),
                        color="orange" if override
                        else DECISION_COLOUR.get(decision, "gray"),
                        icon=":material/gpp_maybe:" if override
                        else ":material/person:")

    st.divider()


# ---------------------------------------------------------------------------
# Left context rail
# ---------------------------------------------------------------------------
def reindex_documents() -> str:
    """
    Rebuilds the FAISS index after new paperwork arrived. The RAG agent notices
    that the index on disk is newer than the one it holds and reloads it, so
    the Ask page can answer about an uploaded document straight away.
    """
    from discharge_ai.agents.rag_qa.vector_store import build_index

    store = build_index(force=True)
    chunks = len(store.docstore._dict) if hasattr(store, "docstore") else 0
    return f"{chunks} chunks indexed"


def render_upload_panel() -> None:
    """
    New paperwork is written into Data/incoming, the single folder every agent
    reads from, so an uploaded document runs through exactly the same pipeline
    as the files that shipped with the demo - no separate code path.
    """
    with st.expander("Add documents", icon=":material/upload_file:"):
        doc_type = st.selectbox(
            "Document type", ["auto"] + list(DOC_TYPE_FOLDERS),
            format_func=lambda key: ("Detect from the file name" if key == "auto"
                                     else DOC_TYPE_LABEL.get(key, key)),
            key="upload_doc_type",
            help="A discharge arrives as a set, so each file is typed on its "
                 "own: '…_labs' is a lab report, '…_bill' a bill, anything "
                 "else the discharge letter. Pick a type to override that.",
        )
        patient_hint = st.text_input(
            "Patient id", value=current_patient(), placeholder="P1025",
            key="upload_patient_id",
            help="Used when the file name does not already start with one.",
        )
        uploads = st.file_uploader(
            "Files", accept_multiple_files=True, key="upload_files",
            type=[suffix.lstrip(".") for suffix in SUPPORTED_UPLOAD_FORMATS],
            help="Text and JSON are read directly. A PDF is read with pdftotext "
                 "and a scan with tesseract; if neither is installed, upload the "
                 "matching '<file>.ocr.txt' as well.",
        )

        if st.button("Add to the records", type="primary", width="stretch",
                     icon=":material/library_add:", disabled=not uploads):
            saved, failed, notes = [], [], []
            for upload in uploads:
                kind = (guess_doc_type(upload.name) if doc_type == "auto"
                        else doc_type)
                result = save_uploaded_document(upload.name, upload.getvalue(),
                                                kind, patient_hint)
                (saved if result["ok"] else failed).append(result)
                if result.get("note"):
                    notes.append(result["note"])

            for result in failed:
                st.error(result["note"], icon=":material/error:")
            for note in notes:
                st.warning(note, icon=":material/document_scanner:")

            if saved:
                # The document previews are cached per patient - a new file for
                # a patient already on screen would otherwise stay invisible.
                patient_documents.clear()
                preview_record.clear()
                with st.spinner("Indexing the new documents…"):
                    try:
                        filed = ", ".join(
                            f"{result['file_name']} → "
                            f"{DOC_TYPE_LABEL.get(result['doc_type'], result['doc_type'])}"
                            for result in saved
                        )
                        st.session_state["upload_result"] = (
                            f"Added {len(saved)} document(s) for "
                            f"{saved[0]['patient_id']} ({filed}) — "
                            f"{reindex_documents()}."
                        )
                    except Exception as error:      # noqa: BLE001
                        st.session_state["upload_result"] = (
                            f"Added {len(saved)} document(s), but the Q&A index "
                            f"could not be rebuilt ({error}). The safety check "
                            f"works; re-index from the Ask page later."
                        )
                st.session_state["patient"] = saved[0]["patient_id"]
                st.rerun()

        if st.session_state.get("upload_result"):
            st.success(st.session_state.pop("upload_result"),
                       icon=":material/check_circle:")


def render_context_rail(patients: list[str]) -> None:
    with st.sidebar:
        st.markdown("#### 🏥 Discharge AI")
        st.caption("St. Marian Regional Medical Center")

        render_upload_panel()

        if not patients:
            st.warning("No patient documents found in `Data/incoming` — "
                       "add one above to get started.")
            return

        st.selectbox("Patient", patients, key="patient",
                     help="Every page below shows this patient.")

        patient_id = current_patient()
        risk = risk_of(patient_id)
        validation = get_state(f"validation-{patient_id}", {}) or {}

        st.markdown("###### Case status")
        with st.container(border=True):
            if not validation:
                st.caption("Not checked yet")
                st.markdown("Run the safety check to see the risk level.")
            else:
                level = risk.get("risk_level", "?")
                st.badge(f"{level} risk", color=RISK_COLOUR.get(level, "gray"),
                         width="stretch")
                score = validation.get("completeness_score")
                st.caption(f"Records complete: **{score if score is not None else '—'} %**")
                issues = validation.get("issues", [])
                critical = len([i for i in issues if i.get("severity") == "Critical"])
                st.caption(f"Findings: **{len(issues)}** ({critical} critical)")
                st.caption(f"Recommendation: **{risk.get('recommendation', '—')}**")

            gate = summary_release_gate(patient_id, risk)
            st.caption("Discharge summary: "
                       + ("**released**" if gate["allowed"] else "**on hold**"))

        if st.button("Run the safety check", type="primary", width="stretch",
                     icon=":material/play_arrow:"):
            run_full_check(patient_id)
            st.rerun()

        st.caption("Extract → translate → validate against the hospital record.")

        with st.expander("Technical details"):
            st.caption("Agent services (A2A)")
            for name, url in A2A.items():
                st.caption(f"• {name.replace('_', ' ')} — port {url.split(':')[-1]}")
            trace_id = validation.get("trace_id", "")
            if trace_id:
                st.caption(f"Trace [`{trace_id}`]({langfuse_trace_url(trace_id)})")


def run_full_check(patient_id: str) -> None:
    """Extractor -> Normalizer -> Validator, with one status block."""
    with st.status("Checking this discharge…", expanded=True) as status:
        st.write("Reading the documents…")
        extraction = call_agent("clinical_extractor_agent",
                                f"Extract the discharge data of {patient_id}")
        st.session_state[f"extraction-{patient_id}"] = extraction

        st.write("Translating and expanding abbreviations…")
        normalization = call_agent("clinical_normalizer_agent", patient_id)
        st.session_state[f"normalization-{patient_id}"] = normalization

        st.write("Comparing against the hospital record…")
        validation = call_agent(
            "clinical_validation_agent",
            f"{patient_id} "
            f"{json.dumps({'record': extraction.get('record', {})}, default=str)}",
        )
        st.session_state[f"validation-{patient_id}"] = validation

        level = validation.get("risk", {}).get("risk_level", "?")
        status.update(label=f"Check finished — {level} risk", state="complete",
                      expanded=False)


# ===========================================================================
# PAGE 1 - Documents
# ===========================================================================
def page_documents() -> None:
    patient_id = current_patient()
    st.subheader("Documents")
    st.caption("What arrived for this patient and what it says.")

    documents = patient_documents(patient_id)
    if not documents:
        st.info(f"No documents found for {patient_id}.")
        return

    record = record_for(patient_id)
    languages = sorted({detect_language(doc["text"]) for doc in documents})

    summary = st.container(horizontal=True)
    summary.metric("Documents", len(documents), border=True)
    summary.metric("Languages",
                   ", ".join(LANGUAGE_NAMES.get(code, code) for code in languages),
                   border=True)
    summary.metric("Medicines", len(medication_rows(record)), border=True)

    st.markdown("#### Patient details")
    with st.container(border=True):
        field_rows(st, [
            ("Patient", first_of(record, "patient_name")),
            ("Patient ID", first_of(record, "patient_id") or patient_id),
            ("Age", first_of(record, "age")),
            ("Gender", first_of(record, "gender", "sex")),
            ("Admitted", first_of(record, "admission_date")),
            ("Discharged", first_of(record, "discharge_date")),
            ("Ward / bed", " / ".join(str(part) for part in
                                      (record.get("ward"), record.get("bed_no")) if part)),
            ("Attending physician", first_of(record, "attending_physician", "doctors")),
        ], columns=2)

    st.markdown("#### Clinical picture")
    left, right = st.columns(2)
    with left.container(border=True):
        st.caption("Discharge diagnosis")
        st.markdown(show(first_of(record, "discharge_diagnosis")))
    with right.container(border=True):
        st.caption("Allergies")
        st.markdown(show(first_of(record, "allergies", "adr_allergy_info")))

    medicines = medication_rows(record)
    if medicines:
        st.markdown("#### Medicines to take home")
        st.dataframe(
            [{"Medicine": med.get("medicine_name") or med.get("name", ""),
              "Strength": med.get("strength", ""),
              "How much": med.get("dosage", ""),
              "How often": med.get("frequency", ""),
              "How to take": med.get("route", ""),
              "For how long": med.get("period", "")} for med in medicines],
            width="stretch", hide_index=True,
        )

    st.markdown("#### Aftercare")
    left, right = st.columns(2)
    with left.container(border=True):
        st.caption("Follow-up appointment")
        st.markdown(show(first_of(record, "follow_up_appointment",
                                  "follow_up_appointments")))
    with right.container(border=True):
        st.caption("Discharge instructions")
        st.markdown(show(first_of(record, "discharge_instructions")))

    st.markdown("#### Original paperwork")
    tabs = st.tabs([f"{DOC_TYPE_LABEL.get(doc['doc_type'], doc['doc_type'])}"
                    for doc in documents])
    for index, (tab, document) in enumerate(zip(tabs, documents)):
        with tab:
            language = detect_language(document["text"])
            chips = st.container(horizontal=True)
            chips.badge(LANGUAGE_NAMES.get(language, language), color="blue",
                        icon=":material/translate:")
            chips.badge(document["format"].upper(), color="gray",
                        icon=DOC_TYPE_ICON.get(document["doc_type"], ":material/note:"))
            chips.badge(document["file_name"], color="gray")
            # The same file name can sit under two document types, so the tab
            # position - not the name - is what makes the key unique.
            st.text_area("Document text", document["text"], height=380,
                         label_visibility="collapsed",
                         key=f"raw-{patient_id}-{index}-{document['file_name']}")

    with st.expander("Technical details — extracted fields"):
        st.json(record, expanded=False)


def render_audit_report(patient_id: str) -> None:
    """
    The clinician-facing audit report (spec 2.5). The Reporting Tool writes it
    as HTML through the MCP report-template Resource, so the dashboard shows
    that very file rather than rebuilding the same thing in Streamlit - what a
    reviewer reads on screen is byte for byte what they download and archive.
    """
    html_path = OUTPUT_DIR / f"{patient_id}_audit_report.html"
    json_path = OUTPUT_DIR / f"{patient_id}_audit_report.json"
    if not html_path.exists():
        return

    st.markdown("#### Audit report")
    st.caption(f"Written by the Reporting Tool · {html_path.name}")
    components.html(html_path.read_text(encoding="utf-8"), height=560, scrolling=True)

    downloads = st.container(horizontal=True)
    downloads.download_button("Audit report (HTML)", html_path.read_bytes(),
                              file_name=html_path.name, mime="text/html",
                              icon=":material/html:")
    if json_path.exists():
        downloads.download_button("Audit data (JSON)", json_path.read_bytes(),
                                  file_name=json_path.name, mime="application/json",
                                  icon=":material/data_object:")


# ===========================================================================
# PAGE 2 - Validation
# ===========================================================================
def page_validation() -> None:
    patient_id = current_patient()
    st.subheader("Safety check")
    st.caption("How this discharge letter compares with the hospital record.")

    validation = get_state(f"validation-{patient_id}", {})
    if not validation:
        st.info("This patient has not been checked yet.")
        if st.button("Run the safety check now", type="primary",
                     icon=":material/play_arrow:"):
            run_full_check(patient_id)
            st.rerun()
        return

    risk = validation.get("risk", {}) or {}
    level = risk.get("risk_level", "?")
    blocked = bool(risk.get("discharge_blocked"))

    verdict = {
        "Low": (":material/check_circle:", "Safe to release",
                "Nothing blocking was found."),
        "Medium": (":material/rate_review:", "Needs a review",
                   "Correct the points below, then approve on the Review page."),
        "High": (":material/gpp_bad:", "Do not release yet",
                 "A safety rule was triggered. A clinician has to clear this case."),
    }.get(level, (":material/help:", "Unknown", ""))

    with st.container(border=True):
        st.markdown(f"### {verdict[0]} {verdict[1]}")
        st.markdown(f":{RISK_COLOUR.get(level, 'gray')}[**{level} risk**] — "
                    f"{risk.get('action') or verdict[2]}")

    tiles = st.container(horizontal=True)
    tiles.metric("Risk score", risk.get("risk_score", "—"), border=True,
                 help="Sum of the rule weights in rules.yaml.")
    tiles.metric("Records complete",
                 f"{validation.get('completeness_score', '—')} %", border=True)
    tiles.metric("Findings", len(validation.get("issues", [])), border=True)
    tiles.metric("Discharge", "Blocked" if blocked else "Cleared", border=True)

    issues = validation.get("issues", [])
    st.markdown("#### What needs attention")
    if not issues:
        st.success("No differences with the hospital record.", icon=":material/verified:")
    else:
        order = {"Critical": 0, "Warning": 1}
        for issue in sorted(issues, key=lambda i: order.get(i.get("severity"), 2)):
            severity = issue.get("severity", "Warning")
            with st.container(border=True):
                head = st.container(horizontal=True)
                head.badge(severity, color=SEVERITY_COLOUR.get(severity, "gray"),
                           icon=":material/error:" if severity == "Critical"
                           else ":material/warning:")
                head.badge(issue.get("action", ""), color="gray")
                st.markdown(issue.get("description", ""))
                st.caption(f"Rule: {issue.get('rule_id', '')}")

    missing_blocking = validation.get("missing_blocking") or []
    missing_optional = validation.get("missing_optional") or []
    if missing_blocking or missing_optional:
        st.markdown("#### Missing information")
        if missing_blocking:
            st.markdown("**Blocks the discharge**")
            chips = st.container(horizontal=True)
            for field in missing_blocking:
                chips.badge(field.replace("_", " "), color="red")
        if missing_optional:
            st.markdown("**Can be filled in on the Review page**")
            chips = st.container(horizontal=True)
            for field in missing_optional:
                chips.badge(field.replace("_", " ").title(), color="orange")

    # The lab report and the bill have their own mandatory fields (spec Table 3)
    supporting = validation.get("supporting_documents") or {}
    if supporting:
        st.markdown("#### The supporting paperwork")
        st.dataframe(
            [{"Document": DOC_TYPE_LABEL.get(kind, kind),
              "Complete": f"{data.get('completeness_score', '—')} %",
              "Missing": ", ".join(data.get("missing_fields", [])) or "nothing",
              "Blocks discharge": ", ".join(data.get("missing_blocking", [])) or "no"}
             for kind, data in supporting.items()],
            width="stretch", hide_index=True,
        )

    render_audit_report(patient_id)

    guardrails = risk.get("hard_stops") or []
    if guardrails:
        st.warning("Safety guardrail triggered: "
                   + ", ".join(g.replace("_", " ") for g in guardrails),
                   icon=":material/shield:")

    with st.expander("Technical details — audit trail"):
        trace_id = validation.get("trace_id", "")
        st.caption(f"Trace id [`{trace_id}`]({langfuse_trace_url(trace_id)})")
        st.caption(f"Elicitation outcome: `{validation.get('elicitation_action')}`")
        spans = read_trace(trace_id)
        if spans:
            st.dataframe(
                [{"Step": s["name"], "Type": s["span_type"],
                  "ms": s["duration_ms"], "At": s["timestamp"]} for s in spans],
                width="stretch", hide_index=True, height=240,
            )


# ===========================================================================
# PAGE 3 - Review
# ===========================================================================
def page_review() -> None:
    patient_id = current_patient()
    st.subheader("Review and correct")
    st.caption("Fix what the check found, then record your decision.")

    validation = get_state(f"validation-{patient_id}", {}) or {}
    record = record_for(patient_id)
    feedback = read_feedback(patient_id)

    # The gaps of the record the reviewer is looking at. The validator reports
    # the completeness AFTER the MCP elicitation ran, so a field that was
    # answered once has already dropped out of its lists - recomputing here is
    # what keeps the form on this page in step with the record on screen.
    completeness = check_completeness(record, "discharge_report")

    if st.session_state.get(f"recheck-{patient_id}"):
        st.success(st.session_state.pop(f"recheck-{patient_id}"),
                   icon=":material/task_alt:")

    if feedback.get("decision"):
        st.info(f"Last decision: **{feedback['decision']}** "
                f"(risk set to {feedback.get('risk_override', '—')}) "
                f"on {feedback.get('saved_at', '')}"
                + (f" — “{feedback['comment']}”" if feedback.get("comment") else ""),
                icon=":material/history:")

    st.markdown("#### Medicines")
    st.caption("Correct anything the extraction got wrong; the check re-runs on the "
               "corrected list.")

    # A prescription row with a gap raises `incomplete_prescription_fields`,
    # which is a hard guardrail - the case can never be released while it
    # stands. So every mandatory column is editable here, remarks and total
    # quantity included: they are the two the documents leave out most often.
    prescriptions = completeness.get("prescription_completeness", {}) or {}
    incomplete_rows = prescriptions.get("incomplete_rows", [])
    blocking_rows = prescriptions.get("blocking_rows", [])
    if blocking_rows:
        st.warning(
            "These rows block the discharge until they are complete — "
            + "; ".join(f"row {row['sl_no']} ({row['medicine_name']}): "
                        f"{', '.join(row['blocking_fields'])}"
                        for row in blocking_rows),
            icon=":material/block:",
        )
    elif incomplete_rows:
        st.caption(
            "Gaps in the prescription table (they do not block the discharge) — "
            + "; ".join(f"row {row['sl_no']} ({row['medicine_name']}): "
                        f"{', '.join(row['missing_fields'])}"
                        for row in incomplete_rows)
        )

    # By default the table holds only the medicines a finding actually names, so
    # the reviewer sees the problem instead of hunting for it in a full
    # prescription. Deleting such a row here removes it from the whole
    # prescription when the check re-runs, and the risk score follows.
    medicines = medication_rows(record)
    flagged = medicines_in_findings(medicines, validation.get("issues", []))

    show_all = st.toggle(
        "Show every medicine", value=not flagged, key=f"meds-all-{patient_id}",
        help="Off, the table holds only the medicines named in a finding.",
    )
    # The row number is taken from the full prescription, so a row keeps the
    # same `sl_no` whichever view it is shown in.
    numbered = [(row_number(med.get("sl_no"), index + 1), med)
                for index, med in enumerate(medicines)]
    shown = [(sl_no, med) for sl_no, med in numbered if show_all or sl_no in flagged]
    shown_sl_nos = {sl_no for sl_no, _ in shown}

    if flagged and not show_all:
        st.caption(f"{len(flagged)} of {len(medicines)} medicines are named in a "
                   f"finding. Delete a row to take that medicine off the "
                   f"prescription, then press “Re-run the check”.")
    elif not flagged and medicines:
        st.caption("No finding names a specific medicine, so the whole "
                   "prescription is shown.")

    # Every column but the row number is a TextColumn, so the values are cast
    # to text first: a JSON prescription stores `total_quantity` as a number,
    # and Streamlit refuses to edit a numeric column as text.
    table = [{
        "sl_no": sl_no,
        "medicine_name": text_cell(first_of(med, "medicine_name", "name")),
        "strength": text_cell(med.get("strength")),
        "dosage": text_cell(med.get("dosage")),
        "frequency": text_cell(med.get("frequency")),
        "route": text_cell(med.get("route")),
        "period": text_cell(med.get("period")),
        "total_quantity": text_cell(first_of(med, "total_quantity", "total_qty")),
        "remarks": text_cell(med.get("remarks")),
    } for sl_no, med in shown]

    empty_row = {"sl_no": 1, "medicine_name": "", "strength": "", "dosage": "",
                 "frequency": "", "route": "", "period": "", "total_quantity": "",
                 "remarks": ""}
    edited = st.data_editor(
        table or [empty_row],
        num_rows="dynamic", width="stretch",
        key=f"meds-{patient_id}-{'all' if show_all else 'flagged'}",
        column_config={
            "sl_no": st.column_config.NumberColumn("#", width="small"),
            "medicine_name": st.column_config.TextColumn("Medicine", width="medium"),
            "strength": st.column_config.TextColumn("Strength"),
            "dosage": st.column_config.TextColumn("How much"),
            "frequency": st.column_config.TextColumn("How often"),
            "route": st.column_config.TextColumn("How to take"),
            "period": st.column_config.TextColumn("For how long"),
            "total_quantity": st.column_config.TextColumn("Total quantity"),
            "remarks": st.column_config.TextColumn("Remarks", width="medium"),
        },
    )

    # The fields the MCP elicitation asks for. `completeness` is the live state
    # of the record on this page; the validator lists are kept as a fallback for
    # the case where the pipeline saw a record this page could not rebuild.
    missing = completeness["missing_optional"] or validation.get("missing_optional", [])
    saved_answers = read_elicitation_answer(patient_id)

    st.markdown("#### Missing details")
    if not missing:
        st.caption("Nothing is waiting to be filled in.")
    else:
        st.caption(f"The rules engine asked for {len(missing)} field(s). What you "
                   f"save here answers the MCP elicitation on the next check.")
        with st.form(f"elicit-{patient_id}", border=True):
            answers = {}
            columns = st.columns(2)
            for index, field in enumerate(missing):
                with columns[index % 2]:
                    answers[field] = st.text_input(
                        field.replace("_", " ").title(),
                        value=saved_answer_for(saved_answers, field),
                        key=f"elicit-{patient_id}-{field}",
                    )
            buttons = st.container(horizontal=True)
            accepted = buttons.form_submit_button("Save these details",
                                                  type="primary",
                                                  icon=":material/check:")
            declined = buttons.form_submit_button("Leave unresolved",
                                                  icon=":material/do_not_disturb_on:")
            escalated = buttons.form_submit_button("Escalate", icon=":material/campaign:")

        if accepted:
            filled = {key: value for key, value in answers.items() if value}
            save_elicitation_answer(patient_id, filled)
            # Answering only helps once the record carries the values, so they
            # go straight into the extraction the next check is built from.
            extraction = get_state(f"extraction-{patient_id}", {}) or {}
            if extraction.get("record"):
                extraction["record"].update(filled)
                st.session_state[f"extraction-{patient_id}"] = extraction
            # The Q&A answers from the index, not from these files, so a value
            # the reviewer just typed would otherwise still come back as
            # "not in the records" on the Ask page.
            with st.spinner("Adding your answers to the records…"):
                try:
                    reindex_documents()
                except Exception as error:      # noqa: BLE001
                    st.warning(f"Saved, but the Q&A index was not rebuilt "
                               f"({error}) — the Ask page will not know these "
                               f"values yet.", icon=":material/sync_problem:")
            st.success(f"Saved {len(filled)} field(s) — press "
                       f"“Re-run the check” to score the case again.")
        if declined:
            save_elicitation_answer(patient_id, {})
            st.warning("The case stays flagged for review.")
        if escalated:
            st.error("Escalated to the senior clinician.")

    st.markdown("#### Your decision")
    risk = validation.get("risk", {}) or {}
    discharge_blocked = (bool(risk.get("discharge_blocked"))
                         or bool(validation.get("missing_blocking")))

    with st.container(border=True):
        if discharge_blocked:
            st.error("A safety rule blocks this discharge. It stays blocked "
                     "unless you deliberately approve it below.",
                     icon=":material/block:")

        current_level = risk.get("risk_level", "Medium")
        columns = st.columns(2)
        risk_override = columns[0].selectbox(
            "Risk level", ["Low", "Medium", "High"],
            index=["Low", "Medium", "High"].index(current_level)
            if current_level in ("Low", "Medium", "High") else 1,
            help="Overrides the automatic risk level.",
        )
        # No default: a decision is recorded only when a human picks one.
        # 'Approve' used to sit at index 0, so saving without touching this
        # dropdown released a blocked discharge nobody had actually cleared.
        decision = columns[1].selectbox(
            "Decision", ["Approve", "Edit", "Reject"],
            index=None, placeholder="Choose a decision…",
            help="Nothing is recorded until you choose. Approve releases the "
                 "discharge summary; Reject withdraws it.",
        )
        comment = st.text_area("Note for the record", placeholder="Optional")

        # Approving a blocked case overrides a hard guardrail, so it takes a
        # deliberate acknowledgement and a note that goes into the audit trail.
        override_confirmed = True
        if decision == "Approve" and discharge_blocked:
            override_confirmed = st.checkbox(
                "I am overriding a blocked discharge and take responsibility "
                "for releasing it",
                key=f"override-{patient_id}",
            )
            if not comment.strip():
                st.caption(":red[A note for the record is required when you "
                           "override a block.]")
        elif decision == "Approve":
            st.caption(":green[Approving releases the discharge summary on the "
                       "Summary page.]")
        elif decision == "Reject":
            st.caption(":red[Rejecting withdraws the summary; it cannot be "
                       "generated again until the case is approved.]")

        blocked_approval = (decision == "Approve" and discharge_blocked
                            and not (override_confirmed and comment.strip()))
        buttons = st.container(horizontal=True)
        saved = buttons.button("Save decision", type="primary",
                               icon=":material/save:",
                               disabled=not decision or blocked_approval)
        rerun = buttons.button("Re-run the check", icon=":material/refresh:")

        if not decision:
            st.caption("Pick a decision to enable saving — nothing is recorded "
                       "until you do.")

    # The table may hold only the flagged rows, so the edits are folded back
    # into the full prescription before anything is saved or re-checked.
    edited_rows = edited if isinstance(edited, list) else edited.to_dict("records")
    corrected_medications = merge_medicine_edits(medicines, shown_sl_nos, edited_rows)

    if saved:
        overrode_block = bool(decision == "Approve" and discharge_blocked)
        save_feedback(patient_id, {
            "medications": corrected_medications,
            "risk_override": risk_override,
            "decision": decision,
            "comment": comment,
            "trace_id": validation.get("trace_id", ""),
            "override_of_blocked_discharge": overrode_block,
        })
        if decision == "Reject":
            st.session_state.pop(f"summary-{patient_id}", None)
            st.error(f"{patient_id} rejected — the discharge summary is withdrawn.",
                     icon=":material/block:")
        elif overrode_block:
            st.warning(f"{patient_id} approved as an override of a blocked "
                       f"discharge — recorded against your note.",
                       icon=":material/gpp_maybe:")
        else:
            st.success(f"Decision '{decision}' recorded.", icon=":material/check_circle:")

    if rerun:
        previous = (validation.get("risk", {}) or {}).get("risk_score")
        removed = len(medicines) - len(corrected_medications)
        with st.spinner("Re-checking with your corrections…"):
            corrected = dict(record)
            corrected["medications"] = corrected_medications
            # The corrected list becomes the record the pipeline works from, so
            # the next page load and the next check agree with what is on screen.
            extraction = get_state(f"extraction-{patient_id}", {}) or {}
            if extraction.get("record"):
                extraction["record"]["medications"] = corrected_medications
                st.session_state[f"extraction-{patient_id}"] = extraction
            validation = call_agent(
                "clinical_validation_agent",
                f"{patient_id} {json.dumps({'record': corrected}, default=str)}",
            )
        st.session_state[f"validation-{patient_id}"] = validation

        risk = validation.get("risk", {}) or {}
        moved = (f" (was {previous})" if previous is not None
                 and previous != risk.get("risk_score") else "")
        # Stashed, not shown here: the rerun below redraws the medicines table
        # and the findings from the NEW result instead of the stale one.
        st.session_state[f"recheck-{patient_id}"] = (
            f"New result: {risk.get('risk_level')} risk, score "
            f"{risk.get('risk_score')}{moved}, "
            f"{len(validation.get('issues', []))} finding(s)"
            + (f" — {removed} medicine(s) removed." if removed > 0 else ".")
        )
        st.rerun()


# ===========================================================================
# PAGE 4 - Ask
# ===========================================================================
EXAMPLE_QUESTIONS = [
    "Which patients have a penicillin allergy and were prescribed amoxicillin?",
    "Which discharges are blocked and why?",
    "Is the bill for this patient paid?",
    "What follow-up appointments are documented?",
    "What was my previous question?",
]


def rag_session_id() -> str:
    """
    One conversation id per browser session. It is sent as the A2A contextId,
    so the assistant keeps its question log per user instead of starting a new
    session on every question.
    """
    if "rag_session_id" not in st.session_state:
        st.session_state["rag_session_id"] = f"dashboard-{uuid4().hex[:12]}"
    return st.session_state["rag_session_id"]


def page_ask() -> None:
    patient_id = current_patient()
    st.subheader("Ask about the records")
    st.caption("Answers come only from the indexed discharge documents.")

    st.caption("🔒 Contact details, Aadhaar numbers and PAN numbers are withheld — "
               "asking for one returns “I don't know”. The rest of the discharge "
               "record is open to everyone. The assistant also remembers the "
               "questions you asked in this session.")

    only_this_patient = st.toggle(f"Search only {patient_id}", value=True)

    def use_example():
        """Picking an example writes it straight into the question box."""
        picked = st.session_state.get("rag_example")
        if picked:
            st.session_state["rag_question_input"] = picked

    st.pills("Examples", EXAMPLE_QUESTIONS, selection_mode="single",
             label_visibility="collapsed", key="rag_example", on_change=use_example)

    question = st.text_input("Your question",
                             placeholder="e.g. which medicines were added at discharge?",
                             key="rag_question_input")

    if st.button("Ask", type="primary", icon=":material/send:") and question:
        query = f"{question} {patient_id}" if only_this_patient else question

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            parts: list[str] = []      # a list, so the inner function can append

            async def stream_answer():
                async for chunk in send_message_streaming(
                        A2A["clinical_rag_qa_agent"], query, rag_session_id()):
                    parts.append(chunk)
                    # Last line of defence: no restricted identifier reaches the
                    # screen, even while the answer is still being written.
                    visible, _ = GUARDRAILS.pii.redact_restricted("".join(parts))
                    placeholder.markdown(visible)

            run_async(stream_answer())

            # the final artifact is the last streamed chunk that is JSON
            final = parse_final_json(parts)
            if not final:
                return

            answer, leaked = GUARDRAILS.pii.redact_restricted(final.get("answer", ""))
            placeholder.markdown(answer)

        if final.get("prompt_injection"):
            st.error(f"This question was blocked by the prompt-injection guard: "
                     f"{final.get('patterns')}", icon=":material/gpp_maybe:")

        if final.get("restricted_pii"):
            st.info("Contact details, Aadhaar and PAN numbers are the only fields "
                    "this assistant withholds — everything else in the record can "
                    "be asked for.", icon=":material/lock:")

        if final.get("session_memory"):
            st.caption("Answered from this session's question log, not from the "
                       "patient records.")

        safety = final.get("rag_safety", {})
        if safety and not safety.get("safe", True):
            st.error("This answer is not fully supported by the records — have a "
                     "clinician confirm it before using it.",
                     icon=":material/report:")

        sources = final.get("sources", [])
        if sources:
            st.markdown("###### Where this comes from")
            chips = st.container(horizontal=True)
            for source in sources:
                chips.badge(f"{source.get('patient_id')} · "
                            f"{DOC_TYPE_LABEL.get(source.get('doc_type'), source.get('doc_type'))}",
                            color="gray", icon=":material/description:")

        masked = final.get("pii_masked", []) or leaked
        with st.expander("Technical details — answer quality"):
            triad = final.get("rag_triad", {})
            if triad:
                columns = st.columns(3)
                columns[0].metric("Groundedness", triad.get("faithfulness"))
                columns[1].metric("Answer relevance", triad.get("answer_relevance"))
                columns[2].metric("Context relevance", triad.get("context_relevance"))
                if triad.get("regenerated"):
                    st.caption("The first answer was rejected and rewritten.")
            if masked:
                st.caption("Masked identifiers: " + ", ".join(sorted(set(masked))))
            if sources:
                st.dataframe(sources, width="stretch", hide_index=True)


# ===========================================================================
# PAGE 5 - Summary
# ===========================================================================
def page_summary() -> None:
    patient_id = current_patient()
    st.subheader("Discharge summary")
    st.caption("The plain-English summary the patient takes home.")

    validation = get_state(f"validation-{patient_id}", {}) or {}
    risk = validation.get("risk", {}) if validation else {}
    gate = summary_release_gate(patient_id, risk)
    feedback = read_feedback(patient_id)

    summary = get_state(f"summary-{patient_id}", {})

    if not gate["allowed"]:
        # A rejected / blocked case never shows a summary, not even a stale one
        summary = {}
        st.session_state.pop(f"summary-{patient_id}", None)
        with st.container(border=True):
            st.markdown("### :material/block: On hold")
            st.markdown(gate["reason"])
            if feedback.get("comment"):
                st.caption(f"Reviewer note: “{feedback['comment']}”")
        st.button("Write the summary", type="primary", disabled=True,
                  icon=":material/edit_document:",
                  help="Available once the case is approved on the Review page.")
        return

    if st.button("Write the summary", type="primary", icon=":material/edit_document:"):
        placeholder = st.empty()
        parts: list[str] = []          # a list, so the inner function can append

        async def stream_summary():
            async for chunk in send_message_streaming(
                A2A["discharge_summary_generator"],
                f"Write the discharge summary for {patient_id}",
            ):
                parts.append(chunk)
                placeholder.markdown("\n\n".join(parts))

        with st.spinner("Writing the summary…"):
            run_async(stream_summary())

        # the final artifact is the last streamed chunk that is JSON
        summary = parse_final_json(parts) or {"text": "\n\n".join(parts)}

        # The agent runs the same gate: honour a refusal it sends back
        agent_gate = summary.get("release_gate", {})
        if agent_gate and not agent_gate.get("allowed", True):
            placeholder.empty()
            st.error(agent_gate["reason"], icon=":material/block:")
            summary = {}
        st.session_state[f"summary-{patient_id}"] = summary

    if not summary:
        st.caption("Nothing written yet for this patient.")
        return

    with st.container(border=True):
        st.markdown(summary.get("text", ""))

    record = record_for(patient_id)
    medicines = medication_rows(record)
    if medicines:
        st.markdown("#### Your medicines")
        st.dataframe(
            [{"Medicine": med.get("medicine_name") or med.get("name", ""),
              "Strength": med.get("strength", ""),
              "How often": med.get("frequency", ""),
              "How to take": med.get("route", ""),
              "For how long": med.get("period", "")} for med in medicines],
            width="stretch", hide_index=True,
        )

    st.markdown("#### Take it with you")
    json_path = OUTPUT_DIR / f"{patient_id}_audit_report.json"
    html_path = OUTPUT_DIR / f"{patient_id}_audit_report.html"

    downloads = st.container(horizontal=True)
    pdf_bytes = summary_to_pdf(patient_id, summary.get("text", ""))
    if pdf_bytes:
        downloads.download_button("Summary (PDF)", pdf_bytes,
                                  file_name=f"{patient_id}_discharge_summary.pdf",
                                  mime="application/pdf", type="primary",
                                  icon=":material/picture_as_pdf:")
    if html_path.exists():
        downloads.download_button("Full report (HTML)", html_path.read_bytes(),
                                  file_name=html_path.name, mime="text/html",
                                  icon=":material/html:")
    if json_path.exists():
        downloads.download_button("Audit data (JSON)", json_path.read_bytes(),
                                  file_name=json_path.name,
                                  mime="application/json", icon=":material/data_object:")

    trace_id = summary.get("trace_id") or validation.get("trace_id", "")
    if trace_id:
        with st.expander("Technical details"):
            st.caption(f"Trace [`{trace_id}`]({langfuse_trace_url(trace_id)})")


# ===========================================================================
# PAGE 6 - Risk heat map
# ===========================================================================
HEATMAP_SHADE = {"Low": "#2e7d32", "Medium": "#ef6c00", "High": "#c62828"}


def page_heatmap() -> None:
    st.subheader("Risk heat map")
    st.caption("Every patient in the ward, hottest case first — so the reviewer "
               "knows where to start.")

    if st.button("Score every patient", type="primary", icon=":material/grid_view:"):
        with st.spinner("Scoring every patient against the rules…"):
            try:
                # Secondary MCP Analytics Server (:8201) - generate_risk_heatmap
                st.session_state["heatmap"] = run_async(
                    call_mcp_tool("generate_risk_heatmap", {"patient_ids": ""})
                )
            except Exception as error:      # noqa: BLE001
                st.error(f"The analytics server did not answer: {error}",
                         icon=":material/cloud_off:")

    heatmap = get_state("heatmap", {}) or {}
    rows = heatmap.get("heatmap", [])
    if not rows:
        st.info("Press the button above to score the whole ward.",
                icon=":material/insights:")
        return

    distribution = heatmap.get("risk_distribution", {})
    tiles = st.container(horizontal=True)
    tiles.metric("Patients", heatmap.get("patient_count", 0), border=True)
    for level in ("High", "Medium", "Low"):
        tiles.metric(f"{level} risk", distribution.get(level, 0), border=True)

    highest = heatmap.get("highest_risk")
    if highest:
        st.warning(f"Start with **{highest}** — it carries the highest risk score.",
                   icon=":material/priority_high:")

    # The heat itself: one tile per patient, coloured by risk level and shaded
    # by how far the score sits above the others.
    st.markdown("#### The ward at a glance")
    top_score = max((row.get("risk_score", 0) for row in rows), default=0) or 1
    grid = st.columns(min(len(rows), 4))
    for index, row in enumerate(rows):
        level = row.get("risk_level", "Low")
        heat = 0.35 + 0.65 * (row.get("risk_score", 0) / top_score)
        with grid[index % len(grid)]:
            st.markdown(
                f"""<div style="background:{HEATMAP_SHADE.get(level, '#607d8b')};
                                 opacity:{heat:.2f}; border-radius:0.6rem;
                                 padding:0.9rem 1rem; margin-bottom:0.6rem;
                                 color:#fff;">
                        <div style="font-size:1.1rem; font-weight:700;">
                            {row.get('patient_id')}</div>
                        <div style="font-size:0.85rem;">{level} · score
                            {row.get('risk_score')}</div>
                        <div style="font-size:0.78rem; opacity:0.9;">
                            {row.get('critical_issues')} critical ·
                            {'blocked' if row.get('discharge_blocked') else 'cleared'}</div>
                    </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("#### The same thing as a table")
    st.dataframe(
        [{"Patient": row.get("patient_id"),
          "Risk": row.get("risk_level"),
          "Score": row.get("risk_score"),
          "Critical findings": row.get("critical_issues"),
          "Discharge": "Blocked" if row.get("discharge_blocked") else "Cleared",
          "Recommendation": row.get("recommendation"),
          "Flags": ", ".join(row.get("flags", []))} for row in rows],
        width="stretch", hide_index=True,
    )

    with st.expander("Technical details"):
        st.caption("Source: MCP tool `generate_risk_heatmap` on the Secondary "
                   "Analytics Server (:8201).")
        st.json(heatmap, expanded=False)


# ===========================================================================
# App shell: top navigation + left context rail
# ===========================================================================
PAGES = [
    st.Page(page_documents, title="Documents", icon=":material/folder_open:",
            default=True),
    st.Page(page_validation, title="Safety check", icon=":material/rule:",
            url_path="safety-check"),
    st.Page(page_review, title="Review", icon=":material/edit_note:",
            url_path="review"),
    st.Page(page_ask, title="Ask", icon=":material/forum:", url_path="ask"),
    st.Page(page_summary, title="Summary", icon=":material/description:",
            url_path="summary"),
    st.Page(page_heatmap, title="Heat map", icon=":material/grid_view:",
            url_path="heat-map"),
]

navigation = st.navigation(PAGES, position="top")
render_context_rail(list_patient_ids())

if current_patient():
    render_header()
    navigation.run()
else:
    st.title("Discharge AI")
    st.info("Add patient documents to `Data/incoming` to get started.")
