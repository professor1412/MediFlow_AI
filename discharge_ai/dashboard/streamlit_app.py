"""
discharge_ai/dashboard/streamlit_app.py
=======================================

HITL Dashboard - Streamlit (spec Table 13) - http://127.0.0.1:8501

Layout:
    top navigation bar  - the five pages
    right context rail  - patient picker, live case status, quick actions
    main area           - one page at a time

    1. Documents  - what paperwork arrived, in which language, key details
    2. Validation - the verdict, what is wrong and what to do about it
    3. Review     - correct the data, answer the elicitation, record a decision
    4. Ask        - PHI-masked Q&A over the discharge records
    5. Summary    - the patient-friendly summary and the exports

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

# `streamlit run` puts THIS file's folder on sys.path, not the project root, so
# `import discharge_ai` would fail. Add the project root before our own imports.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st        # noqa: E402 - after the sys.path fix above

from discharge_ai.agents.a2a_common import (  # noqa: E402
    parse_final_json,
    send_message,
    send_message_streaming,
)
from discharge_ai.common.config import OUTPUT_DIR, load_a2a_servers  # noqa: E402
from discharge_ai.common.documents import (  # noqa: E402
    list_patient_ids,
    read_patient_file_texts,
)
from discharge_ai.common.guardrails import GuardrailManager  # noqa: E402
from discharge_ai.common.hitl import (  # noqa: E402
    read_feedback,
    save_feedback,
    summary_release_gate,
)
from discharge_ai.common.mcp_client import save_elicitation_answer  # noqa: E402
from discharge_ai.common.tracing import langfuse_trace_url, read_trace  # noqa: E402
from discharge_ai.dashboard.pdf_export import summary_to_pdf  # noqa: E402
from discharge_ai.mcp_servers.clinical_logic import (  # noqa: E402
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
                  "bill": "Hospital bill"}
DOC_TYPE_ICON = {"doctor_report": ":material/clinical_notes:",
                 "lab_report": ":material/science:",
                 "bill": ":material/receipt_long:"}

st.set_page_config(page_title="Discharge AI", page_icon="🏥", layout="wide")

# Only layout lives in CSS - no colours, so the user's theme stays in charge.
st.markdown(
    """
    <style>
      /* Context rail on the RIGHT: the sidebar is the last flex child */
      [data-testid="stAppViewContainer"] > [data-testid="stSidebar"] { order: 99; }
      [data-testid="stSidebarCollapsedControl"] { left: auto; right: 0.75rem; }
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
        decision = read_feedback(patient_id).get("decision")
        if decision:
            chips.badge(f"Reviewer: {decision}",
                        color=DECISION_COLOUR.get(decision, "gray"),
                        icon=":material/person:")

    st.divider()


# ---------------------------------------------------------------------------
# Right context rail
# ---------------------------------------------------------------------------
def render_context_rail(patients: list[str]) -> None:
    with st.sidebar:
        st.markdown("#### 🏥 Discharge AI")
        st.caption("St. Marian Regional Medical Center")

        if not patients:
            st.warning("No patient documents found in `Data/incoming`.")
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
    for tab, document in zip(tabs, documents):
        with tab:
            language = detect_language(document["text"])
            chips = st.container(horizontal=True)
            chips.badge(LANGUAGE_NAMES.get(language, language), color="blue",
                        icon=":material/translate:")
            chips.badge(document["format"].upper(), color="gray",
                        icon=DOC_TYPE_ICON.get(document["doc_type"], ":material/note:"))
            chips.badge(document["file_name"], color="gray")
            st.text_area("Document text", document["text"], height=380,
                         label_visibility="collapsed",
                         key=f"raw-{document['file_name']}")

    with st.expander("Technical details — extracted fields"):
        st.json(record, expanded=False)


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

    if feedback.get("decision"):
        st.info(f"Last decision: **{feedback['decision']}** "
                f"(risk set to {feedback.get('risk_override', '—')}) "
                f"on {feedback.get('saved_at', '')}"
                + (f" — “{feedback['comment']}”" if feedback.get("comment") else ""),
                icon=":material/history:")

    st.markdown("#### Medicines")
    st.caption("Correct anything the extraction got wrong; the check re-runs on the "
               "corrected list.")
    medicines = medication_rows(record)
    table = [{
        "sl_no": med.get("sl_no", index + 1),
        "medicine_name": med.get("medicine_name") or med.get("name", ""),
        "strength": med.get("strength", ""),
        "dosage": med.get("dosage", ""),
        "frequency": med.get("frequency", ""),
        "route": med.get("route", ""),
        "period": med.get("period", ""),
    } for index, med in enumerate(medicines)]

    edited = st.data_editor(
        table or [{"sl_no": 1, "medicine_name": "", "strength": "", "dosage": "",
                   "frequency": "", "route": "", "period": ""}],
        num_rows="dynamic", width="stretch", key=f"meds-{patient_id}",
        column_config={
            "sl_no": st.column_config.NumberColumn("#", width="small"),
            "medicine_name": st.column_config.TextColumn("Medicine", width="medium"),
            "strength": st.column_config.TextColumn("Strength"),
            "dosage": st.column_config.TextColumn("How much"),
            "frequency": st.column_config.TextColumn("How often"),
            "route": st.column_config.TextColumn("How to take"),
            "period": st.column_config.TextColumn("For how long"),
        },
    )

    missing = validation.get("missing_optional", []) if validation else []
    st.markdown("#### Missing details")
    if not missing:
        st.caption("Nothing is waiting to be filled in.")
    else:
        st.caption("The rules engine asked for these fields:")
        with st.form(f"elicit-{patient_id}", border=True):
            answers = {}
            columns = st.columns(2)
            for index, field in enumerate(missing):
                with columns[index % 2]:
                    answers[field] = st.text_input(field.replace("_", " ").title(),
                                                   key=f"elicit-{patient_id}-{field}")
            buttons = st.container(horizontal=True)
            accepted = buttons.form_submit_button("Save these details",
                                                  type="primary",
                                                  icon=":material/check:")
            declined = buttons.form_submit_button("Leave unresolved",
                                                  icon=":material/do_not_disturb_on:")
            escalated = buttons.form_submit_button("Escalate", icon=":material/campaign:")

        if accepted:
            save_elicitation_answer(patient_id,
                                    {key: value for key, value in answers.items() if value})
            st.success("Saved — the next check will use these values.")
        if declined:
            save_elicitation_answer(patient_id, {})
            st.warning("The case stays flagged for review.")
        if escalated:
            st.error("Escalated to the senior clinician.")

    st.markdown("#### Your decision")
    with st.container(border=True):
        current_level = (validation.get("risk", {}) or {}).get("risk_level", "Medium")
        columns = st.columns(2)
        risk_override = columns[0].selectbox(
            "Risk level", ["Low", "Medium", "High"],
            index=["Low", "Medium", "High"].index(current_level)
            if current_level in ("Low", "Medium", "High") else 1,
            help="Overrides the automatic risk level.",
        )
        decision = columns[1].selectbox(
            "Decision", ["Approve", "Edit", "Reject"],
            help="Approve releases the discharge summary. Reject withdraws it.",
        )
        comment = st.text_area("Note for the record", placeholder="Optional")

        if decision == "Approve":
            st.caption(":green[Approving releases the discharge summary on the "
                       "Summary page.]")
        elif decision == "Reject":
            st.caption(":red[Rejecting withdraws the summary; it cannot be "
                       "generated again until the case is approved.]")

        buttons = st.container(horizontal=True)
        saved = buttons.button("Save decision", type="primary",
                               icon=":material/save:")
        rerun = buttons.button("Re-run the check", icon=":material/refresh:")

    if saved:
        save_feedback(patient_id, {
            "medications": edited if isinstance(edited, list)
            else edited.to_dict("records"),
            "risk_override": risk_override,
            "decision": decision,
            "comment": comment,
            "trace_id": validation.get("trace_id", ""),
        })
        if decision == "Reject":
            st.session_state.pop(f"summary-{patient_id}", None)
            st.error(f"{patient_id} rejected — the discharge summary is withdrawn.",
                     icon=":material/block:")
        else:
            st.success(f"Decision '{decision}' recorded.", icon=":material/check_circle:")

    if rerun:
        with st.spinner("Re-checking with your corrections…"):
            corrected = dict(record)
            corrected["medications"] = (edited if isinstance(edited, list)
                                        else edited.to_dict("records"))
            validation = call_agent(
                "clinical_validation_agent",
                f"{patient_id} {json.dumps({'record': corrected}, default=str)}",
            )
        st.session_state[f"validation-{patient_id}"] = validation
        st.success(f"New result: {validation.get('risk', {}).get('risk_level')} risk.",
                   icon=":material/task_alt:")


# ===========================================================================
# PAGE 4 - Ask
# ===========================================================================
EXAMPLE_QUESTIONS = [
    "Which patients have a penicillin allergy and were prescribed amoxicillin?",
    "Which discharges are blocked and why?",
    "Is the bill for this patient paid?",
    "What follow-up appointments are documented?",
]


def page_ask() -> None:
    patient_id = current_patient()
    st.subheader("Ask about the records")
    st.caption("Answers come only from the indexed discharge documents.")

    st.caption("🔒 Names, addresses, dates of birth and contact details are masked "
               "before the model sees them — patients are identified by their "
               "patient ID.")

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
                        A2A["clinical_rag_qa_agent"], query):
                    parts.append(chunk)
                    # Last line of defence: nothing unmasked reaches the screen,
                    # even while the answer is still being written.
                    visible, _ = GUARDRAILS.pii.redact("".join(parts))
                    placeholder.markdown(visible)

            run_async(stream_answer())

            # the final artifact is the last streamed chunk that is JSON
            final = parse_final_json(parts)
            if not final:
                return

            answer, leaked = GUARDRAILS.pii.redact(final.get("answer", ""))
            placeholder.markdown(answer)

        if final.get("prompt_injection"):
            st.error(f"This question was blocked by the prompt-injection guard: "
                     f"{final.get('patterns')}", icon=":material/gpp_maybe:")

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
# App shell: top navigation + right context rail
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
]

navigation = st.navigation(PAGES, position="top")
render_context_rail(list_patient_ids())

if current_patient():
    render_header()
    navigation.run()
else:
    st.title("Discharge AI")
    st.info("Add patient documents to `Data/incoming` to get started.")
