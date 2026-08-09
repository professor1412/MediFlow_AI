"""
discharge_ai/agents/summary/agent.py
====================================

Discharge Summary Generator Agent - Google ADK (spec 2.5 / Table 10),
A2A port 8104, STREAMING.
MCP primitives used: Tools + Prompts.

The summary is streamed section by section, exactly in the order the spec asks
for (Table 10):

    patient -> medicines -> labs -> bill -> instructions

Each section is one LLM call, so the A2A client can already show the first
part while the rest is still being written. Every section passes the
ToxicityFilter guardrail before it leaves the agent.
"""

import json

from google.adk.agents import LlmAgent
from rich import print as cprint

from discharge_ai.agents.adk_common import run_adk_agent
from discharge_ai.common.guardrails import GuardrailManager
from discharge_ai.common.hitl import summary_release_gate
from discharge_ai.common.llm import llmADK
from discharge_ai.common.mcp_client import call_mcp_tool, get_mcp_prompt
from discharge_ai.common.tracing import SpanTimer, trace_id_for

GUARDRAILS = GuardrailManager()

INSTRUCTION = """You are the Discharge Summary Generator of St. Marian Regional
Medical Center. You write discharge summaries that a patient without medical
training can understand.

## LANGUAGE - THIS RULE OVERRIDES EVERYTHING ELSE
- Write in ENGLISH ONLY.
- The patient record may be in Hindi, Spanish, German, Dutch or French.
  Translate every value into English. Never copy a word or phrase in the source
  language, never answer in that language, and never mix two languages.
- Keep verbatim only: drug names, dose numbers and units, dates, ICD-10 codes,
  the patient id and the names of people and places.
- Do not put a translation in brackets and do not comment on the language of
  the record.

## INSTRUCTIONS
- Use plain, friendly English. Short sentences. No medical jargon without an
  explanation in brackets.
- Only use facts from the record you are given. Never invent a value; write
  "not documented" when something is missing.
- Write only the section you are asked for, nothing else.
- Do not add a heading, the caller adds it.
"""

# The five sections in the order the spec requires
SECTIONS = [
    ("patient", "Who the patient is: name, age, why they were in hospital "
                "(diagnosis in plain words), admission and discharge dates."),
    ("medicines", "The medicines: for each one say what it is, how much, when "
                  "to take it and what it is for. Use a simple list."),
    ("labs", "The lab results: say what was tested and whether the value is "
             "normal or needs attention. Flag anything abnormal clearly."),
    ("bill", "The hospital bill: the total amount and whether it is paid."),
    ("instructions", "Next steps: what to do at home, warning signs that mean "
                     "'come back to hospital', and the follow-up appointments."),
]


def build_summary_agent() -> LlmAgent:
    """The ADK agent that writes one section at a time."""
    return LlmAgent(
        name="discharge_summary_generator",
        description="Writes patient-friendly discharge summaries section by section.",
        model=llmADK(),
        instruction=INSTRUCTION,
    )


class DischargeSummaryAgent:
    """Google ADK streaming agent (A2A port 8104)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.agent = build_summary_agent()

    async def _gather_case(self, patient_id: str, trace_id: str) -> tuple[dict, dict, str]:
        """MCP Tools + Prompts: record, risk level and the summary prompt."""
        harvested = await call_mcp_tool("clinical_data_harvester_tool",
                                        {"patient_id": patient_id})
        record = harvested.get("merged_record", {})

        validation = await call_mcp_tool("ehr_validation_tool",
                                         {"patient_id": patient_id})
        risk_level = validation.get("risk", {}).get("risk_level", "Medium")

        prompt_text = await get_mcp_prompt("summary-generation-prompt",
                                           {"risk_level": risk_level,
                                            "audience": "patient"})
        return record, validation, prompt_text

    async def stream(self, query: str, context_id: str):
        """
        Yields one dict per section:
            {"section": "medicines", "text": "...", "done": False}
        and a final dict with the complete summary.
        """
        patient_id = _patient_id_from_query(query)
        trace_id = trace_id_for(patient_id)

        record, validation, prompt_text = await self._gather_case(patient_id, trace_id)
        risk = validation.get("risk", {})

        if not record:
            yield {"section": "error", "done": True,
                   "text": f"No documents found for {patient_id}."}
            return

        # A blocked or rejected case never gets a summary, whoever asks for it.
        gate = summary_release_gate(patient_id, risk)
        if not gate["allowed"]:
            cprint(f"[bright_red]Summary: refused for {patient_id} - "
                   f"{gate['reason']}[/bright_red]")
            yield {
                "section": "blocked",
                "done": True,
                "patient_id": patient_id,
                "trace_id": trace_id,
                "risk_level": risk.get("risk_level"),
                "discharge_blocked": True,
                "recommendation": risk.get("recommendation"),
                "release_gate": gate,
                "text": f"**No discharge summary was generated.**\n\n{gate['reason']}",
            }
            return

        record_text = json.dumps(record, ensure_ascii=False, default=str)[:6000]
        issues_text = json.dumps(validation.get("issues", []), ensure_ascii=False)[:1500]

        collected = []
        for section_name, section_task in SECTIONS:
            section_prompt = (
                f"{prompt_text}\n\n"
                f"Write ONLY this section: {section_task}\n\n"
                f"PATIENT RECORD (JSON):\n{record_text}\n\n"
                f"VALIDATION ISSUES:\n{issues_text}\n\n"
                f"Reminder: write this section in English only, even though the "
                f"record above may be in another language."
            )

            with SpanTimer(trace_id, "llm", f"summary.{section_name}") as span:
                span.inputs = {"section": section_name, "patient_id": patient_id}
                try:
                    text = await run_adk_agent(self.agent, section_prompt,
                                               session_id=f"{context_id}-{section_name}")
                except Exception as error:      # noqa: BLE001
                    # The model may be unreachable (expired lab credentials,
                    # throttling). The reviewer still gets the other sections
                    # and a clear note instead of an empty stream.
                    text = (f"_This section could not be written: the language "
                            f"model is unavailable ({str(error)[:120]})._")
                    span.outputs = {"error": str(error)[:200]}
                span.outputs = {"chars": len(text), **span.outputs}

            # Guardrail: nothing unkind or unsafe reaches the patient
            filtered = GUARDRAILS.toxicity.filter(text, trace_id)
            text = filtered["clean_text"]

            collected.append(f"## {section_name.title()}\n{text}")
            cprint(f"[cyan1]Summary:[/cyan1] section '{section_name}' ready "
                   f"({len(text)} chars)")
            yield {"section": section_name, "text": text, "done": False,
                   "patient_id": patient_id, "trace_id": trace_id}

        full_summary = "\n\n".join(collected)
        yield {
            "section": "complete",
            "done": True,
            "patient_id": patient_id,
            "trace_id": trace_id,
            "risk_level": risk.get("risk_level"),
            "discharge_blocked": risk.get("discharge_blocked"),
            "recommendation": risk.get("recommendation"),
            "release_gate": gate,
            "text": full_summary,
        }

    async def invoke(self, query: str, context_id: str) -> dict:
        """Non-streaming call: run the stream to the end and return everything."""
        final = {}
        async for chunk in self.stream(query, context_id):
            final = chunk
        return {"is_task_complete": True,
                "content": json.dumps(final, ensure_ascii=False, default=str)}


def _patient_id_from_query(query: str) -> str:
    import re

    match = re.search(r"P\d{4}", query or "")
    return match.group(0) if match else (query or "").strip()


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = DischargeSummaryAgent()
        async for chunk in agent.stream("Write the discharge summary for P1019",
                                        context_id="demo-summary"):
            if chunk["done"]:
                cprint(f"\n[bright_yellow]FINAL SUMMARY "
                       f"({chunk.get('risk_level')})[/bright_yellow]")
                cprint(chunk["text"][:1200])
            else:
                cprint(f"[green_yellow]--- {chunk['section']} ---[/green_yellow]")
                print(chunk["text"][:300])

    asyncio.run(demo())
