"""
discharge_ai/agents/extractor/agent.py
======================================

Clinical Extractor Agent - LangGraph (spec 2.2), A2A port 8100.
MCP primitives used: Tools + Resources + Prompts.

StateGraph:

    START -> harvest -> load_prompt -> extract -> check -> END
                                          ^          |
                                          +----------+  (retry once)

    harvest      : MCP Tool  clinical_data_harvester_tool  (reads the documents)
    load_prompt  : MCP Prompt discharge-extraction-prompt
                   MCP Resource resource://clinical-rules/completeness
    extract      : the configured model turns raw text into a JSON record
    check        : if the JSON is unusable, retry once, else finish
"""

import json
import operator
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from rich import print as cprint

from discharge_ai.common.llm import extraction_model
from discharge_ai.common.mcp_client import call_mcp_tool, get_mcp_prompt, read_mcp_resource
from discharge_ai.common.tracing import SpanTimer, trace_id_for
from discharge_ai.mcp_servers.clinical_logic import (
    canonical_med_name,
    merge_records,
    parse_document,
)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class ExtractorState(TypedDict):
    patient_id: str
    trace_id: str
    documents: list          # raw documents from the harvester tool
    prompt_text: str         # MCP prompt template
    rules_text: str          # MCP resource with the completeness rules
    record: dict             # the extracted structured record
    attempts: int
    messages: Annotated[List[BaseMessage], operator.add]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
async def harvest_node(state: ExtractorState) -> dict:
    """MCP Tool: read every document of the patient."""
    patient_id = state["patient_id"]
    with SpanTimer(state["trace_id"], "agent", "extractor.harvest") as span:
        span.inputs = {"patient_id": patient_id}
        harvested = await call_mcp_tool("clinical_data_harvester_tool",
                                        {"patient_id": patient_id})
        documents = harvested.get("documents", [])
        span.outputs = {"document_count": len(documents)}

    cprint(f"[cyan1]Extractor:[/cyan1] harvested {len(documents)} documents for {patient_id}")
    return {"documents": documents,
            "messages": [HumanMessage(content=f"Harvested {len(documents)} documents")]}


async def load_prompt_node(state: ExtractorState) -> dict:
    """MCP Prompt + MCP Resource: fetch the extraction instructions."""
    languages = sorted({doc.get("language", "en") for doc in state["documents"]}) or ["en"]
    doc_types = ", ".join(sorted({doc.get("doc_type", "") for doc in state["documents"]}))

    prompt_text = await get_mcp_prompt(
        "discharge-extraction-prompt",
        {"language": ", ".join(languages), "doc_types": doc_types},
    )
    rules_text = await read_mcp_resource("resource://clinical-rules/completeness")

    cprint(f"[cyan1]Extractor:[/cyan1] prompt {len(prompt_text)} chars, "
           f"rules {len(rules_text)} chars")
    return {"prompt_text": prompt_text, "rules_text": rules_text}


async def extract_node(state: ExtractorState) -> dict:
    """Turns the raw documents into one structured JSON record with the LLM."""
    # Safety rule: with no documents there is nothing to extract. We must never
    # let the LLM invent a patient record out of thin air.
    if not state["documents"]:
        cprint("[bright_red]Extractor: no documents found - nothing to extract"
               "[/bright_red]")
        return {"record": {"patient_id": state["patient_id"],
                           "error": "no documents found for this patient"},
                "attempts": state.get("attempts", 0) + 1,
                "messages": [HumanMessage(content="No documents found")]}

    llm = extraction_model(temperature=0.0, max_tokens=3000)

    raw_documents = "\n\n".join(
        f"--- {doc.get('doc_type')} / {doc.get('file_name')} "
        f"(language: {doc.get('language')}) ---\n{doc.get('raw_text', '')[:6000]}"
        for doc in state["documents"]
    )

    prompt = f"""{state['prompt_text']}

The completeness rules that describe the expected fields:
{state['rules_text'][:1500]}

Return ONLY a JSON object - no explanation, no markdown fences.

DOCUMENTS:
{raw_documents}
"""

    with SpanTimer(state["trace_id"], "llm", "extractor.extract") as span:
        span.inputs = {"prompt_chars": len(prompt)}
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        answer = response.content if isinstance(response.content, str) else str(response.content)
        span.outputs = {"answer_chars": len(answer)}

    record = _flatten_record(_json_from_answer(answer))

    # Always keep the rule-based extraction as a safety net: the LLM may drop
    # a field, and the validation step must never work on less data.
    fallback = merge_records([
        parse_document(doc.get("raw_text", ""), doc.get("doc_type", ""))
        for doc in state["documents"]
    ])
    for key, value in fallback.items():
        if key not in record or record[key] in (None, "", [], {}):
            record[key] = value

    # The top-level merge above cannot repair the prescription table: the LLM
    # returns it with columns dropped (`remarks`, `total_quantity`), the key is
    # therefore not empty and the complete rows of the parse are never used.
    # An incomplete row is a hard guardrail, so the columns are healed here.
    healed = _merge_medication_rows(record.get("medications"),
                                    fallback.get("medications"))
    if healed:
        record["medications"] = healed

    record["patient_id"] = record.get("patient_id") or state["patient_id"]
    cprint(f"[cyan1]Extractor:[/cyan1] extracted {len(record)} fields")
    return {"record": record, "attempts": state.get("attempts", 0) + 1,
            "messages": [HumanMessage(content=f"Extracted {len(record)} fields")]}


def check_node(state: ExtractorState) -> dict:
    """Nothing to change - this node exists so the routing has a source."""
    return {}


def route_after_check(state: ExtractorState) -> str:
    """Retry the extraction once when almost nothing came back."""
    record = state.get("record", {})
    if not state.get("documents"):
        return "done"
    if len(record) < 5 and state.get("attempts", 0) < 2:
        cprint("[bright_yellow]Extractor: poor extraction, retrying once[/bright_yellow]")
        return "extract"
    return "done"


FLAT_FIELD_HINTS = {"patient_id", "patient_name", "medications", "total_amount",
                    "payment_status", "tests", "discharge_diagnosis"}


def _flatten_record(record: dict) -> dict:
    """
    The LLM sometimes groups the fields per document, like
        {"discharge_report": {...}, "bill": {...}}
    The validation step expects one flat record, so those groups are merged up.
    """
    flat: dict = {}
    for key, value in (record or {}).items():
        if isinstance(value, dict) and FLAT_FIELD_HINTS & set(value.keys()):
            for inner_key, inner_value in value.items():
                if inner_key not in flat or flat[inner_key] in (None, "", [], {}):
                    flat[inner_key] = inner_value
        elif key not in flat or flat[key] in (None, "", [], {}):
            flat[key] = value
    return flat


def _merge_medication_rows(llm_rows, parsed_rows) -> list:
    """
    Fills the prescription columns the LLM dropped with the values of the
    rule-based parse of the same document.

    A row is only completed from its own counterpart: rows are matched on
    `sl_no` first and on the canonical medicine name second. A row that
    matches neither is left exactly as the LLM returned it - copying the
    remarks of one medicine onto another would be worse than a gap.
    """
    llm_rows = [row for row in (llm_rows or []) if isinstance(row, dict)]
    parsed_rows = [row for row in (parsed_rows or []) if isinstance(row, dict)]
    if not parsed_rows:
        return llm_rows
    if not llm_rows:
        return parsed_rows

    by_sl_no = {str(row.get("sl_no")): row for row in parsed_rows
                if row.get("sl_no") not in (None, "")}
    by_name = {canonical_med_name(str(row.get("medicine_name") or "")): row
               for row in parsed_rows if row.get("medicine_name")}

    merged = []
    for row in llm_rows:
        name = canonical_med_name(str(row.get("medicine_name") or row.get("name") or ""))
        source = by_sl_no.get(str(row.get("sl_no"))) or by_name.get(name) or {}
        filled = dict(row)
        for key, value in source.items():
            if filled.get(key) in (None, "", [], {}):
                filled[key] = value
        merged.append(filled)
    return merged


def _json_from_answer(answer: str) -> dict:
    """Pulls the JSON object out of an LLM answer (fences are tolerated)."""
    text = (answer or "").strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_extractor_graph():
    """StateGraph + InMemorySaver, as in the LangGraph reference."""
    builder = StateGraph(ExtractorState)
    builder.add_node("harvest", harvest_node)
    builder.add_node("load_prompt", load_prompt_node)
    builder.add_node("extract", extract_node)
    builder.add_node("check", check_node)

    builder.add_edge(START, "harvest")
    builder.add_edge("harvest", "load_prompt")
    builder.add_edge("load_prompt", "extract")
    builder.add_edge("extract", "check")
    builder.add_conditional_edges("check", route_after_check,
                                  {"extract": "extract", "done": END})
    return builder.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# The agent object used by the A2A executor
# ---------------------------------------------------------------------------
class ClinicalExtractorAgent:
    """LangGraph agent that extracts structured clinical data (A2A port 8100)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.graph = build_extractor_graph()

    async def invoke(self, query: str, context_id: str) -> dict:
        """query = a patient id such as 'P1019' (or a sentence containing one)."""
        patient_id = _patient_id_from_query(query)
        trace_id = trace_id_for(patient_id)

        initial_state = {
            "patient_id": patient_id,
            "trace_id": trace_id,
            "documents": [],
            "prompt_text": "",
            "rules_text": "",
            "record": {},
            "attempts": 0,
            "messages": [HumanMessage(content=query)],
        }
        config = {"configurable": {"thread_id": context_id}}
        final_state = await self.graph.ainvoke(initial_state, config=config)

        result = {
            "agent": "clinical_extractor_agent",
            "patient_id": patient_id,
            "trace_id": trace_id,
            "document_count": len(final_state.get("documents", [])),
            "record": final_state.get("record", {}),
        }
        return {"is_task_complete": True,
                "content": json.dumps(result, ensure_ascii=False, default=str)}


def _patient_id_from_query(query: str) -> str:
    """Finds the patient id inside the A2A message text."""
    import re

    match = re.search(r"P\d{4}", query or "")
    return match.group(0) if match else (query or "").strip()


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = ClinicalExtractorAgent()
        answer = await agent.invoke("P1021", context_id="demo-extractor")
        cprint(json.loads(answer["content"]))

    asyncio.run(demo())
