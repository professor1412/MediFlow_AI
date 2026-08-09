"""
discharge_ai/agents/normalizer/agent.py
=======================================

Clinical Normalizer Agent - LangGraph (spec 2.3), A2A port 8102.
MCP primitives used: Tools + Sampling + Prompts.

StateGraph:

    START -> load_documents -> translate -> expand -> confidence_gate -> END

    load_documents  : MCP Resource resource://discharge-report/{patient_id}
    translate       : MCP Tool medical_lang_bridge_tool
                      -> the server sends a SAMPLING request back to this agent,
                         our sampling_callback runs Nova Lite through LiteLLM
    expand          : MCP Resource resource://medical-abbreviations
    confidence_gate : rules.yaml translation.min_confidence decides whether the
                      case gets the 'low_translation_confidence' risk flag
"""

import json
import operator
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from rich import print as cprint

from discharge_ai.common.mcp_client import call_mcp_tool, get_mcp_prompt, read_mcp_resource
from discharge_ai.common.rules import TRANSLATION_CONFIDENCE_MIN
from discharge_ai.common.tracing import SpanTimer, trace_id_for
from discharge_ai.mcp_servers.clinical_logic import detect_language

MIN_CONFIDENCE = TRANSLATION_CONFIDENCE_MIN


class NormalizerState(TypedDict):
    patient_id: str
    trace_id: str
    source_text: str
    source_language: str
    english_text: str
    translation_confidence: float
    abbreviations: dict
    flags: list
    sampling_used: bool
    model_used: str
    messages: Annotated[List[BaseMessage], operator.add]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
async def load_documents_node(state: NormalizerState) -> dict:
    """MCP Resource: read the raw discharge text of the patient."""
    if state.get("source_text"):
        # The caller sent the text itself (used by the HITL dashboard)
        return {"source_language": detect_language(state["source_text"])}

    patient_id = state["patient_id"]
    with SpanTimer(state["trace_id"], "agent", "normalizer.load_documents") as span:
        span.inputs = {"patient_id": patient_id}
        text = await read_mcp_resource(f"resource://discharge-report/{patient_id}")
        span.outputs = {"characters": len(text)}

    language = detect_language(text)
    cprint(f"[cyan1]Normalizer:[/cyan1] {len(text)} chars, language = {language}")
    return {"source_text": text, "source_language": language,
            "messages": [HumanMessage(content=f"Loaded {len(text)} characters")]}


async def translate_node(state: NormalizerState) -> dict:
    """
    MCP Tool + SAMPLING: the Medical Lang Bridge Tool runs on the MCP server,
    but the LLM call comes back to this agent through the sampling callback.
    """
    with SpanTimer(state["trace_id"], "sampling", "normalizer.translate") as span:
        span.inputs = {"source_language": state["source_language"],
                       "chars": len(state["source_text"])}

        # The MCP Prompt is fetched too, so the Prompts primitive is exercised
        # by this agent as well (the tool uses the same template server-side).
        await get_mcp_prompt("abbreviation-normalization-prompt",
                             {"source_language": state["source_language"]})

        answer = await call_mcp_tool(
            "medical_lang_bridge_tool",
            {"text": state["source_text"][:6000],
             "source_language": state["source_language"]},
        )
        span.outputs = {"confidence": answer.get("translation_confidence"),
                        "sampling_used": answer.get("sampling_used")}

    cprint(f"[cyan1]Normalizer:[/cyan1] sampling_used="
           f"{answer.get('sampling_used')} model={answer.get('model_used')} "
           f"confidence={answer.get('translation_confidence')}")

    return {
        "english_text": answer.get("english_text", ""),
        "translation_confidence": float(answer.get("translation_confidence", 0.0)),
        "sampling_used": bool(answer.get("sampling_used", False)),
        "model_used": str(answer.get("model_used", "")),
        "messages": [HumanMessage(content="Translated to English")],
    }


async def expand_node(state: NormalizerState) -> dict:
    """MCP Resource: expand any medical abbreviation the LLM left behind."""
    raw = await read_mcp_resource("resource://medical-abbreviations")
    try:
        abbreviations = json.loads(raw)
    except json.JSONDecodeError:
        abbreviations = {}

    text = state["english_text"]
    expanded_count = 0
    for short, long in abbreviations.items():
        marker = f" {short} "
        if marker in f" {text} ":
            text = text.replace(short, f"{short} ({long})")
            expanded_count += 1

    cprint(f"[cyan1]Normalizer:[/cyan1] expanded {expanded_count} abbreviations")
    return {"english_text": text, "abbreviations": abbreviations}


def confidence_gate_node(state: NormalizerState) -> dict:
    """
    rules.yaml -> quality_thresholds.translation_confidence_min: a translation
    below the threshold is never auto-approved. Two flags are raised: the scored
    one (`low_translation_confidence`) and the hard guardrail
    (`translation_confidence_below_threshold`) that forces HITL on its own.
    """
    flags = list(state.get("flags", []))
    if state["source_language"] != "en" and \
            state["translation_confidence"] < MIN_CONFIDENCE:
        flags += ["low_translation_confidence",
                  "translation_confidence_below_threshold"]
        cprint(f"[bright_yellow]Normalizer: confidence "
               f"{state['translation_confidence']} < {MIN_CONFIDENCE} -> flagged"
               f"[/bright_yellow]")
    return {"flags": flags}


def build_normalizer_graph():
    """StateGraph + InMemorySaver."""
    builder = StateGraph(NormalizerState)
    builder.add_node("load_documents", load_documents_node)
    builder.add_node("translate", translate_node)
    builder.add_node("expand", expand_node)
    builder.add_node("confidence_gate", confidence_gate_node)

    builder.add_edge(START, "load_documents")
    builder.add_edge("load_documents", "translate")
    builder.add_edge("translate", "expand")
    builder.add_edge("expand", "confidence_gate")
    builder.add_edge("confidence_gate", END)
    return builder.compile(checkpointer=InMemorySaver())


class ClinicalNormalizerAgent:
    """LangGraph agent that translates and normalizes clinical text (port 8102)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.graph = build_normalizer_graph()

    async def invoke(self, query: str, context_id: str) -> dict:
        """
        query is either a patient id ('P1021') or free clinical text to
        translate. Anything longer than 40 characters is treated as text.
        """
        import re

        match = re.search(r"P\d{4}", query or "")
        patient_id = match.group(0) if match else ""
        source_text = "" if (patient_id and len(query) < 40) else query

        trace_id = trace_id_for(patient_id or "adhoc")
        initial_state = {
            "patient_id": patient_id,
            "trace_id": trace_id,
            "source_text": source_text,
            "source_language": "",
            "english_text": "",
            "translation_confidence": 0.0,
            "abbreviations": {},
            "flags": [],
            "sampling_used": False,
            "model_used": "",
            "messages": [HumanMessage(content=query)],
        }
        config = {"configurable": {"thread_id": context_id}}
        final_state = await self.graph.ainvoke(initial_state, config=config)

        result = {
            "agent": "clinical_normalizer_agent",
            "patient_id": patient_id,
            "trace_id": trace_id,
            "source_language": final_state.get("source_language"),
            "english_text": final_state.get("english_text", ""),
            "translation_confidence": final_state.get("translation_confidence", 0.0),
            "sampling_used": final_state.get("sampling_used", False),
            "model_used": final_state.get("model_used", ""),
            "flags": final_state.get("flags", []),
        }
        return {"is_task_complete": True,
                "content": json.dumps(result, ensure_ascii=False, default=str)}


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = ClinicalNormalizerAgent()
        answer = await agent.invoke("P1021", context_id="demo-normalizer")
        result = json.loads(answer["content"])
        cprint({key: value for key, value in result.items() if key != "english_text"})
        cprint(f"[green_yellow]{result['english_text'][:600]}[/green_yellow]")

    asyncio.run(demo())
