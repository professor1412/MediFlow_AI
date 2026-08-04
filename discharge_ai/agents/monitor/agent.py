"""
discharge_ai/agents/monitor/agent.py
====================================

Discharge Monitor Agent - Google ADK (spec 2.1), A2A port 8103.
MCP primitives used: Tools + Roots.

The agent scans the incoming document folder for new discharge files. It never
receives a raw path: the folder is declared as an MCP Root by the client
(common/mcp_client.py -> list_roots_callback) and the Clinical Watcher Tool on
the MCP server discovers it with ctx.list_roots().

    ADK LlmAgent
      +-- watch_discharge_folder   -> MCP Tool clinical_watcher_tool  (Roots)
      +-- list_known_patients      -> patient ids that have documents
"""

import json

from google.adk.agents import LlmAgent
from rich import print as cprint

from discharge_ai.agents.adk_common import run_adk_agent
from discharge_ai.common.llm import llmADK
from discharge_ai.common.mcp_client import call_mcp_tool
from discharge_ai.common.tracing import SpanTimer, trace_id_for

INSTRUCTION = """You are the Discharge Monitor Agent of St. Marian Regional
Medical Center.

Your job is to report which patient discharge documents are waiting to be
processed in the monitored input folder.

## INSTRUCTIONS
- Always use the `watch_discharge_folder` tool - never guess file names.
- The folder itself comes from the MCP Roots primitive, so you never pass a path.
- Report the patient ids, the number of documents and the document types.
- Answer with a short structured summary. Use bullet points.
"""


# ---------------------------------------------------------------------------
# Tools of the ADK agent (both forward to the MCP server)
# ---------------------------------------------------------------------------
async def watch_discharge_folder(patient_id: str = "") -> dict:
    """Detects the discharge documents waiting in the Roots-scoped input folder.

    Args:
        patient_id: optional patient id filter such as 'P1019'. Empty = all.

    Returns:
        dict with the declared roots, the discovered documents and the patients.
    """
    with SpanTimer(trace_id_for(patient_id or "monitor"), "tool",
                   "monitor.watch_discharge_folder") as span:
        span.inputs = {"patient_id": patient_id}
        result = await call_mcp_tool("clinical_watcher_tool",
                                     {"patient_id": patient_id or None})
        span.outputs = {"document_count": result.get("document_count", 0)}
    return result


async def list_known_patients() -> dict:
    """Lists every patient id that currently has documents in the input folder.

    Returns:
        dict with the patient ids and how many documents each of them has.
    """
    result = await call_mcp_tool("clinical_watcher_tool", {"patient_id": None})
    counts: dict = {}
    for document in result.get("new_documents", []):
        counts[document["patient_id"]] = counts.get(document["patient_id"], 0) + 1
    return {"patients": sorted(counts), "documents_per_patient": counts}


def build_monitor_agent() -> LlmAgent:
    """The ADK agent with its two tools."""
    return LlmAgent(
        name="discharge_monitor_agent",
        description="Monitors the incoming folder for new patient discharge files.",
        model=llmADK(),
        instruction=INSTRUCTION,
        tools=[watch_discharge_folder, list_known_patients],
    )


class DischargeMonitorAgent:
    """Google ADK agent that watches the input folder (A2A port 8103)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.agent = build_monitor_agent()

    async def invoke(self, query: str, context_id: str) -> dict:
        """query examples: 'any new documents?' or 'check P1021'."""
        trace_id = trace_id_for("monitor")
        with SpanTimer(trace_id, "agent", "discharge_monitor_agent") as span:
            span.inputs = {"query": query}
            answer = await run_adk_agent(self.agent, query, session_id=context_id)
            span.outputs = {"answer_chars": len(answer)}

        # The A2A client also wants the machine readable list, not only the text
        watch_result = await watch_discharge_folder("")
        result = {
            "agent": "discharge_monitor_agent",
            "trace_id": trace_id,
            "summary": answer,
            "roots_declared": watch_result.get("roots_declared", []),
            "document_count": watch_result.get("document_count", 0),
            "patients": watch_result.get("patients", []),
            "new_documents": watch_result.get("new_documents", []),
        }
        return {"is_task_complete": True,
                "content": json.dumps(result, ensure_ascii=False, default=str)}


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = DischargeMonitorAgent()
        answer = await agent.invoke("Which discharge documents are waiting?",
                                    context_id="demo-monitor")
        result = json.loads(answer["content"])
        cprint(f"[cyan1]Patients:[/cyan1] {result['patients']}")
        cprint(f"[cyan1]Documents:[/cyan1] {result['document_count']}")
        cprint(f"[cyan1]Roots:[/cyan1] {result['roots_declared']}")
        cprint(f"[green_yellow]{result['summary']}[/green_yellow]")

    asyncio.run(demo())
