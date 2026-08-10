"""
discharge_ai/agents/validator/agent.py
======================================

Clinical Validation Agent - LangGraph (spec 2.4), A2A port 8101.
MCP primitives used: Tools + Elicitation + Resources.

StateGraph:

                                          +--> hitl_escalation --+
    START -> completeness -> cross_check -> risk -> route        +-> report -> END
                                          +--> auto_approve -----+

    completeness    : MCP Tool clinical_rules_engine_tool
                      -> non-blocking gaps trigger the ELICITATION primitive
    cross_check     : MCP Tool ehr_validation_tool  (+ cross-validation Resource)
    risk            : MCP Tool calculate_risk_score on the SECONDARY MCP server
                      (this is where the agent talks to both servers at once)
    route           : blocked / high risk -> HITL, otherwise auto-approve
    report          : MCP Tool clinical_insight_reporter_tool (JSON + HTML)
"""

import json
import operator
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from rich import print as cprint

from discharge_ai.common.guardrails import GuardrailManager
from discharge_ai.common.mcp_client import call_mcp_tool, get_mcp_prompt, read_mcp_resource
from discharge_ai.common.rules import missing_field_flag
from discharge_ai.common.tracing import SpanTimer, trace_id_for

GUARDRAILS = GuardrailManager()


class ValidatorState(TypedDict):
    patient_id: str
    trace_id: str
    record: dict
    completeness: dict
    validation: dict
    risk: dict
    guardrail: dict
    report: dict
    decision: str
    messages: Annotated[List[BaseMessage], operator.add]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
async def completeness_node(state: ValidatorState) -> dict:
    """MCP Tool + ELICITATION: check the required fields, ask for the missing ones."""
    patient_id = state["patient_id"]
    with SpanTimer(state["trace_id"], "agent", "validator.completeness") as span:
        span.inputs = {"patient_id": patient_id}
        completeness = await call_mcp_tool(
            "clinical_rules_engine_tool",
            {"patient_id": patient_id,
             "record_json": json.dumps(state.get("record", {}), default=str),
             "doc_type": "discharge_report"},
        )
        span.outputs = {"elicitation_action": completeness.get("elicitation_action"),
                        "blocked": completeness.get("blocked")}

    after = completeness.get("completeness_after", {})
    cprint(f"[cyan1]Validator:[/cyan1] completeness {after.get('completeness_score')}% "
           f"elicitation={completeness.get('elicitation_action')}")
    return {"completeness": completeness,
            "record": completeness.get("record", state.get("record", {})),
            "messages": [HumanMessage(content="Completeness checked")]}


async def cross_check_node(state: ValidatorState) -> dict:
    """MCP Tool + Resource: cross-validate the record against the Mock EHR."""
    patient_id = state["patient_id"]

    # The cross-validation rules themselves come from an MCP Resource
    await read_mcp_resource("resource://clinical-rules/cross-validation")
    await get_mcp_prompt("ehr-cross-validation-prompt", {"patient_id": patient_id})

    with SpanTimer(state["trace_id"], "agent", "validator.cross_check") as span:
        span.inputs = {"patient_id": patient_id}
        validation = await call_mcp_tool(
            "ehr_validation_tool",
            {"patient_id": patient_id,
             "record_json": json.dumps(state.get("record", {}), default=str)},
        )
        span.outputs = {"issues": len(validation.get("issues", []))}

    issues = validation.get("issues", [])
    cprint(f"[cyan1]Validator:[/cyan1] {len(issues)} cross-validation issues "
           f"({len([i for i in issues if i['severity'] == 'Critical'])} critical)")
    return {"validation": validation,
            "messages": [HumanMessage(content=f"{len(issues)} issues found")]}


async def risk_node(state: ValidatorState) -> dict:
    """SECONDARY MCP server: composite risk score for this discharge."""
    with SpanTimer(state["trace_id"], "agent", "validator.risk") as span:
        span.inputs = {"patient_id": state["patient_id"]}

        # rules.yaml scores every mandatory gap (`missing_mandatory_field`, with
        # the smaller weights for the soft demographic gaps). The prescription
        # table has its own hard guardrail.
        extra_flags = []
        completeness_after = state["completeness"].get("completeness_after", {})
        for field in completeness_after.get("missing_fields", []):
            extra_flags.append(missing_field_flag(field))
        prescriptions = completeness_after.get("prescription_completeness", {})
        if prescriptions.get("blocking_rows"):
            extra_flags.append("incomplete_prescription_fields")
        elif prescriptions.get("incomplete_rows"):
            extra_flags.append("missing_mandatory_field")
        if state["completeness"].get("elicitation_action") in ("decline", "cancel"):
            extra_flags.append("missing_mandatory_field")

        # The record this graph is working on is scored - not the documents on
        # disk. When a reviewer strikes a medicine off the prescription and
        # re-runs the check, the score has to follow the correction.
        risk = await call_mcp_tool(
            "calculate_risk_score",
            {"patient_id": state["patient_id"],
             "extra_flags": ",".join(extra_flags),
             "record_json": json.dumps(state.get("record", {}), default=str)},
        )
        span.outputs = {"risk_level": risk.get("risk_level"),
                        "risk_score": risk.get("risk_score")}

    cprint(f"[cyan1]Validator:[/cyan1] risk {risk.get('risk_level')} "
           f"(score {risk.get('risk_score')})")
    return {"risk": risk}


def route_after_risk(state: ValidatorState) -> str:
    """
    Only a case in the `auto_approve` tier of rules.yaml may be released
    without a human. Everything else - High risk, a blocked discharge, or a
    Medium case whose recommendation is 'Edit' - goes to the HITL dashboard.
    """
    risk = state.get("risk", {})
    blocked = bool(risk.get("discharge_blocked")) or \
        bool(state.get("completeness", {}).get("blocked"))
    guardrail = GUARDRAILS.needs_human_review(
        risk.get("risk_level", "High"), blocked, state["trace_id"]
    )
    auto_approve_tier = risk.get("routing_tier") == "auto_approve"
    if guardrail["hitl_required"] or not auto_approve_tier:
        return "hitl_escalation"
    return "auto_approve"


def hitl_escalation_node(state: ValidatorState) -> dict:
    """The case is blocked - a human reviewer must decide."""
    risk = state.get("risk", {})
    guardrail = GUARDRAILS.needs_human_review(
        risk.get("risk_level", "High"),
        bool(risk.get("discharge_blocked")) or bool(state["completeness"].get("blocked")),
        state["trace_id"],
    )
    cprint("[bright_red]Validator: HITL review required - discharge blocked[/bright_red]")
    return {"decision": "HITL_REQUIRED", "guardrail": guardrail}


def auto_approve_node(state: ValidatorState) -> dict:
    """Low risk and nothing blocking - the summary may be generated."""
    risk = state.get("risk", {})
    guardrail = GUARDRAILS.needs_human_review(risk.get("risk_level", "Low"), False,
                                              state["trace_id"])
    cprint("[green_yellow]Validator: auto-approved[/green_yellow]")
    return {"decision": "AUTO_APPROVED", "guardrail": guardrail}


async def report_node(state: ValidatorState) -> dict:
    """MCP Tool + Resources: write the JSON and HTML audit report."""
    with SpanTimer(state["trace_id"], "agent", "validator.report") as span:
        span.inputs = {"patient_id": state["patient_id"]}
        report = await call_mcp_tool(
            "clinical_insight_reporter_tool",
            {"patient_id": state["patient_id"],
             "validation_json": json.dumps(state.get("validation", {}), default=str),
             "completeness_json": json.dumps(state.get("completeness", {}), default=str),
             "trace_id": state["trace_id"]},
        )
        span.outputs = {"json_report_path": report.get("json_report_path")}

    cprint(f"[cyan1]Validator:[/cyan1] report written to "
           f"{report.get('json_report_path')}")
    return {"report": report}


def build_validator_graph():
    """StateGraph + InMemorySaver."""
    builder = StateGraph(ValidatorState)
    builder.add_node("completeness", completeness_node)
    builder.add_node("cross_check", cross_check_node)
    builder.add_node("risk", risk_node)
    builder.add_node("hitl_escalation", hitl_escalation_node)
    builder.add_node("auto_approve", auto_approve_node)
    builder.add_node("report", report_node)

    builder.add_edge(START, "completeness")
    builder.add_edge("completeness", "cross_check")
    builder.add_edge("cross_check", "risk")
    builder.add_conditional_edges(
        "risk",
        route_after_risk,
        {"hitl_escalation": "hitl_escalation", "auto_approve": "auto_approve"},
    )
    builder.add_edge("hitl_escalation", "report")
    builder.add_edge("auto_approve", "report")
    builder.add_edge("report", END)
    return builder.compile(checkpointer=InMemorySaver())


class ClinicalValidationAgent:
    """LangGraph agent for completeness + EHR cross-validation (port 8101)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.graph = build_validator_graph()

    async def invoke(self, query: str, context_id: str) -> dict:
        """
        query is a patient id, optionally followed by the extracted record as
        JSON (that is what the Host Orchestrator sends after extraction).
        """
        import re

        match = re.search(r"P\d{4}", query or "")
        patient_id = match.group(0) if match else (query or "").strip()

        record = {}
        start = (query or "").find("{")
        if start != -1:
            try:
                record = json.loads(query[start:])
                record = record.get("record", record)
            except json.JSONDecodeError:
                record = {}

        trace_id = trace_id_for(patient_id)
        initial_state = {
            "patient_id": patient_id,
            "trace_id": trace_id,
            "record": record,
            "completeness": {},
            "validation": {},
            "risk": {},
            "guardrail": {},
            "report": {},
            "decision": "",
            "messages": [HumanMessage(content=query[:200])],
        }
        config = {"configurable": {"thread_id": context_id}}
        final_state = await self.graph.ainvoke(initial_state, config=config)

        completeness_after = final_state["completeness"].get("completeness_after", {})
        result = {
            "agent": "clinical_validation_agent",
            "patient_id": patient_id,
            "trace_id": trace_id,
            "decision": final_state.get("decision"),
            "completeness_score": completeness_after.get("completeness_score"),
            "missing_blocking": completeness_after.get("missing_blocking", []),
            "missing_optional": completeness_after.get("missing_optional", []),
            "supporting_documents": final_state["completeness"].get(
                "supporting_documents", {}),
            "elicitation_action": final_state["completeness"].get("elicitation_action"),
            "issues": final_state["validation"].get("issues", []),
            "risk": final_state.get("risk", {}),
            "guardrail": final_state.get("guardrail", {}),
            "report": {
                "json_report_path": final_state["report"].get("json_report_path"),
                "html_report_path": final_state["report"].get("html_report_path"),
                "recommendation": final_state["report"].get("recommendation"),
            },
        }
        return {"is_task_complete": True,
                "content": json.dumps(result, ensure_ascii=False, default=str)}


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = ClinicalValidationAgent()
        for patient_id in ("P1019", "P1024"):
            answer = await agent.invoke(patient_id, context_id=f"demo-{patient_id}")
            result = json.loads(answer["content"])
            cprint(f"\n[bright_yellow]{patient_id}[/bright_yellow] -> "
                   f"{result['decision']} | risk {result['risk'].get('risk_level')} | "
                   f"{len(result['issues'])} issues | "
                   f"completeness {result['completeness_score']}%")

    asyncio.run(demo())
