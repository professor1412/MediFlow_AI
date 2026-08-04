"""
discharge_ai/host/app.py
========================

Gradio UI of the Host Orchestrator (spec Table 14) - http://127.0.0.1:8083

Three tabs:
    1. Chat            - talk to the ADK host agent, it delegates over A2A
    2. Discharge Case  - run the full pipeline for one patient
    3. Remote Agents   - the AgentCards discovered over A2A

Run:
    python -m discharge_ai.host.app
"""

import asyncio
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr        # noqa: E402 - the env var must be set before the import
from rich import print as cprint

from discharge_ai.agents.adk_common import run_adk_agent
from discharge_ai.common.config import HOST_IP, PORT_HOST
from discharge_ai.common.documents import list_patient_ids
from discharge_ai.host.host_agent import HostAgent

# The host is created once when the app starts
HOST: HostAgent | None = None
ADK_AGENT = None


async def _startup():
    """Discovers the remote agents and builds the ADK host agent."""
    global HOST, ADK_AGENT
    HOST = await HostAgent.create()
    ADK_AGENT = HOST.create_agent()
    return HOST


async def chat_with_host(message: str, history):
    """Tab 1 - the ADK host agent answers and delegates where needed."""
    if not message.strip():
        return "Please type a question."
    try:
        return await run_adk_agent(ADK_AGENT, message, session_id="gradio-host")
    except Exception as error:      # noqa: BLE001
        return f"The host agent failed: {error}"


async def run_pipeline(patient_id: str):
    """Tab 2 - runs monitor -> extract -> normalize -> validate -> summary."""
    if not patient_id:
        return "Choose a patient first.", "", ""

    result = await HOST.run_discharge_pipeline(patient_id)
    validation = result.get("validation", {})
    risk = validation.get("risk", {})

    overview = (
        f"## Discharge case {patient_id}\n\n"
        f"| Step | Result |\n|---|---|\n"
        f"| Documents found | {result['monitor'].get('document_count', 0)} |\n"
        f"| Extracted fields | {result['extraction'].get('fields', 0)} |\n"
        f"| Patient | {result['extraction'].get('patient_name', '')} |\n"
        f"| Language | {result['normalization'].get('source_language', '')} |\n"
        f"| Translation confidence | "
        f"{result['normalization'].get('translation_confidence', '')} |\n"
        f"| Completeness | {validation.get('completeness_score', '')} % |\n"
        f"| Risk level | **{risk.get('risk_level', '')}** "
        f"(score {risk.get('risk_score', '')}) |\n"
        f"| Recommendation | {risk.get('recommendation', '')} |\n"
        f"| Discharge blocked | {risk.get('discharge_blocked', '')} |\n"
        f"| Final decision | **{result.get('final_decision', '')}** |\n"
        f"| LangFuse trace | `{result.get('trace_id', '')}` |\n"
    )

    issues = validation.get("issues", [])
    if issues:
        issue_table = "## Cross-validation issues\n\n| Rule | Severity | Description | Action |\n|---|---|---|---|\n"
        for issue in issues:
            issue_table += (f"| {issue['rule_id']} | {issue['severity']} | "
                            f"{issue['description']} | {issue['action']} |\n")
    else:
        issue_table = "## Cross-validation issues\n\nNo issues found."

    summary = result.get("summary", {})
    summary_text = (summary.get("text") or
                    f"_No summary generated: {summary.get('reason', '')}_")

    return overview, issue_table, summary_text


def show_remote_agents():
    """Tab 3 - the AgentCards that were discovered over A2A."""
    rows = "| Agent | Online | Streaming | Skills | URL |\n|---|---|---|---|---|\n"
    for agent in HOST.list_remote_agents():
        skills = ", ".join(skill["skill_title"] for skill in agent.get("skills", []))
        rows += (f"| {agent['name']} | {agent.get('online')} | "
                 f"{agent.get('streaming', False)} | {skills} | {agent['url']} |\n")
    return rows


def build_ui() -> gr.Blocks:
    """The Gradio interface."""
    patients = list_patient_ids()

    # analytics_enabled=False keeps the UI from calling the Gradio servers
    with gr.Blocks(title="Discharge AI - Host Orchestrator", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Hospital Discharge AI - Host Orchestrator\n"
            "Google ADK host agent - talks to six remote agents over the A2A protocol "
            "(LangGraph, Google ADK and Agno) and to two MCP servers."
        )

        with gr.Tab("Chat with the host"):
            gr.ChatInterface(
                fn=chat_with_host,
                analytics_enabled=False,
                examples=[
                    "Which discharge documents are waiting?",
                    "Process P1019 end to end",
                    "Which patients have a penicillin allergy and were prescribed amoxicillin?",
                    "Is the discharge of P1021 safe to release?",
                ],
            )

        with gr.Tab("Run a discharge case"):
            with gr.Row():
                patient_dropdown = gr.Dropdown(
                    choices=patients, value=patients[0] if patients else None,
                    label="Patient"
                )
                run_button = gr.Button("Run the full pipeline", variant="primary")
            overview_output = gr.Markdown()
            issues_output = gr.Markdown()
            summary_output = gr.Markdown()
            run_button.click(run_pipeline, inputs=patient_dropdown,
                             outputs=[overview_output, issues_output, summary_output])

        with gr.Tab("Remote agents"):
            agents_output = gr.Markdown()
            refresh_button = gr.Button("Refresh the agent cards")
            refresh_button.click(show_remote_agents, outputs=agents_output)
            demo.load(show_remote_agents, outputs=agents_output)

    return demo


def main():
    """Entry point for the Gradio host application."""
    asyncio.get_event_loop().run_until_complete(_startup())
    cprint(f"[cyan1]Host Orchestrator UI on http://{HOST_IP}:{PORT_HOST}[/cyan1]")
    build_ui().launch(server_name=HOST_IP, server_port=PORT_HOST, share=False)


if __name__ == "__main__":
    main()
