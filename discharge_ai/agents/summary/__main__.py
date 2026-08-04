"""
discharge_ai/agents/summary/__main__.py
=======================================

A2A server of the Discharge Summary Generator Agent.
    Google ADK | port 8104 | STREAMING | Tools + Prompts

Run:
    python -m discharge_ai.agents.summary
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.summary.agent_executor import SummaryAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_SUMMARY

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_SUMMARY)
def main(host, port):        # noqa: ARG001
    try:
        summary_skill = AgentSkill(
            id="patient_friendly_summary",
            name="Patient-Friendly Discharge Summary",
            description="Streams a plain-English discharge summary section by "
                        "section: patient, medicines, labs, bill and the "
                        "instructions with follow-up appointments.",
            tags=["Summary", "Streaming", "Patient Friendly", "Google ADK"],
            examples=["Write the discharge summary for P1019",
                      "Summarise P1023 for the patient"],
        )

        agent_card = build_agent_card(
            name="Discharge Summary Generator",
            description="Generates the patient-friendly discharge summary and streams "
                        "it section by section over A2A.",
            port=port,
            skills=[summary_skill],
            streaming=True,        # A2A STREAMING agent
        )

        run_a2a_server(agent_card, SummaryAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
