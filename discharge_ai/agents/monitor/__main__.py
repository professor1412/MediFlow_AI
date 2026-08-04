"""
discharge_ai/agents/monitor/__main__.py
=======================================

A2A server of the Discharge Monitor Agent.
    Google ADK | port 8103 | non-streaming | Tools + Roots

Run:
    python -m discharge_ai.agents.monitor
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.monitor.agent_executor import MonitorAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_MONITOR

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_MONITOR)
def main(host, port):        # noqa: ARG001
    try:
        monitor_skill = AgentSkill(
            id="discharge_document_monitoring",
            name="Discharge Document Monitoring",
            description="Scans the Roots-scoped incoming folder for new discharge "
                        "reports, lab reports and hospital bills and reports which "
                        "patients are waiting to be processed.",
            tags=["Monitoring", "MCP Roots", "Google ADK", "Input Folder"],
            examples=["Which discharge documents are waiting?",
                      "Check if P1021 has new documents"],
        )

        agent_card = build_agent_card(
            name="Discharge Monitor Agent",
            description="Watches the hospital input folder through the MCP Roots "
                        "primitive and lists the new discharge documents.",
            port=port,
            skills=[monitor_skill],
            streaming=False,
        )

        run_a2a_server(agent_card, MonitorAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
