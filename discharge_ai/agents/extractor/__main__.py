"""
discharge_ai/agents/extractor/__main__.py
=========================================

A2A server of the Clinical Extractor Agent.
    LangGraph | port 8100 | non-streaming | Tools + Resources + Prompts

Run:
    python -m discharge_ai.agents.extractor
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.extractor.agent_executor import ExtractorAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_EXTRACTOR

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_EXTRACTOR)
def main(host, port):        # noqa: ARG001 - host kept for the CLI shape
    try:
        extraction_skill = AgentSkill(
            id="clinical_data_extraction",
            name="Clinical Data Extraction",
            description="Extracts structured clinical data (demographics, diagnosis, "
                        "medications, labs, bill) from discharge reports, lab reports "
                        "and hospital bills in any supported language and format.",
            tags=["Extraction", "Discharge Report", "Lab Report", "Bill",
                  "Multilingual", "LangGraph"],
            examples=["Extract the discharge data of P1019",
                      "P1021"],
        )

        agent_card = build_agent_card(
            name="Clinical Extractor Agent",
            description="Reads every incoming document of a patient through the MCP "
                        "Clinical Data Harvester Tool and returns one structured "
                        "clinical record as JSON.",
            port=port,
            skills=[extraction_skill],
            streaming=False,
        )

        run_a2a_server(agent_card, ExtractorAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
