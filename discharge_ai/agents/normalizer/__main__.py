"""
discharge_ai/agents/normalizer/__main__.py
==========================================

A2A server of the Clinical Normalizer Agent.
    LangGraph | port 8102 | non-streaming | Tools + Sampling + Prompts

Run:
    python -m discharge_ai.agents.normalizer
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.normalizer.agent_executor import NormalizerAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_NORMALIZER

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_NORMALIZER)
def main(host, port):        # noqa: ARG001
    try:
        translation_skill = AgentSkill(
            id="clinical_translation",
            name="Clinical Translation",
            description="Translates clinical documents from Hindi, Spanish, German, "
                        "Dutch or French into English through the MCP Sampling "
                        "primitive and returns a translation confidence score.",
            tags=["Translation", "Multilingual", "MCP Sampling", "LangGraph"],
            examples=["Translate the discharge report of P1021",
                      "Der Patient erhielt Amoxicillin 500 mg TID PO."],
        )
        abbreviation_skill = AgentSkill(
            id="abbreviation_normalization",
            name="Medical Abbreviation Normalization",
            description="Expands medical abbreviations (BID = twice daily, "
                        "PO = by mouth, QHS = at bedtime, ...) using the MCP "
                        "medical-abbreviations resource.",
            tags=["Normalization", "Abbreviations", "MCP Resources"],
            examples=["Normalize: 1 tablet BID PO for 30 days"],
        )

        agent_card = build_agent_card(
            name="Clinical Normalizer Agent",
            description="Translates clinical text to English and normalizes medical "
                        "abbreviations, reporting a translation confidence score.",
            port=port,
            skills=[translation_skill, abbreviation_skill],
            streaming=False,
        )

        run_a2a_server(agent_card, NormalizerAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
