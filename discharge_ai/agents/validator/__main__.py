"""
discharge_ai/agents/validator/__main__.py
=========================================

A2A server of the Clinical Validation Agent.
    LangGraph | port 8101 | non-streaming | Tools + Elicitation + Resources

Run:
    python -m discharge_ai.agents.validator
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.validator.agent_executor import ValidatorAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_VALIDATOR

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_VALIDATOR)
def main(host, port):        # noqa: ARG001
    try:
        completeness_skill = AgentSkill(
            id="completeness_validation",
            name="Clinical Completeness Validation",
            description="Checks a discharge record against the required and blocking "
                        "fields of rules.yaml and asks the human reviewer for the "
                        "missing values through the MCP Elicitation primitive.",
            tags=["Validation", "Completeness", "MCP Elicitation", "HITL"],
            examples=["Validate the discharge record of P1019"],
        )
        cross_validation_skill = AgentSkill(
            id="ehr_cross_validation",
            name="EHR Cross-Validation",
            description="Cross-checks discharge medications, allergies, diagnoses, "
                        "labs, follow-ups, physician approval and bill settlement "
                        "against the Mock EHR, then scores the discharge risk.",
            tags=["Cross-Validation", "Mock EHR", "Risk Score", "Allergy Check"],
            examples=["Cross-validate P1024 against the EHR",
                      "Is the discharge of P1021 safe to release?"],
        )

        agent_card = build_agent_card(
            name="Clinical Validation Agent",
            description="Validates completeness and cross-checks the discharge record "
                        "against the Mock EHR, returns risk level, recommendation and "
                        "the JSON/HTML audit report.",
            port=port,
            skills=[completeness_skill, cross_validation_skill],
            streaming=False,
        )

        run_a2a_server(agent_card, ValidatorAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
