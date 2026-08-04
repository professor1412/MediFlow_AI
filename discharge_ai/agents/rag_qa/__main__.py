"""
discharge_ai/agents/rag_qa/__main__.py
======================================

A2A server of the Clinical RAG Q&A Agent.
    Agno | port 8105 | STREAMING | MultiMCPTools + Prompts

Run:
    python -m discharge_ai.agents.rag_qa
"""

import sys

import click
from a2a.types import AgentSkill
from dotenv import load_dotenv

from discharge_ai.agents.a2a_common import build_agent_card, logger, run_a2a_server
from discharge_ai.agents.rag_qa.agent_executor import RagQaAgentExecutor
from discharge_ai.common.config import HOST_IP, PORT_RAG_QA

load_dotenv()


@click.command()
@click.option("--host", "host", default=HOST_IP)
@click.option("--port", "port", default=PORT_RAG_QA)
def main(host, port):        # noqa: ARG001
    try:
        qa_skill = AgentSkill(
            id="clinical_question_answering",
            name="Clinical Question Answering",
            description="Answers hospital administrator questions about the indexed "
                        "discharge records using a five-role Agentic RAG pipeline "
                        "(indexing, retrieval, augmentation, generation, reflection). "
                        "Out-of-context questions are answered with 'I don't know'.",
            tags=["RAG", "FAISS", "Agno", "Streaming", "RAG Triad"],
            examples=[
                "Which patients have a penicillin allergy and were prescribed amoxicillin?",
                "What is the total bill amount for P1021 and is it paid?",
                "Which discharges are blocked and why?",
            ],
        )

        agent_card = build_agent_card(
            name="Clinical RAG Q&A Agent",
            description="Context-aware question answering over the indexed discharge "
                        "documents, with prompt-injection and hallucination guardrails.",
            port=port,
            skills=[qa_skill],
            streaming=True,        # A2A STREAMING agent
        )

        run_a2a_server(agent_card, RagQaAgentExecutor(), port)
    except Exception as error:      # noqa: BLE001
        logger.error("An error occurred during server startup: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
