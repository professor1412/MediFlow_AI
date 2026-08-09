"""
discharge_ai/host/host_agent.py
===============================

Host Orchestrator - Google ADK (spec Table 6), port 8083, A2A client.

The host does not do any clinical work itself. It discovers the six remote
agents through their AgentCards and delegates the work to them over A2A:

    Discharge Monitor (8103)  -> which documents are waiting
    Clinical Extractor (8100) -> structured record
    Clinical Normalizer (8102)-> English text + translation confidence
    Clinical Validation (8101)-> completeness + EHR cross-validation + risk
    Summary Generator (8104)  -> patient-friendly summary   [A2A STREAMING]
    RAG Q&A (8105)            -> question answering         [A2A STREAMING]

`run_discharge_pipeline` runs the whole case in the right order; the LLM of the
host can also call the agents one by one when a user asks for something else.
"""

import json

from google.adk.agents import LlmAgent
from rich import print as cprint

from discharge_ai.agents.a2a_common import fetch_agent_card, send_message, send_message_streaming
from discharge_ai.common.config import load_a2a_servers
from discharge_ai.common.hitl import summary_release_gate
from discharge_ai.common.llm import llmADK
from discharge_ai.common.tracing import SpanTimer, trace_id_for

A2A_SERVERS = load_a2a_servers()

INSTRUCTION = """You are the Host Orchestrator of the hospital discharge system
of St. Marian Regional Medical Center.

**Role:** you delegate every request to the right remote agent. You never
answer clinical questions from your own knowledge.

**Discovery**
- Use `list_remote_agents` to see which agents exist and what they can do.

**Task delegation**
- Use `run_discharge_pipeline` when the user wants a patient processed
  end to end ("process P1019", "run the pipeline for P1021").
- Use `ask_clinical_question` for questions about the patient records.
- Use `send_task_to_agent` when only one specific agent is needed.

**Important**
- Always present the complete response of the remote agent to the user.
- Never ask the user for permission before contacting an agent.
- If an agent reports that a discharge is blocked, say so clearly and give the
  reason and the risk level.
"""


class RemoteAgentConnection:
    """Holds the connection details of one remote A2A agent."""

    def __init__(self, agent_name: str, agent_url: str, card=None):
        self.agent_name = agent_name
        self.agent_url = agent_url
        self.card = card

    @property
    def streaming(self) -> bool:
        return bool(getattr(getattr(self.card, "capabilities", None), "streaming", False))

    def describe(self) -> dict:
        """The information the host LLM sees about this agent."""
        if not self.card:
            return {"name": self.agent_name, "url": self.agent_url, "online": False}
        return {
            "name": self.card.name,
            "description": self.card.description,
            "url": self.agent_url,
            "online": True,
            "streaming": self.streaming,
            "skills": [
                {
                    "skill_title": skill.name,
                    "skill_description": skill.description,
                    "skill_example": skill.examples or "Not Mentioned",
                    "skill_tags": skill.tags or "Not Provided",
                }
                for skill in (self.card.skills or [])
            ],
        }


class HostAgent:
    """
    The host agent: chooses which remote agents to send the tasks to and
    coordinates their work.
    """

    def __init__(self):
        self.connections: dict[str, RemoteAgentConnection] = {}
        self.agents_text: str = ""

    @classmethod
    async def create(cls) -> "HostAgent":
        """Creates the host and fetches every remote AgentCard (discovery)."""
        instance = cls()
        for agent_key, agent_url in A2A_SERVERS.items():
            card = await fetch_agent_card(agent_url)
            connection = RemoteAgentConnection(agent_key, agent_url, card)
            name = card.name if card else agent_key
            instance.connections[name] = connection
            if card:
                cprint(f"[green_yellow]Discovered:[/green_yellow] {name} "
                       f"({agent_url}, streaming={connection.streaming})")
            else:
                cprint(f"[bright_red]Offline:[/bright_red] {agent_key} ({agent_url})")

        instance.agents_text = "\n".join(
            json.dumps(connection.describe(), default=str)
            for connection in instance.connections.values()
        )
        return instance

    # -----------------------------------------------------------------
    # Tools of the host agent
    # -----------------------------------------------------------------
    def list_remote_agents(self) -> list:
        """Lists the remote agents this host can delegate work to.

        Returns:
            list of agents with their name, description, skills and status.
        """
        return [connection.describe() for connection in self.connections.values()]

    async def send_task_to_agent(self, agent_name: str, message: str) -> dict:
        """Sends one task to one remote agent over the A2A protocol.

        Args:
            agent_name: name of the agent, e.g. 'Clinical Validation Agent'.
            message: the task text, usually a patient id such as 'P1019'.

        Returns:
            dict with the answer of the remote agent.
        """
        connection = self._find(agent_name)
        if connection is None:
            return {"error": f"Agent '{agent_name}' not found. "
                             f"Known agents: {list(self.connections)}"}

        if connection.streaming:
            chunks = []
            async for chunk in send_message_streaming(connection.agent_url, message):
                chunks.append(chunk)
            answer = chunks[-1] if chunks else ""
        else:
            answer = await send_message(connection.agent_url, message)

        return {"agent": connection.agent_name, "answer": _maybe_json(answer)}

    async def run_discharge_pipeline(self, patient_id: str) -> dict:
        """Runs the complete discharge pipeline for one patient.

        Order: monitor -> extract -> normalize -> validate -> summary.
        The summary is only generated when the validation did not block the
        discharge; a blocked case goes to the HITL dashboard instead.

        Args:
            patient_id: patient id such as 'P1019'.

        Returns:
            dict with the result of every step.
        """
        trace_id = trace_id_for(patient_id)
        steps: dict = {"patient_id": patient_id, "trace_id": trace_id}

        with SpanTimer(trace_id, "agent", "host.run_discharge_pipeline") as span:
            span.inputs = {"patient_id": patient_id}

            # 1. Monitor: are there documents for this patient?
            monitor = await self._call("Discharge Monitor Agent", f"Check {patient_id}")
            steps["monitor"] = {"document_count": monitor.get("document_count", 0),
                                "patients": monitor.get("patients", [])}

            # 2. Extractor: structured record
            extraction = await self._call("Clinical Extractor Agent",
                                          f"Extract the discharge data of {patient_id}")
            record = extraction.get("record", {})
            steps["extraction"] = {"fields": len(record),
                                   "patient_name": record.get("patient_name", "")}

            # 3. Normalizer: English text + translation confidence
            normalization = await self._call("Clinical Normalizer Agent", patient_id)
            steps["normalization"] = {
                "source_language": normalization.get("source_language"),
                "translation_confidence": normalization.get("translation_confidence"),
                "sampling_used": normalization.get("sampling_used"),
            }

            # 4. Validation: completeness + EHR cross-validation + risk
            validation = await self._call(
                "Clinical Validation Agent",
                f"{patient_id} {json.dumps({'record': record}, default=str)}",
            )
            steps["validation"] = {
                "decision": validation.get("decision"),
                "completeness_score": validation.get("completeness_score"),
                "issues": validation.get("issues", []),
                "risk": validation.get("risk", {}),
                "report": validation.get("report", {}),
            }

            # 5. Summary: only for cases the release gate lets through
            # (not blocked, and never after a reviewer rejected the case)
            gate = summary_release_gate(patient_id, validation.get("risk", {}))
            blocked = not gate["allowed"]
            if blocked:
                steps["summary"] = {"generated": False, "reason": gate["reason"]}
            else:
                summary = await self._call(
                    "Discharge Summary Generator",
                    f"Write the discharge summary for {patient_id}",
                )
                steps["summary"] = {"generated": True,
                                    "text": summary.get("text", "")}

            steps["final_decision"] = ("HITL_REQUIRED" if blocked else "AUTO_APPROVED")
            span.outputs = {"final_decision": steps["final_decision"]}

        return steps

    async def ask_clinical_question(self, question: str) -> dict:
        """Asks the RAG Q&A agent a question about the discharge records.

        Args:
            question: the question, optionally containing a patient id.

        Returns:
            dict with the answer, its sources and the RAG Triad scores.
        """
        answer = await self._call("Clinical RAG Q&A Agent", question)
        return answer

    # -----------------------------------------------------------------
    def _find(self, agent_name: str) -> RemoteAgentConnection | None:
        """Finds an agent by (partial) name."""
        if agent_name in self.connections:
            return self.connections[agent_name]
        for name, connection in self.connections.items():
            if agent_name.lower() in name.lower() or agent_name == connection.agent_name:
                return connection
        return None

    async def _call(self, agent_name: str, message: str) -> dict:
        """Sends a message to one agent and returns its answer as a dict."""
        result = await self.send_task_to_agent(agent_name, message)
        answer = result.get("answer", {})
        return answer if isinstance(answer, dict) else {"text": answer}

    def create_agent(self) -> LlmAgent:
        """The Google ADK agent with the four delegation tools."""
        return LlmAgent(
            name="host_orchestrator",
            description="Coordinates the six remote discharge agents over A2A.",
            model=llmADK(),
            instruction=f"{INSTRUCTION}\n\n**Available Agents:**\n{self.agents_text}",
            tools=[
                self.list_remote_agents,
                self.send_task_to_agent,
                self.run_discharge_pipeline,
                self.ask_clinical_question,
            ],
        )


def _maybe_json(text: str):
    """Remote agents answer with JSON; keep the text when it is not JSON."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


if __name__ == "__main__":
    import asyncio

    async def demo():
        host = await HostAgent.create()
        cprint(f"\n[cyan1]Remote agents:[/cyan1] "
               f"{[a['name'] for a in host.list_remote_agents()]}")
        result = await host.run_discharge_pipeline("P1019")
        cprint("\n[bright_yellow]Pipeline result for P1019[/bright_yellow]")
        cprint({key: value for key, value in result.items() if key != "summary"})
        cprint(f"[green_yellow]Summary generated:[/green_yellow] "
               f"{result['summary'].get('generated')}")

    asyncio.run(demo())
