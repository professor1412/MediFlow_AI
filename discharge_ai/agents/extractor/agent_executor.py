"""
discharge_ai/agents/extractor/agent_executor.py
===============================================

A2A AgentExecutor of the Clinical Extractor Agent (non-streaming, port 8100).
It receives the A2A message, runs the LangGraph agent and puts the result
back on the event queue as a task artifact.
"""

import logging

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import InternalError, Part, TaskState, TextPart, UnsupportedOperationError
from a2a.utils import new_task
from a2a.utils.errors import ServerError
from rich import print as cprint

from discharge_ai.agents.extractor.agent import ClinicalExtractorAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExtractorAgentExecutor(AgentExecutor):
    """Runs the Clinical Extractor Agent for one A2A request."""

    def __init__(self):
        self.agent = ClinicalExtractorAgent()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context:
            raise ServerError(error=InternalError())

        query = context.get_user_input()
        task = context.current_task

        cprint(f"[cyan1]Extractor A2A request:[/cyan1] [green_yellow]{query}[/green_yellow]")

        if not task:
            task = new_task(context.message)        # type: ignore[arg-type]
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(TaskState.working)

        try:
            result = await self.agent.invoke(query, task.context_id)
            if result["is_task_complete"]:
                await updater.add_artifact(
                    [Part(root=TextPart(text=result["content"]))],
                    name="extracted_clinical_record",
                )
                await updater.complete()
        except Exception as error:      # noqa: BLE001
            logger.error("Extractor agent failed: %s", error)
            await updater.failed()
            raise

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise ServerError(error=UnsupportedOperationError())
