"""
discharge_ai/agents/summary/agent_executor.py
=============================================

A2A AgentExecutor of the Discharge Summary Generator (STREAMING, port 8104).

Every finished section is pushed to the event queue as a working status update,
so the A2A client sees the summary grow:

    patient -> medicines -> labs -> bill -> instructions -> final artifact
"""

import json
import logging

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import InternalError, Part, TaskState, TextPart, UnsupportedOperationError
from a2a.utils import new_task
from a2a.utils.errors import ServerError
from rich import print as cprint

from discharge_ai.agents.summary.agent import DischargeSummaryAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SummaryAgentExecutor(AgentExecutor):
    """Streams the discharge summary section by section over A2A."""

    def __init__(self):
        self.agent = DischargeSummaryAgent()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not context:
            raise ServerError(error=InternalError())

        query = context.get_user_input()
        task = context.current_task

        cprint(f"[cyan1]Summary A2A request:[/cyan1] [green_yellow]{query}[/green_yellow]")

        if not task:
            task = new_task(context.message)        # type: ignore[arg-type]
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(TaskState.working)

        try:
            async for chunk in self.agent.stream(query, task.context_id):
                if not chunk["done"]:
                    # progressive delivery: one event per finished section
                    await updater.update_status(
                        TaskState.working,
                        message=updater.new_agent_message(
                            [Part(root=TextPart(
                                text=f"## {chunk['section'].title()}\n{chunk['text']}"
                            ))]
                        ),
                    )
                else:
                    await updater.add_artifact(
                        [Part(root=TextPart(
                            text=json.dumps(chunk, ensure_ascii=False, default=str)
                        ))],
                        name="discharge_summary",
                    )
                    await updater.complete()
        except Exception as error:      # noqa: BLE001
            logger.error("Summary agent failed: %s", error)
            await updater.failed()
            raise

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise ServerError(error=UnsupportedOperationError())
