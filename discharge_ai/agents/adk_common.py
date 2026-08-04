"""
discharge_ai/agents/adk_common.py
=================================

Small helpers shared by the two Google ADK agents (Monitor 8103 and
Discharge Summary Generator 8104).

An ADK agent always needs three things:
    * an LlmAgent          - the model, the instruction and the tools
    * a SessionService     - keeps the conversation of one context id
    * a Runner             - runs the agent and yields events

run_adk_agent()  collects the events and returns the final answer text.
stream_adk_agent() yields the text of every event while it is produced,
which is what the A2A streaming agent needs.
"""

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types

APP_NAME = "discharge_ai"
USER_ID = "hospital_admin"

# One session service per process so that a context id keeps its history
_session_service = InMemorySessionService()


async def _get_runner(agent, session_id: str) -> Runner:
    """Creates the Runner and makes sure the session exists."""
    session = await _session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    if session is None:
        await _session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
    return Runner(agent=agent, app_name=APP_NAME, session_service=_session_service)


def _user_message(text: str) -> genai_types.Content:
    return genai_types.Content(role="user", parts=[genai_types.Part(text=text)])


def _event_text(event) -> str:
    """Returns the text of one ADK event (empty string when it carries none)."""
    content = getattr(event, "content", None)
    if content is None or not getattr(content, "parts", None):
        return ""
    return "".join(part.text for part in content.parts if getattr(part, "text", None))


async def run_adk_agent(agent, query: str, session_id: str) -> str:
    """Runs an ADK agent to the end and returns the final answer."""
    runner = await _get_runner(agent, session_id)
    final_text = ""
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=_user_message(query)
    ):
        if event.is_final_response():
            final_text = _event_text(event) or final_text
    return final_text


async def stream_adk_agent(agent, query: str, session_id: str):
    """Runs an ADK agent and yields every piece of text as it is produced."""
    runner = await _get_runner(agent, session_id)
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=_user_message(query)
    ):
        text = _event_text(event)
        if text:
            yield text
