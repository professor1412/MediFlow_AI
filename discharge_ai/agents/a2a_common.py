"""
discharge_ai/agents/a2a_common.py
=================================

Everything the six A2A agent servers share (spec section 5):

    * the AgentCard published at GET /.well-known/agent.json
    * the shared-secret check on the X-Agent-Auth-Token header
    * one helper that starts the Starlette + uvicorn A2A server
    * the client side helpers used by the Host Orchestrator and the dashboard
      (send_message / send_message_streaming)

Written for a2a-sdk 0.3.x, exactly like the course reference.
"""

import json
import logging
from uuid import uuid4

import httpx
import uvicorn
from a2a.client import A2ACardResolver, A2AClient
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    MessageSendParams,
    SendMessageRequest,
    SendStreamingMessageRequest,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from discharge_ai.common.config import A2A_AUTH_HEADER, A2A_AUTH_TOKEN, HOST_IP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]
AGENT_CARD_PATH = "/.well-known/agent.json"     # path required by the spec


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------
class SharedSecretAuthMiddleware(BaseHTTPMiddleware):
    """
    Rejects every A2A call that does not carry the shared secret header.
    Agent-card discovery stays open so that clients can find the agent first.
    """

    async def dispatch(self, request, call_next):
        is_discovery = request.url.path.startswith("/.well-known")
        if not is_discovery:
            token = request.headers.get(A2A_AUTH_HEADER)
            if token != A2A_AUTH_TOKEN:
                logger.warning("A2A request rejected: bad or missing %s", A2A_AUTH_HEADER)
                return JSONResponse(
                    {"error": f"missing or wrong {A2A_AUTH_HEADER}"}, status_code=401
                )
        return await call_next(request)


def build_agent_card(
    name: str,
    description: str,
    port: int,
    skills: list[AgentSkill],
    streaming: bool = False,
    push_notifications: bool = True,
) -> AgentCard:
    """Builds the AgentCard that this agent publishes for discovery."""
    return AgentCard(
        name=name,
        description=description,
        url=f"http://{HOST_IP}:{port}/",
        version="1.0.0",
        default_input_modes=SUPPORTED_CONTENT_TYPES,
        default_output_modes=SUPPORTED_CONTENT_TYPES,
        capabilities=AgentCapabilities(
            streaming=streaming, push_notifications=push_notifications
        ),
        skills=skills,
    )


def run_a2a_server(agent_card: AgentCard, agent_executor, port: int) -> None:
    """
    Starts one A2A agent server:
        AgentExecutor -> DefaultRequestHandler -> A2AStarletteApplication
        + push-notification support + shared-secret middleware.
    """
    # Push notifications (spec section 5)
    httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))
    push_config_store = InMemoryPushNotificationConfigStore()
    push_sender = BasePushNotificationSender(
        httpx_client=httpx_client, config_store=push_config_store
    )

    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor,
        task_store=InMemoryTaskStore(),
        push_config_store=push_config_store,
        push_sender=push_sender,
    )

    server = A2AStarletteApplication(agent_card=agent_card, http_handler=request_handler)
    app = server.build()

    # Publish the card on the path the spec asks for as well
    async def agent_json(request):        # noqa: ARG001 - starlette handler
        return JSONResponse(json.loads(agent_card.model_dump_json(exclude_none=True)))

    app.router.routes.append(Route(AGENT_CARD_PATH, agent_json, methods=["GET"]))
    app.add_middleware(SharedSecretAuthMiddleware)

    logger.info("Starting %s on http://%s:%s", agent_card.name, HOST_IP, port)
    uvicorn.run(app, host=HOST_IP, port=port)


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------
def a2a_headers() -> dict:
    """The shared-secret header every A2A client call must send."""
    return {A2A_AUTH_HEADER: A2A_AUTH_TOKEN}


def _message_payload(text: str, context_id: str | None = None,
                     task_id: str | None = None) -> dict:
    message_id = uuid4().hex
    payload = {
        "message": {
            "role": "user",
            "parts": [{"type": "text", "text": text}],
            "messageId": message_id,
        }
    }
    if context_id:
        payload["message"]["contextId"] = context_id
    if task_id:
        payload["message"]["taskId"] = task_id
    return payload


def _text_from_parts(parts) -> str:
    """Text of the first text part of a message or artifact."""
    for part in parts or []:
        text = getattr(getattr(part, "root", None), "text", None)
        if text:
            return text
    return ""


def extract_text(response_result) -> str:
    """
    Pulls the answer text out of any A2A result:

        Task                    -> result.artifacts[*].parts        (final answer)
        TaskArtifactUpdateEvent -> result.artifact.parts            (final answer,
                                                                     streaming)
        Message                 -> result.parts
        TaskStatusUpdateEvent   -> result.status.message.parts      (progress)
    """
    for artifact in getattr(response_result, "artifacts", None) or []:
        text = _text_from_parts(getattr(artifact, "parts", None))
        if text:
            return text

    # streaming agents send ONE artifact per event, in the singular field
    single_artifact = getattr(response_result, "artifact", None)
    if single_artifact is not None:
        text = _text_from_parts(getattr(single_artifact, "parts", None))
        if text:
            return text

    text = _text_from_parts(getattr(response_result, "parts", None))
    if text:
        return text

    status = getattr(response_result, "status", None)
    return _text_from_parts(getattr(getattr(status, "message", None), "parts", None))


async def send_message(agent_url: str, text: str, context_id: str | None = None) -> str:
    """Non-streaming A2A call - used for the five non-streaming agents."""
    async with httpx.AsyncClient(timeout=600, headers=a2a_headers()) as httpx_client:
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=agent_url,
                                   agent_card_path=AGENT_CARD_PATH)
        card = await resolver.get_agent_card()
        client = A2AClient(httpx_client, card, url=agent_url)

        request = SendMessageRequest(
            id=uuid4().hex,
            params=MessageSendParams.model_validate(_message_payload(text, context_id)),
        )
        response = await client.send_message(request)
        result = getattr(response.root, "result", None)
        if result is None:
            return f"[A2A error] {response.root}"
        return extract_text(result)


async def send_message_streaming(agent_url: str, text: str, context_id: str | None = None):
    """
    Streaming A2A call - used for the Summary Generator (8104) and the
    RAG Q&A agent (8105). Yields the text of every event as it arrives.
    """
    async with httpx.AsyncClient(timeout=600, headers=a2a_headers()) as httpx_client:
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=agent_url,
                                   agent_card_path=AGENT_CARD_PATH)
        card = await resolver.get_agent_card()
        client = A2AClient(httpx_client, card, url=agent_url)

        request = SendStreamingMessageRequest(
            id=uuid4().hex,
            params=MessageSendParams.model_validate(_message_payload(text, context_id)),
        )
        async for event in client.send_message_streaming(request):
            result = getattr(event.root, "result", None)
            if result is None:
                continue
            text_chunk = extract_text(result)
            if text_chunk:
                yield text_chunk


def parse_final_json(chunks: list[str]) -> dict:
    """
    A streaming agent sends plain text while it works and one JSON object as
    the final artifact. This returns that object - the last chunk that parses
    as JSON - so callers never have to guess where the JSON starts.
    """
    for chunk in reversed(chunks):
        try:
            parsed = json.loads(chunk)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


async def fetch_agent_card(agent_url: str) -> AgentCard | None:
    """Reads the AgentCard of a remote agent (discovery)."""
    try:
        async with httpx.AsyncClient(timeout=30, headers=a2a_headers()) as httpx_client:
            resolver = A2ACardResolver(httpx_client=httpx_client, base_url=agent_url,
                                       agent_card_path=AGENT_CARD_PATH)
            return await resolver.get_agent_card()
    except Exception as error:      # noqa: BLE001
        logger.warning("Could not fetch the agent card from %s: %s", agent_url, error)
        return None
