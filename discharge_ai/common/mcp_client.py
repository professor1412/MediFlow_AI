"""
discharge_ai/common/mcp_client.py
=================================

The MCP client side that every agent shares.

The three "client responsibilities" of the MCP protocol live here:

    sampling_callback     - the SERVER asks for an LLM call, the CLIENT owns the
                            model. We read the server's ModelPreferences hints
                            and route to the matching LiteLLM model.
    list_roots_callback   - the CLIENT declares which folders the server may
                            read (Data/incoming) -> the Roots primitive.
    elicitation_callback  - the SERVER asks a human for missing fields. The
                            answer comes from the HITL dashboard when it is
                            running, otherwise from the console.

Both MCP servers (Primary 8200 + Secondary 8201) are connected at the same
time - this is the multi-server MCP connectivity required by the spec.
"""

import json

from mcp import types
from mcp.shared.context import RequestContext
from mcp.types import ElicitRequestParams, ElicitResult, Root
from pydantic import FileUrl
from rich import print as cprint

from discharge_ai.common.config import (
    INPUT_ROOT,
    REPORTS_DIR,
    load_mcp_servers,
)
from discharge_ai.common.llm import complete, pick_model_for_hints
from discharge_ai.common.rules import record_keys
from discharge_ai.common.tracing import log_span

# The HITL dashboard writes reviewer answers here; the elicitation callback
# picks them up so that a human can really answer an MCP elicitation request.
ELICITATION_INBOX = REPORTS_DIR / "elicitation_responses.json"


# ---------------------------------------------------------------------------
# 1. SAMPLING callback  (client owns the LLM)
# ---------------------------------------------------------------------------
async def sampling_callback(
    context: RequestContext,
    params: types.CreateMessageRequestParams,
) -> types.CreateMessageResult:
    """
    Runs the LLM call that the MCP server asked for.
    The server only sends text + model hints - the model choice is ours.
    """
    # Collect the text the server wants processed
    prompt_parts = []
    for message in params.messages:
        content = message.content
        if isinstance(content, types.TextContent):
            prompt_parts.append(content.text)
    prompt = "\n".join(prompt_parts)

    # Read the server's ModelPreferences hints and pick a LiteLLM model
    hints = []
    if params.modelPreferences and params.modelPreferences.hints:
        hints = [hint.name for hint in params.modelPreferences.hints if hint.name]
    model = pick_model_for_hints(hints)

    system_prompt = params.systemPrompt or ""
    full_prompt = f"{system_prompt}\n\n{prompt}".strip()

    cprint(f"[cyan1]MCP Sampling request[/cyan1] -> hints={hints} model={model}")
    answer = complete(full_prompt, model=model,
                      temperature=params.temperature or 0.0,
                      max_tokens=params.maxTokens or 1500)

    log_span("mcp-sampling", "sampling", "sampling_callback",
             inputs={"hints": hints, "chars": len(prompt)},
             outputs={"model": model, "answer_chars": len(answer)})

    return types.CreateMessageResult(
        role="assistant",
        content=types.TextContent(type="text", text=answer),
        model=model,
        stopReason="endTurn",
    )


# ---------------------------------------------------------------------------
# 2. ROOTS callback  (client declares the allowed folders)
# ---------------------------------------------------------------------------
async def list_roots_callback(context: RequestContext) -> types.ListRootsResult:
    """Declares Data/incoming as the only root the MCP server may read."""
    root = Root(uri=FileUrl(INPUT_ROOT.resolve().as_uri()), name="discharge-input-folder")
    cprint(f"[cyan1]MCP Roots requested[/cyan1] -> {root.uri}")
    log_span("mcp-roots", "tool", "list_roots_callback",
             outputs={"roots": [str(root.uri)]})
    return types.ListRootsResult(roots=[root])


# ---------------------------------------------------------------------------
# 3. ELICITATION callback  (server asks a human for missing fields)
# ---------------------------------------------------------------------------
def _read_dashboard_answer(patient_id_hint: str) -> dict | None:
    """Reads the answer the HITL dashboard saved for this elicitation, if any."""
    if not ELICITATION_INBOX.exists():
        return None
    try:
        inbox = json.loads(ELICITATION_INBOX.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    for key, answer in inbox.items():
        if key in patient_id_hint:
            return answer
    return None


def _match_requested_fields(saved: dict, properties: dict) -> dict:
    """
    Maps a saved answer onto the fields the server actually asked for.

    The value may sit under one of the field's aliases - rules.yaml calls it
    `follow_up_appointment` while the document parser stores
    `follow_up_appointments` - so either spelling is accepted.
    """
    answer = {}
    for field in properties:
        for key in record_keys(field):
            if saved.get(key) not in (None, ""):
                answer[field] = saved[key]
                break
    return answer


async def elicitation_callback(
    context: RequestContext,
    params: ElicitRequestParams,
) -> ElicitResult:
    """
    Handles an elicitation request from the MCP server.

    Order of answering:
        1. an answer saved by the Streamlit HITL dashboard, else
        2. the console (interactive run), else
        3. decline - so an unattended agent never blocks.
    """
    message = params.message or ""
    schema = getattr(params, "requestedSchema", {}) or {}
    properties = schema.get("properties", {})
    cprint(f"[bright_yellow]MCP Elicitation request:[/bright_yellow] {message}")
    cprint(f"[green_yellow]Fields asked:[/green_yellow] {list(properties.keys())}")

    # 1. answer coming from the HITL dashboard
    saved = _match_requested_fields(_read_dashboard_answer(message) or {}, properties)
    if saved:
        log_span("mcp-elicitation", "elicitation", "elicitation_callback",
                 inputs={"fields": list(properties.keys())},
                 outputs={"action": "accept", "source": "dashboard",
                          "answered": sorted(saved)})
        return ElicitResult(action="accept", content=saved)

    # 2. console answer (only when a human is really sitting there)
    user_data: dict = {}
    try:
        for field_name, field_def in properties.items():
            field_type = field_def.get("type")
            if not field_type and "anyOf" in field_def:
                field_type = field_def["anyOf"][0].get("type", "string")
            description = field_def.get("description", "")
            value = input(f"{field_name} ({field_type} - {description}): ")

            if value == "":
                value = None
            elif field_type == "integer":
                value = int(value)
            elif field_type == "number":
                value = float(value)
            elif field_type == "boolean":
                value = value.strip().lower() in ("true", "1", "yes", "y")
            user_data[field_name] = value
    except (EOFError, OSError, ValueError):
        # 3. nobody is there to answer -> decline (case is flagged for HITL)
        log_span("mcp-elicitation", "elicitation", "elicitation_callback",
                 inputs={"fields": list(properties.keys())},
                 outputs={"action": "decline", "source": "unattended"})
        return ElicitResult(action="decline")

    if not any(value not in (None, "") for value in user_data.values()):
        log_span("mcp-elicitation", "elicitation", "elicitation_callback",
                 outputs={"action": "decline", "source": "console"})
        return ElicitResult(action="decline")

    log_span("mcp-elicitation", "elicitation", "elicitation_callback",
             inputs={"fields": list(properties.keys())},
             outputs={"action": "accept", "source": "console"})
    return ElicitResult(action="accept", content=user_data)


# ---------------------------------------------------------------------------
# Building the multi-server MCP client for the LangGraph agents
# ---------------------------------------------------------------------------
def build_mcp_connections() -> dict:
    """
    Turns configs/mcpservers.json into the connection dict that
    MultiServerMCPClient expects, with our three callbacks attached.
    """
    connections = {}
    for server_name, config in load_mcp_servers().items():
        connections[server_name] = {
            "transport": "streamable_http",
            "url": config["url"],
            "session_kwargs": {
                "sampling_callback": sampling_callback,
                "list_roots_callback": list_roots_callback,
                "elicitation_callback": elicitation_callback,
            },
        }
    return connections


def get_mcp_client():
    """MultiServerMCPClient connected to BOTH MCP servers (8200 + 8201)."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    return MultiServerMCPClient(build_mcp_connections())


_tool_cache: list | None = None


async def get_mcp_tools(refresh: bool = False):
    """All tools of both MCP servers as LangChain tools (cached per process)."""
    global _tool_cache
    if _tool_cache is None or refresh:
        client = get_mcp_client()
        _tool_cache = await client.get_tools()
    return _tool_cache


def _content_to_dict(answer) -> dict:
    """
    An MCP tool answers with content blocks:
        [{"type": "text", "text": "{...json...}"}]
    This helper always gives us back a plain dict.
    """
    if isinstance(answer, dict):
        return answer

    if isinstance(answer, list):
        for block in answer:
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if text:
                answer = text
                break
        else:
            return {"text": str(answer)}

    if isinstance(answer, str):
        try:
            return json.loads(answer)
        except json.JSONDecodeError:
            return {"text": answer}

    return {"text": str(answer)}


async def call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    """Calls one MCP tool by name (on either server) and returns a dict."""
    for tool in await get_mcp_tools():
        if tool.name == tool_name:
            return _content_to_dict(await tool.ainvoke(arguments))
    return {"error": f"MCP tool '{tool_name}' not found"}


async def get_mcp_prompt(prompt_name: str, arguments: dict | None = None,
                         server_name: str = "clinicaltools") -> str:
    """Fetches one MCP Prompt template from the Primary server."""
    try:
        messages = await get_mcp_client().get_prompt(
            server_name, prompt_name, arguments=arguments or {}
        )
        return "\n".join(str(message.content) for message in messages)
    except Exception as error:      # noqa: BLE001
        cprint(f"[bright_red]MCP prompt '{prompt_name}' failed: {error}[/bright_red]")
        return ""


async def read_mcp_resource(uri: str, server_name: str = "clinicaltools") -> str:
    """Reads one MCP Resource from the Primary server."""
    try:
        blobs = await get_mcp_client().get_resources(server_name, uris=[uri])
        return "\n".join(blob.as_string() for blob in blobs)
    except Exception as error:      # noqa: BLE001
        cprint(f"[bright_red]MCP resource '{uri}' failed: {error}[/bright_red]")
        return ""


def save_elicitation_answer(patient_id: str, answer: dict) -> None:
    """Called by the Streamlit dashboard when the reviewer submits the form."""
    inbox = {}
    if ELICITATION_INBOX.exists():
        try:
            inbox = json.loads(ELICITATION_INBOX.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            inbox = {}
    inbox[patient_id] = answer
    ELICITATION_INBOX.write_text(json.dumps(inbox, indent=2, ensure_ascii=False),
                                 encoding="utf-8")


def read_elicitation_answer(patient_id: str) -> dict:
    """The answer this reviewer already saved for one patient ({} when none)."""
    if not ELICITATION_INBOX.exists():
        return {}
    try:
        inbox = json.loads(ELICITATION_INBOX.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return inbox.get(patient_id, {}) or {}


if __name__ == "__main__":
    import asyncio

    async def show_tools():
        tools = await get_mcp_tools()
        cprint(f"[cyan1]Tools from both MCP servers ({len(tools)}):[/cyan1]")
        for tool in tools:
            cprint(f"  [green_yellow]{tool.name}[/green_yellow] - "
                   f"{(tool.description or '').splitlines()[0][:70]}")

    asyncio.run(show_tools())
