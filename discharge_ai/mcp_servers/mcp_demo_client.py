"""
discharge_ai/mcp_servers/mcp_demo_client.py
===========================================

A plain MCP client that proves ALL SIX MCP primitives work (spec Table 9).
Same structure as the course reference client: display_tools /
display_resources / display_prompts plus the three client callbacks.

Start the servers first, then run:
    python -m discharge_ai.mcp_servers.mcp_demo_client
"""

import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.metadata_utils import get_display_name
from mcp import types
from pydantic import AnyUrl
from rich import print as cprint

from discharge_ai.common.config import MCP_PRIMARY_URL, MCP_SECONDARY_URL
from discharge_ai.common.mcp_client import (
    elicitation_callback,
    list_roots_callback,
    sampling_callback,
)


async def display_tools(session: ClientSession):
    """Display available tools with human-readable names."""
    tools_response = await session.list_tools()
    for tool in tools_response.tools:
        cprint(f"[green_yellow]Tool:[/green_yellow] {get_display_name(tool)}")
        if tool.description:
            print(f"   {tool.description}")


async def display_resources(session: ClientSession):
    """Display available resources and resource templates."""
    resources_response = await session.list_resources()
    for resource in resources_response.resources:
        cprint(f"[green_yellow]Resource:[/green_yellow] "
               f"{get_display_name(resource)} ({resource.uri})")
    templates_response = await session.list_resource_templates()
    for template in templates_response.resourceTemplates:
        cprint(f"[green_yellow]Resource Template:[/green_yellow] "
               f"{get_display_name(template)} ({template.uriTemplate})")


async def display_prompts(session: ClientSession):
    """Display available prompts with human-readable names."""
    prompts_response = await session.list_prompts()
    for prompt in prompts_response.prompts:
        cprint(f"[green_yellow]Prompt:[/green_yellow] {get_display_name(prompt)}")
        if prompt.description:
            print(f"   {prompt.description}")


def _print_tool_result(title: str, result) -> dict:
    """
    Prints a tool result and returns it as a dict.
    A tool answer arrives as structured content when the server provides one,
    otherwise as JSON inside the first text block.
    """
    cprint(f"[cyan1]{title}[/cyan1]")
    if result.isError:
        for content in result.content:
            if isinstance(content, types.TextContent):
                cprint(f"[bright_red]Error: {content.text}[/bright_red]")
        return {}

    data = result.structuredContent
    if not data and result.content:
        first_block = result.content[0]
        if isinstance(first_block, types.TextContent):
            try:
                data = json.loads(first_block.text)
            except json.JSONDecodeError:
                data = {"text": first_block.text}

    print(json.dumps(data or {}, indent=2, ensure_ascii=False, default=str)[:900])
    print("-" * 70)
    return data or {}


async def run(patient_id: str = "P1021"):
    """Connects to the Primary server and exercises every primitive."""
    async with streamablehttp_client(MCP_PRIMARY_URL) as (read, write, _):
        async with ClientSession(
            read,
            write,
            sampling_callback=sampling_callback,           # SAMPLING
            list_roots_callback=list_roots_callback,       # ROOTS
            elicitation_callback=elicitation_callback,     # ELICITATION
        ) as session:
            await session.initialize()

            cprint("\n[bright_yellow]=== 1. TOOLS ===[/bright_yellow]")
            await display_tools(session)

            cprint("\n[bright_yellow]=== 2. RESOURCES ===[/bright_yellow]")
            await display_resources(session)
            content = await session.read_resource(AnyUrl("resource://medical-abbreviations"))
            block = content.contents[0]
            if isinstance(block, types.TextResourceContents):
                cprint("[cyan1]resource://medical-abbreviations (first 200 chars):[/cyan1]")
                print(block.text[:200], "...")

            cprint("\n[bright_yellow]=== 3. PROMPTS ===[/bright_yellow]")
            await display_prompts(session)
            prompt = await session.get_prompt(
                "abbreviation-normalization-prompt", arguments={"source_language": "Hindi"}
            )
            cprint("[cyan1]abbreviation-normalization-prompt:[/cyan1]")
            print(prompt.messages[0].content.text[:300])

            cprint("\n[bright_yellow]=== 4. ROOTS (clinical_watcher_tool) ===[/bright_yellow]")
            result = await session.call_tool("clinical_watcher_tool",
                                             arguments={"patient_id": patient_id})
            _print_tool_result("clinical_watcher_tool result", result)

            cprint("\n[bright_yellow]=== 5. SAMPLING (medical_lang_bridge_tool) ===[/bright_yellow]")
            result = await session.call_tool(
                "medical_lang_bridge_tool",
                arguments={"text": "रोगी को मेटफॉर्मिन 500 mg BID PO दी गई।",
                           "source_language": "hi"},
            )
            _print_tool_result("medical_lang_bridge_tool result", result)

            cprint("\n[bright_yellow]=== 6. ELICITATION (clinical_rules_engine_tool) ===[/bright_yellow]")
            result = await session.call_tool("clinical_rules_engine_tool",
                                             arguments={"patient_id": patient_id})
            _print_tool_result("clinical_rules_engine_tool result", result)

            cprint("\n[bright_yellow]=== EHR validation + audit report ===[/bright_yellow]")
            result = await session.call_tool("ehr_validation_tool",
                                             arguments={"patient_id": patient_id})
            validation = _print_tool_result("ehr_validation_tool result", result)

            result = await session.call_tool(
                "clinical_insight_reporter_tool",
                arguments={"patient_id": patient_id,
                           "validation_json": json.dumps(validation, default=str),
                           "trace_id": f"demo-{patient_id}"},
            )
            _print_tool_result("clinical_insight_reporter_tool result", result)

    # --- the Secondary server: multi-server MCP connectivity -----------------
    async with streamablehttp_client(MCP_SECONDARY_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            cprint("\n[bright_yellow]=== SECONDARY MCP SERVER (Analytics) ===[/bright_yellow]")
            await display_tools(session)
            result = await session.call_tool("generate_risk_heatmap", arguments={})
            _print_tool_result("generate_risk_heatmap result", result)


def main():
    """Entry point for the client script."""
    asyncio.run(run())


if __name__ == "__main__":
    main()
