"""Async MCP client bridge used by the existing synchronous LangGraph tools."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

PROJECT_ROOT = Path(__file__).resolve().parent
SERVERS = {
    "literature": "mcp_servers.literature",
    "writing": "mcp_servers.writing",
}
REMOTE_URLS = {"literature": "MCP_LITERATURE_URL", "writing": "MCP_WRITING_URL"}
REMOTE_TOKENS = {"literature": "MCP_LITERATURE_TOKEN", "writing": "MCP_WRITING_TOKEN"}


async def call_tool(server: str, name: str, arguments: dict[str, Any]) -> Any:
    """Start an isolated MCP server, call one tool, and close the session."""
    if server not in SERVERS:
        raise ValueError(f"Unknown PaperForge MCP server: {server}")
    remote_url = os.getenv(REMOTE_URLS[server], "").strip()
    if remote_url:
        token = os.getenv(REMOTE_TOKENS[server], "").strip()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with streamablehttp_client(
            remote_url, headers=headers, timeout=30, sse_read_timeout=180
        ) as (read_stream, write_stream, _):
            return await _invoke(read_stream, write_stream, name, arguments)

    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PYTHONHOME", "PYTHONPATH")
        if os.environ.get(key)
    }
    for key in (
        "SEMANTIC_SCHOLAR_API_KEY",
        "NAPKIN_API_KEY",
        "GOHUMANIZE_SPACE_ID",
        "HF_TOKEN",
    ):
        if os.environ.get(key):
            env[key] = os.environ[key]
    env["PAPERFORGE_MCP_SERVER"] = "1"
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", SERVERS[server]],
        env=env,
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(parameters) as (read_stream, write_stream):
        return await _invoke(read_stream, write_stream, name, arguments)


async def _invoke(read_stream, write_stream, name: str, arguments: dict[str, Any]) -> Any:
    async with ClientSession(read_stream, write_stream) as session:
        await session.initialize()
        result = await session.call_tool(name, arguments)
        if result.isError:
            raise RuntimeError(f"MCP tool {name} returned an error.")
        if result.structuredContent is not None:
            return result.structuredContent
        text_blocks = [item.text for item in result.content if getattr(item, "text", None)]
        return "\n".join(text_blocks)


def call_tool_sync(server: str, name: str, arguments: dict[str, Any]) -> Any:
    """Synchronous adapter for LangChain tools and the current graph nodes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(call_tool(server, name, arguments))

    # Some hosts invoke the synchronous graph from an active event loop. Keep
    # the MCP lifecycle in a separate thread and event loop in that case.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, call_tool(server, name, arguments)).result()
