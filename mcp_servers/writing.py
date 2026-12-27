"""MCP server for Napkin AI diagrams and GoHumanize text polishing."""

import asyncio
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

os.environ["PAPERFORGE_MCP_SERVER"] = "1"

from tools import generate_napkin_visual as legacy_generate_napkin_visual
from mcp_servers.runtime import run

mcp = FastMCP("paperforge-writing")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@mcp.tool()
def generate_napkin_visual(content: str, context: str, output_path: str) -> str:
    """Generate a Napkin AI visual at a validated per-run output path."""
    target = Path(output_path).resolve()
    output_root = (PROJECT_ROOT / "outputs" / "final").resolve()
    if not target.is_relative_to(output_root) or target.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
        return '{"ok":false,"error":"Use a PNG, JPEG, or SVG filename."}'
    target.parent.mkdir(parents=True, exist_ok=True)
    return legacy_generate_napkin_visual.invoke({
        "content": content,
        "context": context,
        "output_path": str(target),
    })


@mcp.tool()
async def humanize_text(text: str) -> str:
    """Polish academic prose while preserving citations, equations, and URLs."""
    from humanizer_client import humanize_text as legacy_humanize_text

    return await asyncio.to_thread(legacy_humanize_text, text)


if __name__ == "__main__":
    run(mcp)
