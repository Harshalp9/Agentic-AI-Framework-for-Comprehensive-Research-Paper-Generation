"""MCP server for Semantic Scholar and arXiv search."""

import os

from mcp.server.fastmcp import FastMCP

os.environ["PAPERFORGE_MCP_SERVER"] = "1"

from tools import search_arxiv as legacy_search_arxiv
from tools import search_semantic_scholar as legacy_search_semantic_scholar
from mcp_servers.runtime import run

mcp = FastMCP("paperforge-literature")


@mcp.tool()
def search_semantic_scholar(query: str) -> str:
    """Search Semantic Scholar and return citation-ready JSON metadata."""
    return legacy_search_semantic_scholar.invoke({"query": query})


@mcp.tool()
def search_arxiv(query: str) -> str:
    """Search arXiv and return citation-ready JSON metadata."""
    return legacy_search_arxiv.invoke({"query": query})


if __name__ == "__main__":
    run(mcp)
