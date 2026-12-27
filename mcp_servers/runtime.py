"""Run an MCP server locally over stdio or remotely with bearer authentication."""

from __future__ import annotations

import hmac
import os

import uvicorn
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


def run(server) -> None:
    if os.getenv("MCP_TRANSPORT", "stdio").lower() != "streamable-http":
        server.run()
        return
    expected = os.getenv("MCP_SERVER_TOKEN", "").strip()
    if not expected:
        raise RuntimeError("MCP_SERVER_TOKEN is required for Streamable HTTP transport.")
    app = server.streamable_http_app()

    async def authenticate(request: Request, call_next):
        supplied = request.headers.get("authorization", "")
        supplied = supplied.removeprefix("Bearer ").strip()
        if not supplied or not hmac.compare_digest(supplied, expected):
            return JSONResponse({"detail": "Unauthorized MCP client."}, status_code=401)
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=authenticate)
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("MCP_PORT", "8000")))
