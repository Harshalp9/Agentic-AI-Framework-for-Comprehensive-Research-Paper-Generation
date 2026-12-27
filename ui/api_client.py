"""Small HTTP client used by Streamlit to call the PaperForge FastAPI service."""

from __future__ import annotations

import json
import mimetypes
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import requests


DEFAULT_API_URL = "http://127.0.0.1:8000"


def base_url() -> str:
    return os.getenv("PAPERFORGE_API_URL", DEFAULT_API_URL).rstrip("/")


def _headers() -> dict[str, str]:
    try:
        import streamlit as st

        token = st.session_state.get("paperforge_access_token", "")
    except Exception:
        token = ""
    return {"Authorization": f"Bearer {token}"} if token else {}


def authenticate(email: str, password: str, *, signup: bool = False) -> dict[str, Any]:
    endpoint = "signup" if signup else "login"
    response = requests.post(
        f"{base_url()}/api/v1/auth/{endpoint}",
        json={"email": email, "password": password},
        timeout=(3, 15),
    )
    return _json_response(response)


def verify_email(email: str, code: str) -> dict[str, Any]:
    response = requests.post(
        f"{base_url()}/api/v1/auth/verify",
        json={"email": email, "code": code},
        timeout=(3, 15),
    )
    return _json_response(response)


def resend_verification(email: str) -> dict[str, Any]:
    response = requests.post(
        f"{base_url()}/api/v1/auth/resend-verification",
        json={"email": email},
        timeout=(3, 15),
    )
    return _json_response(response)


def _json_response(response: requests.Response) -> dict[str, Any]:
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"PaperForge API returned HTTP {response.status_code}: {detail}")
    return response.json()


def health_check() -> bool:
    response = requests.get(f"{base_url()}/api/v1/health", headers=_headers(), timeout=(2, 4))
    _json_response(response)
    return True


def create_run(payload: dict[str, Any], evidence_paths: list[str]) -> dict[str, Any]:
    with ExitStack() as stack:
        files = []
        for raw_path in evidence_paths:
            path = Path(raw_path)
            handle = stack.enter_context(path.open("rb"))
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            files.append(("files", (path.name, handle, mime)))
        response = requests.post(
            f"{base_url()}/api/v1/runs",
            headers=_headers(),
            data={"payload": json.dumps(payload)},
            files=files,
            timeout=(5, 30),
        )
    return _json_response(response)


def get_run(run_id: str) -> dict[str, Any]:
    response = requests.get(
        f"{base_url()}/api/v1/runs/{run_id}", headers=_headers(), timeout=(2, 8)
    )
    return _json_response(response)


def get_state(run_id: str) -> dict[str, Any]:
    response = requests.get(
        f"{base_url()}/api/v1/runs/{run_id}/state", headers=_headers(), timeout=(2, 10)
    )
    return _json_response(response).get("values", {})


def get_project_papers(project_id: str) -> list[dict[str, Any]]:
    response = requests.get(
        f"{base_url()}/api/v1/projects/{project_id}/papers",
        headers=_headers(), timeout=(2, 10),
    )
    return _json_response(response).get("papers", [])


def get_projects() -> list[dict[str, Any]]:
    response = requests.get(
        f"{base_url()}/api/v1/projects", headers=_headers(), timeout=(2, 10)
    )
    if not response.ok:
        _json_response(response)
    return response.json()


def recover_run(run_id: str, action: str) -> dict[str, Any]:
    response = requests.post(
        f"{base_url()}/api/v1/runs/{run_id}/recovery",
        headers=_headers(), json={"action": action}, timeout=(2, 10),
    )
    return _json_response(response)


def stop_run(run_id: str) -> dict[str, Any]:
    response = requests.post(
        f"{base_url()}/api/v1/runs/{run_id}/stop",
        headers=_headers(), timeout=(2, 10),
    )
    return _json_response(response)


def delete_stopped_project(project_id: str) -> None:
    response = requests.delete(
        f"{base_url()}/api/v1/projects/{project_id}",
        headers=_headers(), timeout=(2, 15),
    )
    if response.status_code != 204:
        _json_response(response)


def approve_run(run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        f"{base_url()}/api/v1/runs/{run_id}/approval",
        headers=_headers(),
        json=decision,
        timeout=(2, 10),
    )
    return _json_response(response)


def get_evaluation(run_id: str) -> dict[str, Any]:
    response = requests.get(
        f"{base_url()}/api/v1/runs/{run_id}/evaluation",
        headers=_headers(),
        timeout=(2, 8),
    )
    return _json_response(response)


def download_file(run_id: str, filename: str) -> bytes:
    response = requests.get(
        f"{base_url()}/api/v1/runs/{run_id}/files/{filename}",
        headers=_headers(),
        timeout=(2, 30),
    )
    if not response.ok:
        _json_response(response)
    return response.content
