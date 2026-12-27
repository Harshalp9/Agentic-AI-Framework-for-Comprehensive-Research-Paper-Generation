"""FastAPI service exposing PaperForge's existing LangGraph workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response
from langgraph.types import Command
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

import paper
import storage
from api.auth import PASSWORD_HASHER, current_user, issue_token
from api import mail
from api.schemas import (
    AccountRequest,
    AccountResponse,
    EmailVerificationRequest,
    ApprovalRequest,
    PaperRunRequest,
    PaperStateResponse,
    RecoveryRequest,
    RunAccepted,
    RunEvent,
    RunStatus,
    VerificationPendingResponse,
    VerificationResendRequest,
)
from storage import User

logger = logging.getLogger("paperforge.api")


async def _lifespan(_app: FastAPI):
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    sentry_dsn = os.getenv("SENTRY_DSN", "").strip()
    if sentry_dsn:
        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration
        from sentry_sdk.integrations.starlette import StarletteIntegration

        def scrub_error_event(event, hint):
            request_data = event.get("request")
            if isinstance(request_data, dict):
                request_data.pop("data", None)
                request_data.pop("cookies", None)
                headers = request_data.get("headers")
                if isinstance(headers, dict):
                    request_data["headers"] = {
                        key: value for key, value in headers.items()
                        if key.lower() not in {"authorization", "cookie", "proxy-authorization"}
                    }
            exception_container = event.get("exception")
            exception_data = exception_container.get("values", []) if isinstance(exception_container, dict) else []
            for exception_item in exception_data:
                if exception_item.get("type"):
                    exception_item["value"] = exception_item["type"]
            return event

        sentry_sdk.init(
            dsn=sentry_dsn,
            environment=os.getenv("ENVIRONMENT", "production"),
            send_default_pii=False,
            traces_sample_rate=0.0,
            before_send=scrub_error_event,
            integrations=[StarletteIntegration(), FastApiIntegration()],
        )
    mail.validate_production_configuration()
    if os.getenv("ENVIRONMENT", "development").lower() == "production":
        from api.auth import _secret

        _secret()
    await storage.initialize()
    checkpoint_pool = None
    checkpoint_context = None
    if storage.engine.url.get_backend_name() == "postgresql":
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        conninfo = os.getenv("DATABASE_URL", "").replace("postgresql+asyncpg://", "postgresql://", 1)
        checkpoint_pool = ConnectionPool(
            conninfo,
            min_size=1,
            max_size=max(2, MAX_ACTIVE_RUNS + 2),
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        checkpoint_pool.open(wait=True)
        checkpointer = PostgresSaver(checkpoint_pool)
        checkpointer.setup()
        paper.configure_checkpointer(checkpointer)
    elif storage.engine.url.get_backend_name() == "sqlite":
        # LangGraph checkpoints must survive process restarts just like the
        # project rows. Keep them in a separate SQLite file so the synchronous
        # graph saver never shares SQLAlchemy's async connection pool.
        from langgraph.checkpoint.sqlite import SqliteSaver

        database_path = Path(storage.engine.url.database or "paperforge.db")
        if not database_path.is_absolute():
            database_path = (Path.cwd() / database_path).resolve()
        database_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path = database_path.with_name(f"{database_path.stem}_checkpoints.sqlite")
        checkpoint_context = SqliteSaver.from_conn_string(str(checkpoint_path))
        paper.configure_checkpointer(checkpoint_context.__enter__())
    for project in await storage.stored_projects():
        if project["status"] not in {"queued", "running", "awaiting_approval", "interrupted", "stopped", "completed", "failed"}:
            continue
        # Queued jobs remain available to workers. Only a run previously
        # claimed by a worker is interrupted and needs an owner decision.
        if project["status"] == "running":
            runtime = project.get("runtime") or {}
            if runtime.get("stop_requested"):
                project["status"] = "stopped"
                runtime["status"] = "stopped"
                runtime["stop_requested"] = False
                runtime["error"] = "Stopped by user."
            else:
                project["status"] = "interrupted"
                runtime["status"] = "interrupted"
                runtime["error"] = "The server stopped while this project was running. Choose resume or stop."
            project["runtime"] = runtime
            await storage.update_project(project["run_id"], project["status"], runtime=runtime)
        record = _persisted_record(project)
        _runs[project["run_id"]] = record
    worker_stop = asyncio.Event()
    workers = [asyncio.create_task(_run_worker(worker_stop)) for _ in range(MAX_ACTIVE_RUNS)]
    shutdown_timed_out = False
    try:
        yield
    finally:
        worker_stop.set()
        try:
            await asyncio.wait_for(
                asyncio.gather(*workers),
                timeout=max(1, int(os.getenv("PAPERFORGE_SHUTDOWN_TIMEOUT_SECONDS", "300"))),
            )
        except asyncio.TimeoutError:
            shutdown_timed_out = True
            logger.warning("Worker drain timed out; active workflows may be interrupted during process exit.")
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        # asyncio cancellation cannot stop a workflow already running in a
        # thread. Keep its checkpointer alive until the process exits.
        if checkpoint_pool is not None and not shutdown_timed_out:
            checkpoint_pool.close()
        if checkpoint_context is not None and not shutdown_timed_out:
            checkpoint_context.__exit__(None, None, None)


app = FastAPI(
    title="PaperForge API",
    version="1.0.0",
    description="HTTP interface for the PaperForge research-paper workflow.",
    lifespan=_lifespan,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = PROJECT_ROOT / "uploads" / "api"
OUTPUT_ROOT = (PROJECT_ROOT / "outputs" / "final").resolve()
EVALUATION_ROOT = (PROJECT_ROOT / "outputs" / "evaluations").resolve()
ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".py", ".tex"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_EVENTS_PER_RUN = 1000
MAX_ACTIVE_RUNS = max(1, int(os.getenv("PAPERFORGE_MAX_ACTIVE_RUNS", "2")))

_runs: dict[str, dict[str, Any]] = {}
_runs_lock = threading.RLock()
_auth_limit_lock = threading.Lock()
_auth_limit_buckets: OrderedDict[str, deque[float]] = OrderedDict()
_AUTH_RATE_LIMITS = {
    "/api/v1/auth/login": (30, 60),
    "/api/v1/auth/signup": (30, 3600),
    "/api/v1/auth/verify": (30, 600),
    "/api/v1/auth/resend-verification": (10, 3600),
}


def _report_exception(exc: Exception, run_id: str) -> None:
    logger.error("Workflow failed for run %s (%s).", run_id, type(exc).__name__)
    if os.getenv("SENTRY_DSN", "").strip():
        import sentry_sdk

        with sentry_sdk.push_scope() as scope:
            scope.set_tag("run_id", run_id)
            sentry_sdk.capture_exception(exc)


@app.middleware("http")
async def limit_auth_requests(request: Request, call_next):
    policy = _AUTH_RATE_LIMITS.get(request.url.path)
    if policy is None or request.method != "POST":
        return await call_next(request)
    limit, window = policy
    client_ip = request.client.host if request.client else "unknown"
    bucket_key = f"{request.url.path}:{client_ip}"
    now = time.monotonic()
    with _auth_limit_lock:
        bucket = _auth_limit_buckets.setdefault(bucket_key, deque())
        _auth_limit_buckets.move_to_end(bucket_key)
        while bucket and now - bucket[0] >= window:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(window - (now - bucket[0])))
            return JSONResponse(
                {"detail": "Too many authentication requests. Try again later."},
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
        if len(_auth_limit_buckets) > 10000:
            expired_before = now - max(duration for _, duration in _AUTH_RATE_LIMITS.values())
            for key, entries in list(_auth_limit_buckets.items()):
                while entries and entries[0] < expired_before:
                    entries.popleft()
                if not entries:
                    _auth_limit_buckets.pop(key, None)
            while len(_auth_limit_buckets) > 10000:
                _auth_limit_buckets.popitem(last=False)
    return await call_next(request)


def _persisted_record(project: dict[str, Any]) -> dict[str, Any]:
    runtime = project.get("runtime") or {}
    return {
        "status": project["status"],
        "events": [RunEvent.model_validate(item) for item in runtime.get("events", [])],
        "next_sequence": runtime.get("next_sequence", 1),
        "approval": runtime.get("approval"),
        "title": runtime.get("title"),
        "validation_status": runtime.get("validation_status"),
        "output_files": runtime.get("output_files", []),
        "error": runtime.get("error"),
        "started_monotonic": time.monotonic(),
        "duration_seconds": runtime.get("duration_seconds"),
        "evaluation": runtime.get("evaluation"),
        "stop_requested": runtime.get("stop_requested", False),
        "user_id": project["user_id"],
    }


def _runtime_snapshot(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: ([event.model_dump() for event in value] if key == "events" else value)
        for key, value in record.items()
        if key in {"status", "events", "next_sequence", "approval", "title", "validation_status",
                   "output_files", "error", "duration_seconds", "evaluation", "stop_requested"}
    }


async def _run_worker(stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            claimed = await storage.claim_next_queued_project()
        except Exception as exc:
            logger.error("Could not claim a queued workflow (%s).", type(exc).__name__)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass
            continue
        if claimed is None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
            continue
        run_id = claimed["run_id"]
        job = claimed["input"]
        try:
            with _runs_lock:
                already_stopped = _runs.get(run_id, {}).get("status") == "stopped"
            if already_stopped:
                continue
            if isinstance(job, dict) and "__recover__" in job:
                stored_input = job["__recover__"]
                initial_input = stored_input.get("__initial__", stored_input)
                try:
                    checkpoint = paper.app.get_state(_config(run_id))
                except (ValueError, KeyError):
                    checkpoint = None
                if checkpoint is not None and checkpoint.values:
                    graph_input = None
                else:
                    graph_input = initial_input
            elif isinstance(job, dict) and "__command__" in job:
                graph_input = Command(resume=job["__command__"])
            elif isinstance(job, dict) and "__initial__" in job:
                graph_input = job["__initial__"]
            else:
                graph_input = job
            await asyncio.to_thread(_execute_run, run_id, graph_input)
        except Exception as exc:
            with _runs_lock:
                record = _runs.get(run_id)
                if record is not None:
                    record["status"] = "failed"
                    record["error"] = "Workflow worker failed. Please retry or contact support."
                    runtime = _runtime_snapshot(record)
                else:
                    runtime = None
            if runtime is not None:
                try:
                    await storage.update_project(run_id, "failed", runtime=runtime)
                except Exception:
                    logger.exception("Could not persist worker failure for run %s.", run_id)
            _report_exception(exc, run_id)


def _config(run_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 200}


def _run_record(run_id: str) -> dict[str, Any]:
    with _runs_lock:
        record = _runs.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return record


def _add_event(run_id: str, node: str, update: Any) -> None:
    if node == "writer" and isinstance(update, dict):
        completed = update.get("completed_sections", [])
        if completed:
            node = completed[-1]
    with _runs_lock:
        record = _runs[run_id]
        record["events"].append(RunEvent(
            sequence=record["next_sequence"],
            node=node,
            message=f"Completed {node.replace('_', ' ')}.",
        ))
        record["next_sequence"] += 1
        if len(record["events"]) > MAX_EVENTS_PER_RUN:
            del record["events"][:-MAX_EVENTS_PER_RUN]
        runtime = _runtime_snapshot(record)
    asyncio.run(storage.update_project(run_id, "running", runtime=runtime))


def _execute_run(run_id: str, graph_input: Any) -> None:
    config = _config(run_id)
    with _runs_lock:
        if _runs[run_id]["status"] == "stopped":
            return
        _runs[run_id]["status"] = "running"
        _runs[run_id]["error"] = None
    try:
        asyncio.run(storage.update_project(run_id, "running"))
        for chunk in paper.app.stream(graph_input, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                if _stop_was_requested(run_id):
                    _mark_run_stopped(run_id)
                    return
                if node == "__interrupt__":
                    item = update[0] if update else None
                    approval = getattr(item, "value", {}) if item is not None else {}
                    with _runs_lock:
                        _runs[run_id]["approval"] = jsonable_encoder(approval)
                        _runs[run_id]["status"] = "awaiting_approval"
                        runtime = _runtime_snapshot(_runs[run_id])
                    asyncio.run(storage.update_project(run_id, "awaiting_approval", runtime=runtime))
                    return
                _add_event(run_id, node, update)
                if node == "collect_literature" and isinstance(update, dict):
                    asyncio.run(storage.save_project_papers(
                        run_id, update.get("literature_results", [])
                    ))
                if _stop_was_requested(run_id):
                    _mark_run_stopped(run_id)
                    return

        if _stop_was_requested(run_id):
            _mark_run_stopped(run_id)
            return
        snapshot = paper.app.get_state(config)
        values = snapshot.values or {}
        # Persist the final selected set as a safety net for resumed runs and
        # checkpoints created before the dedicated literature table existed.
        asyncio.run(storage.save_project_papers(run_id, values.get("literature_results", [])))
        duration = max(0.0, time.monotonic() - _runs[run_id]["started_monotonic"])
        evaluation = values.get("paper_evaluation")
        report = None
        if isinstance(evaluation, dict):
            report = {
                **evaluation,
                "run_id": run_id,
                "title": values.get("selected_title"),
                "duration_seconds": round(duration, 3),
            }
            EVALUATION_ROOT.mkdir(parents=True, exist_ok=True)
            destination = EVALUATION_ROOT / f"{run_id}.json"
            report["report_path"] = str(destination.relative_to(PROJECT_ROOT))
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary.replace(destination)
        with _runs_lock:
            record = _runs[run_id]
            record["status"] = "completed"
            record["title"] = values.get("selected_title")
            record["validation_status"] = values.get("final_validation_status")
            record["output_files"] = values.get("output_files", [])
            record["approval"] = None
            record["duration_seconds"] = duration
            record["evaluation"] = report
            runtime = _runtime_snapshot(record)
        asyncio.run(storage.update_project(
            run_id, "completed", title=values.get("selected_title"),
            manuscript=values.get("final_manuscript", ""),
            state_json=json.dumps(jsonable_encoder(values), ensure_ascii=False),
            runtime=runtime,
        ))
    except Exception as exc:  # noqa: BLE001
        with _runs_lock:
            record = _runs[run_id]
            record["status"] = "failed"
            record["error"] = "Workflow run failed. Please retry or contact support."
            record["duration_seconds"] = max(0.0, time.monotonic() - record["started_monotonic"])
            runtime = _runtime_snapshot(record)
        try:
            asyncio.run(storage.update_project(run_id, "failed", runtime=runtime))
        except Exception:
            logger.exception("Could not persist workflow failure for run %s.", run_id)
        _report_exception(exc, run_id)


def _stop_was_requested(run_id: str) -> bool:
    with _runs_lock:
        return bool(_runs.get(run_id, {}).get("stop_requested"))


def _mark_run_stopped(run_id: str) -> None:
    with _runs_lock:
        record = _runs[run_id]
        record["status"] = "stopped"
        record["stop_requested"] = False
        record["error"] = "Stopped by user."
        record["duration_seconds"] = max(0.0, time.monotonic() - record["started_monotonic"])
        runtime = _runtime_snapshot(record)
    asyncio.run(storage.update_project(run_id, "stopped", runtime=runtime))


def _save_uploads(run_id: str, files: list[UploadFile]) -> list[str]:
    if not files:
        return []
    target_dir = UPLOAD_ROOT / run_id
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    total_size = 0
    for upload in files:
        original_name = Path(upload.filename or "evidence.txt").name
        original_name = re.sub(r"[^A-Za-z0-9._-]", "_", original_name)
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"Unsupported evidence file type: {suffix or 'none'}.")
        destination = target_dir / f"{uuid.uuid4().hex[:8]}_{original_name}"
        size = 0
        try:
            with destination.open("wb") as output:
                while chunk := upload.file.read(1024 * 1024):
                    size += len(chunk)
                    total_size += len(chunk)
                    if size > MAX_UPLOAD_BYTES or total_size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Total upload size exceeds 50 MB.")
                    output.write(chunk)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        saved.append(str(destination))
    return saved


@app.post("/api/v1/auth/signup", response_model=AccountResponse | VerificationPendingResponse, status_code=201)
async def signup(request: AccountRequest) -> AccountResponse | VerificationPendingResponse:
    email = request.email.strip().lower()
    if not email.endswith("@vit.edu") or email.count("@") != 1:
        raise HTTPException(status_code=422, detail="Use your college email address ending in @vit.edu.")
    verify_email = mail.required()
    code = f"{secrets.randbelow(1_000_000):06d}" if verify_email else None
    sent_at = datetime.now(timezone.utc) if verify_email else None
    expires = sent_at + timedelta(minutes=10) if sent_at else None
    user = User(
        id=uuid.uuid4().hex,
        email=email,
        password_hash=await run_in_threadpool(PASSWORD_HASHER.hash, request.password),
        is_verified=not verify_email,
        verification_code_hash=await run_in_threadpool(PASSWORD_HASHER.hash, code) if code else None,
        verification_expires_at=expires,
    )
    try:
        await storage.register_user(user.id, user.email, user.password_hash,
                                    is_verified=user.is_verified,
                                    code_hash=user.verification_code_hash,
                                    expires_at=user.verification_expires_at,
                                    sent_at=sent_at)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc
    if verify_email:
        try:
            await mail.send_verification(email, code)
        except Exception as exc:  # SMTP details may contain provider-specific sensitive data.
            await storage.clear_verification_cooldown(email)
            raise HTTPException(status_code=503, detail="Account created, but email delivery failed. Request a new verification code.") from exc
        return VerificationPendingResponse(email=email)
    return AccountResponse(access_token=issue_token(user), email=user.email)


@app.post("/api/v1/auth/verify", response_model=AccountResponse)
async def verify_email(request: EmailVerificationRequest) -> AccountResponse:
    email = request.email.strip().lower()
    user = await storage.find_user_by_email(email)
    expires = user.verification_expires_at if user else None
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    eligible = (
        user is not None
        and not user.is_verified
        and user.verification_attempts < 5
        and bool(user.verification_code_hash)
        and expires is not None
        and expires >= datetime.now(timezone.utc)
    )
    valid_code = eligible and await run_in_threadpool(
        PASSWORD_HASHER.verify, request.code, user.verification_code_hash
    )
    if not valid_code:
        if user is not None and not user.is_verified and user.verification_attempts < 5:
            await storage.record_verification_failure(email)
        raise HTTPException(status_code=400, detail="Verification code is invalid or expired.")
    user = await storage.verify_user(email)
    return AccountResponse(access_token=issue_token(user), email=user.email)


@app.post("/api/v1/auth/resend-verification")
async def resend_verification(request: VerificationResendRequest) -> dict[str, str]:
    email = request.email.strip().lower()
    user = await storage.find_user_by_email(email)
    if user is not None and not user.is_verified and mail.required():
        code = f"{secrets.randbelow(1_000_000):06d}"
        expires = datetime.now(timezone.utc) + timedelta(minutes=10)
        code_hash = await run_in_threadpool(PASSWORD_HASHER.hash, code)
        if not await storage.save_verification(email, code_hash, expires):
            return {"message": "If the account needs verification, a new code has been sent."}
        try:
            await mail.send_verification(email, code)
        except Exception as exc:
            await storage.clear_verification_cooldown(email)
            raise HTTPException(status_code=503, detail="Email delivery failed. Try again later.") from exc
    return {"message": "If the account needs verification, a new code has been sent."}


@app.post("/api/v1/auth/login", response_model=AccountResponse)
async def login(request: AccountRequest) -> AccountResponse:
    email = request.email.strip().lower()
    user = await storage.find_user_by_email(email)
    valid_password = user is not None and await run_in_threadpool(
        PASSWORD_HASHER.verify, request.password, user.password_hash
    )
    if not valid_password:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Verify your college email before signing in.")
    return AccountResponse(access_token=issue_token(user), email=user.email)


@app.get("/api/v1/auth/me")
async def get_account(user: User = Depends(current_user)) -> dict[str, str]:
    return {"id": user.id, "email": user.email}


@app.get("/api/v1/projects")
async def get_projects(user: User = Depends(current_user)) -> list[dict[str, Any]]:
    return await storage.list_projects(user.id)


@app.get("/api/v1/projects/{project_id}")
async def get_project(project_id: str, user: User = Depends(current_user)) -> dict[str, Any]:
    project = await storage.project_detail(project_id, user.id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


@app.get("/api/v1/projects/{project_id}/papers")
async def get_project_papers(project_id: str, user: User = Depends(current_user)) -> dict[str, Any]:
    papers = await storage.owned_project_papers(project_id, user.id)
    if papers is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"run_id": project_id, "papers": papers, "count": len(papers)}


@app.post("/api/v1/runs/{run_id}/recovery", status_code=202)
async def recover_run(
    run_id: str,
    request: RecoveryRequest,
    user: User = Depends(current_user),
) -> dict[str, str]:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    with _runs_lock:
        if record["status"] not in {"interrupted", "stopped"}:
            raise HTTPException(status_code=409, detail="This project cannot be resumed or stopped in its current state.")
        if request.action == "resume":
            active_runs = sum(item["status"] in {"queued", "running"} for item in _runs.values())
            if active_runs >= MAX_ACTIVE_RUNS:
                raise HTTPException(status_code=429, detail="The service is at its active-run limit. Try again shortly.")
    stored_input = await storage.get_project_input(run_id) if request.action == "resume" else None
    if request.action == "resume" and not stored_input:
        raise HTTPException(status_code=409, detail="This run has no saved input to resume.")

    if request.action == "resume":
        try:
            checkpoint = paper.app.get_state(_config(run_id))
        except (ValueError, KeyError):
            checkpoint = None
        has_pending_interrupt = bool(
            checkpoint
            and any(getattr(task, "interrupts", ()) for task in getattr(checkpoint, "tasks", ()))
        )
        if has_pending_interrupt:
            with _runs_lock:
                record["status"] = "awaiting_approval"
                record["stop_requested"] = False
                runtime = _runtime_snapshot(record)
            await storage.update_project(run_id, "awaiting_approval", runtime=runtime)
            return {"run_id": run_id, "status": "awaiting_approval"}

    with _runs_lock:
        if request.action == "stop":
            record["status"] = "stopped"
            record["error"] = "Stopped by the project owner after restart."
            runtime = _runtime_snapshot(record)
        else:
            record["status"] = "queued"
            record["error"] = None
            runtime = _runtime_snapshot(record)
    if request.action == "stop":
        await storage.update_project(run_id, "stopped", runtime=runtime)
        return {"run_id": run_id, "status": "stopped"}

    await storage.update_project(
        run_id, "queued", runtime=runtime, input_data={"__recover__": stored_input}
    )
    return {"run_id": run_id, "status": "queued"}


@app.delete("/api/v1/projects/{project_id}", status_code=204)
async def delete_stopped_project(project_id: str, user: User = Depends(current_user)) -> Response:
    record = _run_record(project_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Project not found.")
    if record.get("status") != "stopped":
        raise HTTPException(status_code=409, detail="Only stopped projects can be deleted.")
    if not await storage.delete_stopped_project(project_id, user.id):
        raise HTTPException(status_code=404, detail="Stopped project not found.")

    checkpointer = getattr(paper.app, "checkpointer", None)
    if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
        try:
            checkpointer.delete_thread(project_id)
        except Exception as exc:  # database project is already deleted; report cleanup issue in server logs
            print(f"Could not remove checkpoint for deleted project {project_id}: {type(exc).__name__}")

    upload_dir = (UPLOAD_ROOT / project_id).resolve()
    upload_root = UPLOAD_ROOT.resolve()
    if upload_dir != upload_root and upload_dir.is_relative_to(upload_root) and upload_dir.exists():
        try:
            shutil.rmtree(upload_dir)
        except OSError as exc:
            logger.warning("Could not remove uploaded files for project %s (%s).", project_id, type(exc).__name__)
    output_dir = (OUTPUT_ROOT / project_id).resolve()
    if output_dir != OUTPUT_ROOT and output_dir.is_relative_to(OUTPUT_ROOT) and output_dir.exists():
        try:
            shutil.rmtree(output_dir)
        except OSError as exc:
            logger.warning("Could not remove output files for project %s (%s).", project_id, type(exc).__name__)
    with _runs_lock:
        _runs.pop(project_id, None)
    return Response(status_code=204)


@app.get("/api/v1/projects/{project_id}/files/{filename}")
async def download_uploaded_file(project_id: str, filename: str,
                                 user: User = Depends(current_user)) -> Response:
    stored = await storage.owned_project_file(project_id, user.id, filename)
    if stored is None:
        raise HTTPException(status_code=404, detail="File not found for this project.")
    safe_filename = quote(stored["filename"], safe="")
    return Response(
        content=stored["content"],
        media_type=stored["media_type"],
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{safe_filename}"},
    )


@app.get("/api/v1/health")
async def health() -> dict[str, str]:
    """Report readiness only when the API can reach its configured database."""
    try:
        async with storage.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="Service temporarily unavailable.") from exc
    return {"status": "ok"}


@app.post("/api/v1/runs", response_model=RunAccepted, status_code=202)
async def create_run(
    payload: str = Form(..., description="JSON matching PaperRunRequest."),
    files: list[UploadFile] = File(default=[]),
    user: User = Depends(current_user),
) -> RunAccepted:
    """Queue a paper-generation workflow with optional evidence files."""
    try:
        request = PaperRunRequest.model_validate_json(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    run_id = f"paperforge-{uuid.uuid4().hex}"
    with _runs_lock:
        active_runs = sum(record["status"] in {"queued", "running"} for record in _runs.values())
        if active_runs >= MAX_ACTIVE_RUNS:
            raise HTTPException(status_code=429, detail="The service is at its active-run limit. Try again shortly.")
        _runs[run_id] = {
            "status": "queued", "events": [], "next_sequence": 1, "approval": None,
            "title": None, "validation_status": None, "output_files": [], "error": None,
            "started_monotonic": time.monotonic(), "duration_seconds": None,
            "evaluation": None,
            "user_id": user.id,
        }
    try:
        await storage.create_project(run_id, user.id, request.project_description.strip())
        db_uploads = []
        total_upload_size = 0
        for upload in files:
            name = Path(upload.filename or "evidence.txt").name
            suffix = Path(name).suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                raise HTTPException(status_code=415, detail=f"Unsupported evidence file type: {suffix or 'none'}.")
            content_parts = []
            file_size = 0
            while chunk := await upload.read(1024 * 1024):
                file_size += len(chunk)
                total_upload_size += len(chunk)
                if file_size > MAX_UPLOAD_BYTES or total_upload_size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Total upload size exceeds 50 MB.")
                content_parts.append(chunk)
            content = b"".join(content_parts)
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
            db_uploads.append((safe_name, upload.content_type or "application/octet-stream", content))
            await upload.seek(0)
        await storage.store_project_files(run_id, db_uploads)
        uploaded_files = _save_uploads(run_id, files)
    except HTTPException as exc:
        with _runs_lock:
            _runs[run_id]["status"] = "failed"
            _runs[run_id]["error"] = exc.detail
        await storage.update_project(run_id, "failed")
        raise
    except Exception:
        with _runs_lock:
            _runs[run_id]["status"] = "failed"
        await storage.update_project(run_id, "failed")
        raise
    graph_input = {
        "project_description": request.project_description.strip(),
        "max_revisions": request.max_revisions,
        "uploaded_files": uploaded_files,
        "messages": [],
        "actual_results": request.actual_results,
        "paper_metadata": {"authors": request.authors},
        "generate_architecture_diagram": request.generate_architecture_diagram,
        "output_dir": str(Path("outputs") / "final" / run_id),
    }
    with _runs_lock:
        runtime = _runtime_snapshot(_runs[run_id])
    persisted_input = {"__initial__": graph_input}
    await storage.update_project(run_id, "queued", runtime=runtime, input_data=persisted_input)
    return RunAccepted(run_id=run_id, status="queued")


@app.get("/api/v1/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str, user: User = Depends(current_user)) -> RunStatus:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    with _runs_lock:
        status = "stopping" if record.get("stop_requested") else record["status"]
        return RunStatus(
            run_id=run_id,
            status=status,
            events=list(record["events"]),
            approval=record["approval"],
            title=record["title"],
            validation_status=record["validation_status"],
            output_files=record["output_files"],
            duration_seconds=(
                record["duration_seconds"]
                if record["duration_seconds"] is not None
                else max(0.0, time.monotonic() - record["started_monotonic"])
            ),
            error=record["error"],
        )


@app.post("/api/v1/runs/{run_id}/stop", status_code=202)
async def stop_run(run_id: str, user: User = Depends(current_user)) -> dict[str, str]:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    with _runs_lock:
        if record["status"] == "stopped":
            return {"run_id": run_id, "status": "stopped"}
        if record["status"] == "running":
            record["stop_requested"] = True
            runtime = _runtime_snapshot(record)
            database_status = "running"
            response_status = "stopping"
        elif record["status"] in {"queued", "awaiting_approval"}:
            record["status"] = "stopped"
            record["stop_requested"] = False
            record["error"] = "Stopped by user."
            record["duration_seconds"] = max(0.0, time.monotonic() - record["started_monotonic"])
            runtime = _runtime_snapshot(record)
            database_status = "stopped"
            response_status = "stopped"
        else:
            raise HTTPException(status_code=409, detail="This run can no longer be stopped.")
    await storage.update_project(run_id, database_status, runtime=runtime)
    return {"run_id": run_id, "status": response_status}


@app.post("/api/v1/runs/{run_id}/approval", response_model=RunAccepted, status_code=202)
async def resume_run(
    run_id: str,
    request: ApprovalRequest,
    user: User = Depends(current_user),
) -> RunAccepted:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    with _runs_lock:
        if record["status"] != "awaiting_approval":
            raise HTTPException(status_code=409, detail="This run is not waiting for outline approval.")
        active_runs = sum(item["status"] in {"queued", "running"} for item in _runs.values())
        if active_runs >= MAX_ACTIVE_RUNS:
            raise HTTPException(status_code=429, detail="The service is at its active-run limit. Try again shortly.")
    project_name = (request.project_name or "").strip()
    if project_name and not await storage.update_owned_project_name(run_id, user.id, project_name):
        raise HTTPException(status_code=404, detail="Project not found.")
    selected_title = (request.selected_title or "").strip()
    if selected_title and not await storage.update_owned_project_title(run_id, user.id, selected_title):
        raise HTTPException(status_code=404, detail="Project not found.")
    with _runs_lock:
        if record["status"] != "awaiting_approval":
            raise HTTPException(status_code=409, detail="This run is not waiting for outline approval.")
        record["status"] = "queued"
        record["approval"] = None
    resume: dict[str, Any] = {"status": request.status, "feedback": request.feedback}
    if request.selected_title:
        resume["selected_title"] = request.selected_title
    with _runs_lock:
        runtime = _runtime_snapshot(record)
    stored_input = await storage.get_project_input(run_id) or {}
    if "__initial__" not in stored_input:
        stored_input = {"__initial__": stored_input}
    stored_input["__command__"] = resume
    await storage.update_project(run_id, "queued", runtime=runtime, input_data=stored_input)
    return RunAccepted(run_id=run_id, status="queued")


@app.get("/api/v1/runs/{run_id}/state", response_model=PaperStateResponse)
def get_paper_state(run_id: str, user: User = Depends(current_user)) -> PaperStateResponse:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    if record["status"] == "queued":
        return PaperStateResponse(values={})
    try:
        snapshot = paper.app.get_state(_config(run_id))
    except ValueError:
        return PaperStateResponse(values={})
    values = snapshot.values or {}
    visible_keys = {
        "project_profile", "missing_information", "research_gap", "literature_results",
        "paper_outline", "selected_title", "abstract", "index_terms", "introduction",
        "motivation", "related_work", "research_gaps", "proposed_work",
        "results_and_discussion", "conclusion_and_future_work", "final_manuscript",
        "formula_records",
        "final_validation_status", "final_validation_issues", "final_validation_warnings",
        "citation_records", "citation_issues", "claim_issues", "consistency_issues",
        "review_issues", "verification_results", "paper_evaluation", "revision_count", "output_files",
    }
    safe_values = {key: values[key] for key in visible_keys if key in values}
    return PaperStateResponse(values=jsonable_encoder(safe_values))


@app.get("/api/v1/runs/{run_id}/evaluation")
def get_evaluation(run_id: str, user: User = Depends(current_user)) -> dict[str, Any]:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    if record.get("evaluation") is None:
        raise HTTPException(status_code=404, detail="The automated evaluation is not available for this run yet.")
    return record["evaluation"]


@app.get("/api/v1/runs/{run_id}/files/{filename}")
def download_file(run_id: str, filename: str, user: User = Depends(current_user)) -> FileResponse:
    record = _run_record(run_id)
    if record.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Run not found.")
    candidate = next((Path(path) for path in record["output_files"] if Path(path).name == filename), None)
    if candidate is None:
        raise HTTPException(status_code=404, detail="File not found for this run.")
    resolved = (PROJECT_ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not resolved.is_relative_to(OUTPUT_ROOT) or not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found for this run.")
    return FileResponse(resolved, filename=resolved.name)
