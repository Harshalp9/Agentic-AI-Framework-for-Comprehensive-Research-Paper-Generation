"""FastAPI service exposing PaperForge's existing LangGraph workflow."""

from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from langgraph.types import Command
from pydantic import ValidationError

import paper
from api.schemas import (
    ApprovalRequest,
    EvaluationResponse,
    EvaluationSubmission,
    PaperRunRequest,
    PaperStateResponse,
    RunAccepted,
    RunEvent,
    RunStatus,
)


app = FastAPI(
    title="PaperForge API",
    version="1.0.0",
    description="HTTP interface for the PaperForge research-paper workflow.",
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


def _authorize(authorization: str | None = Header(default=None)) -> None:
    """Require a bearer token when PAPERFORGE_API_KEY is configured."""
    expected = os.getenv("PAPERFORGE_API_KEY", "").strip()
    if not expected:
        return  # Local development; configure a key before network exposure.
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API token.")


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


def _execute_run(run_id: str, graph_input: Any) -> None:
    config = _config(run_id)
    with _runs_lock:
        _runs[run_id]["status"] = "running"
        _runs[run_id]["error"] = None
    try:
        for chunk in paper.app.stream(graph_input, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    item = update[0] if update else None
                    approval = getattr(item, "value", {}) if item is not None else {}
                    with _runs_lock:
                        _runs[run_id]["approval"] = jsonable_encoder(approval)
                        _runs[run_id]["status"] = "awaiting_approval"
                    return
                _add_event(run_id, node, update)

        snapshot = paper.app.get_state(config)
        values = snapshot.values or {}
        with _runs_lock:
            record = _runs[run_id]
            record["status"] = "completed"
            record["title"] = values.get("selected_title")
            record["validation_status"] = values.get("final_validation_status")
            record["output_files"] = values.get("output_files", [])
            record["approval"] = None
            record["duration_seconds"] = max(0.0, time.monotonic() - record["started_monotonic"])
    except Exception as exc:  # noqa: BLE001
        with _runs_lock:
            record = _runs[run_id]
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            record["duration_seconds"] = max(0.0, time.monotonic() - record["started_monotonic"])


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


@app.get("/api/v1/health")
def health(_: None = Depends(_authorize)) -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/runs", response_model=RunAccepted, status_code=202)
async def create_run(
    background_tasks: BackgroundTasks,
    payload: str = Form(..., description="JSON matching PaperRunRequest."),
    files: list[UploadFile] = File(default=[]),
    _: None = Depends(_authorize),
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
        }
    try:
        uploaded_files = _save_uploads(run_id, files)
    except HTTPException as exc:
        with _runs_lock:
            _runs[run_id]["status"] = "failed"
            _runs[run_id]["error"] = exc.detail
        raise
    graph_input = {
        "project_description": request.project_description.strip(),
        "max_revisions": request.max_revisions,
        "uploaded_files": uploaded_files,
        "messages": [],
        "actual_results": request.actual_results,
        "paper_metadata": {"authors": request.authors},
        "generate_architecture_diagram": request.generate_architecture_diagram,
    }
    background_tasks.add_task(_execute_run, run_id, graph_input)
    return RunAccepted(run_id=run_id, status="queued")


@app.get("/api/v1/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str, _: None = Depends(_authorize)) -> RunStatus:
    record = _run_record(run_id)
    with _runs_lock:
        return RunStatus(
            run_id=run_id,
            status=record["status"],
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


@app.post("/api/v1/runs/{run_id}/approval", response_model=RunAccepted, status_code=202)
def resume_run(
    run_id: str,
    request: ApprovalRequest,
    background_tasks: BackgroundTasks,
    _: None = Depends(_authorize),
) -> RunAccepted:
    record = _run_record(run_id)
    with _runs_lock:
        if record["status"] != "awaiting_approval":
            raise HTTPException(status_code=409, detail="This run is not waiting for outline approval.")
        active_runs = sum(item["status"] in {"queued", "running"} for item in _runs.values())
        if active_runs >= MAX_ACTIVE_RUNS:
            raise HTTPException(status_code=429, detail="The service is at its active-run limit. Try again shortly.")
        record["status"] = "queued"
        record["approval"] = None
    resume: dict[str, Any] = {"status": request.status, "feedback": request.feedback}
    if request.selected_title:
        resume["selected_title"] = request.selected_title
    background_tasks.add_task(_execute_run, run_id, Command(resume=resume))
    return RunAccepted(run_id=run_id, status="queued")


@app.get("/api/v1/runs/{run_id}/state", response_model=PaperStateResponse)
def get_paper_state(run_id: str, _: None = Depends(_authorize)) -> PaperStateResponse:
    record = _run_record(run_id)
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
        "review_issues", "verification_results", "revision_count", "output_files",
    }
    safe_values = {key: values[key] for key in visible_keys if key in values}
    return PaperStateResponse(values=jsonable_encoder(safe_values))


@app.post("/api/v1/runs/{run_id}/evaluation", response_model=EvaluationResponse)
def submit_evaluation(
    run_id: str,
    request: EvaluationSubmission,
    _: None = Depends(_authorize),
) -> EvaluationResponse:
    """Save human quality and equation ratings with measured run duration."""
    record = _run_record(run_id)
    if record["status"] != "completed":
        raise HTTPException(status_code=409, detail="Evaluation is available after a run completes.")
    try:
        snapshot = paper.app.get_state(_config(run_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Completed manuscript state was not found.") from exc
    values = snapshot.values or {}
    formula_records = values.get("formula_records", [])
    if len(request.equation_ratings) != len(formula_records):
        raise HTTPException(status_code=422, detail="Provide one correctness rating for each generated equation.")

    quality_scores = {
        "completeness": request.quality_completeness,
        "clarity": request.quality_clarity,
        "project_alignment": request.quality_project_alignment,
        "academic_structure": request.quality_academic_structure,
    }
    equation_rows = [
        {
            **formula,
            "reviewer_correctness_rating": request.equation_ratings[index],
        }
        for index, formula in enumerate(formula_records)
    ]
    duration = record["duration_seconds"]
    if duration is None:
        duration = max(0.0, time.monotonic() - record["started_monotonic"])
    evaluated_at = datetime.now(timezone.utc).isoformat()
    report = {
        "run_id": run_id,
        "title": record.get("title"),
        "evaluated_at": evaluated_at,
        "duration_seconds": round(duration, 3),
        "quality_scores": quality_scores,
        "quality_average": round(sum(quality_scores.values()) / len(quality_scores), 2),
        "quality_notes": request.quality_notes,
        "equations": equation_rows,
        "equation_average": (
            round(sum(request.equation_ratings) / len(request.equation_ratings), 2)
            if request.equation_ratings else None
        ),
        "equation_notes": request.equation_notes,
    }
    EVALUATION_ROOT.mkdir(parents=True, exist_ok=True)
    destination = EVALUATION_ROOT / f"{run_id}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(destination)
    with _runs_lock:
        record["evaluation"] = report
    return EvaluationResponse(
        run_id=run_id,
        duration_seconds=report["duration_seconds"],
        quality_average=report["quality_average"],
        equation_average=report["equation_average"],
        evaluated_at=evaluated_at,
        report_path=str(destination.relative_to(PROJECT_ROOT)),
    )


@app.get("/api/v1/runs/{run_id}/evaluation")
def get_evaluation(run_id: str, _: None = Depends(_authorize)) -> dict[str, Any]:
    record = _run_record(run_id)
    if record.get("evaluation") is None:
        raise HTTPException(status_code=404, detail="No evaluation has been submitted for this run.")
    return record["evaluation"]


@app.get("/api/v1/runs/{run_id}/files/{filename}")
def download_file(run_id: str, filename: str, _: None = Depends(_authorize)) -> FileResponse:
    record = _run_record(run_id)
    candidate = next((Path(path) for path in record["output_files"] if Path(path).name == filename), None)
    if candidate is None:
        raise HTTPException(status_code=404, detail="File not found for this run.")
    resolved = (PROJECT_ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not resolved.is_relative_to(OUTPUT_ROOT) or not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found for this run.")
    return FileResponse(resolved, filename=resolved.name)
