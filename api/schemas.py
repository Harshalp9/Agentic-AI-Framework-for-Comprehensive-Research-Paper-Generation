"""HTTP request and response schemas for the PaperForge API."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PaperRunRequest(BaseModel):
    project_description: str = Field(min_length=30, max_length=30000)
    actual_results: dict[str, Any] = Field(default_factory=dict)
    authors: list[str] = Field(default_factory=list, max_length=30)
    generate_architecture_diagram: bool = False
    max_revisions: int = Field(default=2, ge=0, le=4)


class ApprovalRequest(BaseModel):
    status: Literal["approved", "rejected"]
    feedback: str = Field(default="", max_length=5000)
    selected_title: str | None = Field(default=None, max_length=500)


class RunAccepted(BaseModel):
    run_id: str
    status: Literal["queued", "running", "awaiting_approval"]


class RunEvent(BaseModel):
    sequence: int
    node: str
    message: str


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "awaiting_approval", "completed", "failed"]
    events: list[RunEvent] = Field(default_factory=list)
    approval: dict[str, Any] | None = None
    title: str | None = None
    validation_status: str | None = None
    output_files: list[str] = Field(default_factory=list)
    duration_seconds: float | None = None
    error: str | None = None


class PaperStateResponse(BaseModel):
    values: dict[str, Any]
