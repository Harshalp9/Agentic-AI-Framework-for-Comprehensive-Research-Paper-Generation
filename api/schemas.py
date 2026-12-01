"""HTTP request and response schemas for the PaperForge API."""

from typing import Annotated, Any, Literal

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


class EvaluationSubmission(BaseModel):
    quality_completeness: int = Field(ge=1, le=5)
    quality_clarity: int = Field(ge=1, le=5)
    quality_project_alignment: int = Field(ge=1, le=5)
    quality_academic_structure: int = Field(ge=1, le=5)
    equation_ratings: list[Annotated[int, Field(ge=1, le=5)]] = Field(default_factory=list)
    quality_notes: str = Field(default="", max_length=3000)
    equation_notes: str = Field(default="", max_length=3000)


class EvaluationResponse(BaseModel):
    run_id: str
    duration_seconds: float
    quality_average: float
    equation_average: float | None = None
    evaluated_at: str
    report_path: str


class PaperStateResponse(BaseModel):
    values: dict[str, Any]
