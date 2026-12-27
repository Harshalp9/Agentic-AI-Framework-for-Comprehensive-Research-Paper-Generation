"""HTTP request and response schemas for the PaperForge API."""

import os
from typing import Any, Literal

from pydantic import BaseModel, Field


class PaperRunRequest(BaseModel):
    project_description: str = Field(min_length=30, max_length=30000)
    actual_results: dict[str, Any] = Field(default_factory=dict)
    authors: list[str] = Field(default_factory=list, max_length=30)
    generate_architecture_diagram: bool = False
    max_revisions: int = Field(default_factory=lambda: int(os.getenv("MAX_REVISIONS", "1")), ge=0, le=4)


class ApprovalRequest(BaseModel):
    status: Literal["approved", "rejected"]
    feedback: str = Field(default="", max_length=5000)
    selected_title: str | None = Field(default=None, max_length=500)
    project_name: str | None = Field(default=None, max_length=200)


class RunAccepted(BaseModel):
    run_id: str
    status: Literal["queued", "running", "awaiting_approval"]


class RecoveryRequest(BaseModel):
    action: Literal["resume", "stop"]


class RunEvent(BaseModel):
    sequence: int
    node: str
    message: str


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "stopping", "awaiting_approval", "interrupted", "stopped", "completed", "failed"]
    events: list[RunEvent] = Field(default_factory=list)
    approval: dict[str, Any] | None = None
    title: str | None = None
    validation_status: str | None = None
    output_files: list[str] = Field(default_factory=list)
    duration_seconds: float | None = None
    error: str | None = None


class PaperStateResponse(BaseModel):
    values: dict[str, Any]


class AccountRequest(BaseModel):
    email: str = Field(min_length=6, max_length=254)
    password: str = Field(min_length=12, max_length=128)


class AccountResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    email: str


class VerificationPendingResponse(BaseModel):
    email: str
    verification_required: bool = True


class EmailVerificationRequest(BaseModel):
    email: str = Field(min_length=6, max_length=254)
    code: str = Field(pattern=r"^\d{6}$")


class VerificationResendRequest(BaseModel):
    email: str = Field(min_length=6, max_length=254)
