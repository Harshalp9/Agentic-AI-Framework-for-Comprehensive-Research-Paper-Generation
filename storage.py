"""Async database storage for accounts, uploaded evidence, and paper projects."""

from __future__ import annotations

import os
import json
import uuid
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, LargeBinary, String, Text, delete, inspect, select, text, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool


def _database_url() -> str:
    value = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./paperforge.db")
    if value.startswith("postgres://"):
        value = value.replace("postgres://", "postgresql+asyncpg://", 1)
    elif value.startswith("postgresql://"):
        value = value.replace("postgresql://", "postgresql+asyncpg://", 1)
    return value


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(512))
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    verification_code_hash: Mapped[str | None] = mapped_column(String(512), nullable=True)
    verification_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    verification_attempts: Mapped[int] = mapped_column(Integer, default=0)
    verification_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    description: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    title: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    project_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    manuscript: Mapped[str | None] = mapped_column(Text, nullable=True)
    state_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    runtime_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ProjectFile(Base):
    __tablename__ = "project_files"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    media_type: Mapped[str] = mapped_column(String(255), default="application/octet-stream")
    content: Mapped[bytes] = mapped_column(LargeBinary)


class LiteraturePaper(Base):
    """A retrieved source scoped to the project (and therefore its owner)."""
    __tablename__ = "literature_papers"
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    source_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    paper_json: Mapped[str] = mapped_column(Text)


# Graph workers bridge the synchronous LangGraph API with short asyncio.run
# calls. NullPool prevents async driver connections from crossing event loops.
engine = create_async_engine(_database_url(), poolclass=NullPool)
Session = async_sessionmaker(engine, expire_on_commit=False)
_sqlite_claim_lock = asyncio.Lock()


async def initialize() -> None:
    if engine.url.get_backend_name() == "sqlite":
        Path(engine.url.database or "paperforge.db").parent.mkdir(parents=True, exist_ok=True)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        def ensure_project_columns(sync_connection) -> None:
            project_columns = {column["name"] for column in inspect(sync_connection).get_columns("projects")}
            for name, definition in (("runtime_json", "TEXT"), ("input_json", "TEXT"), ("project_name", "VARCHAR(200)")):
                if name not in project_columns:
                    sync_connection.execute(text(f"ALTER TABLE projects ADD COLUMN {name} {definition}"))
            user_columns = {column["name"] for column in inspect(sync_connection).get_columns("users")}
            migrations = {
                "is_verified": "BOOLEAN NOT NULL DEFAULT FALSE",
                "verification_code_hash": "VARCHAR(512)",
                "verification_expires_at": "TIMESTAMP WITH TIME ZONE",
                "verification_attempts": "INTEGER NOT NULL DEFAULT 0",
                "verification_sent_at": "TIMESTAMP WITH TIME ZONE",
            }
            for name, definition in migrations.items():
                if name not in user_columns:
                    sync_connection.execute(text(f"ALTER TABLE users ADD COLUMN {name} {definition}"))
        await connection.run_sync(ensure_project_columns)


async def register_user(user_id: str, email: str, password_hash: str, *, is_verified: bool,
                       code_hash: str | None, expires_at: datetime | None,
                       sent_at: datetime | None) -> None:
    async with Session() as session:
        session.add(User(id=user_id, email=email, password_hash=password_hash,
                         is_verified=is_verified, verification_code_hash=code_hash,
                         verification_expires_at=expires_at, verification_sent_at=sent_at))
        await session.commit()


async def save_verification(email: str, code_hash: str, expires_at: datetime) -> bool:
    async with Session() as session:
        user = await session.scalar(select(User).where(User.email == email))
        if user is not None and not user.is_verified:
            now = datetime.now(timezone.utc)
            last_sent = user.verification_sent_at
            if last_sent is not None and last_sent.tzinfo is None:
                last_sent = last_sent.replace(tzinfo=timezone.utc)
            if last_sent is not None and now - last_sent < timedelta(seconds=60):
                return False
            user.verification_code_hash = code_hash
            user.verification_expires_at = expires_at
            user.verification_attempts = 0
            user.verification_sent_at = now
            await session.commit()
            return True
        return False


async def record_verification_failure(email: str) -> None:
    async with Session() as session:
        await session.execute(
            update(User)
            .where(User.email == email, User.is_verified.is_(False))
            .values(verification_attempts=User.verification_attempts + 1)
        )
        await session.commit()


async def clear_verification_cooldown(email: str) -> None:
    async with Session() as session:
        user = await session.scalar(select(User).where(User.email == email))
        if user is not None and not user.is_verified:
            user.verification_sent_at = None
            await session.commit()


async def verify_user(email: str) -> User | None:
    async with Session() as session:
        user = await session.scalar(select(User).where(User.email == email))
        if user is not None:
            user.is_verified = True
            user.verification_code_hash = None
            user.verification_expires_at = None
            await session.commit()
        return user


async def find_user_by_email(email: str) -> User | None:
    async with Session() as session:
        return await session.scalar(select(User).where(User.email == email))


async def create_project(project_id: str, user_id: str, description: str) -> None:
    async with Session() as session:
        session.add(Project(id=project_id, user_id=user_id, description=description, status="uploading"))
        await session.commit()


async def store_project_files(project_id: str, uploads: list[tuple[str, str, bytes]]) -> None:
    async with Session() as session:
        session.add_all(ProjectFile(
            id=uuid.uuid4().hex,
            project_id=project_id,
            filename=name,
            media_type=media_type,
            content=content,
        ) for name, media_type, content in uploads)
        await session.commit()


async def update_project(project_id: str, status: str, title: str | None = None,
                         manuscript: str | None = None, state_json: str | None = None,
                         runtime: dict[str, Any] | None = None,
                         input_data: dict[str, Any] | None = None) -> None:
    async with Session() as session:
        project = await session.get(Project, project_id)
        if project:
            project.status = status
            if title is not None:
                project.title = title
            if manuscript is not None:
                project.manuscript = manuscript
            if state_json is not None:
                project.state_json = state_json
            if runtime is not None:
                project.runtime_json = json.dumps(runtime, ensure_ascii=False)
            if input_data is not None:
                project.input_json = json.dumps(input_data, ensure_ascii=False)
            await session.commit()


async def claim_next_queued_project() -> dict[str, Any] | None:
    """Atomically claim one durable queued run for a workflow worker."""
    async def claim() -> dict[str, Any] | None:
        async with Session.begin() as session:
            statement = (
                select(Project)
                .where(Project.status == "queued")
                .order_by(Project.created_at, Project.id)
                .limit(1)
            )
            if engine.url.get_backend_name() == "postgresql":
                statement = statement.with_for_update(skip_locked=True)
            project = await session.scalar(statement)
            if project is None:
                return None
            project.status = "running"
            return {
                "run_id": project.id,
                "user_id": project.user_id,
                "input": json.loads(project.input_json) if project.input_json else {},
            }

    if engine.url.get_backend_name() == "sqlite":
        async with _sqlite_claim_lock:
            return await claim()
    return await claim()


async def update_owned_project_name(project_id: str, user_id: str, project_name: str) -> bool:
    async with Session() as session:
        project = await session.scalar(
            select(Project).where(Project.id == project_id, Project.user_id == user_id)
        )
        if project is None:
            return False
        project.project_name = project_name
        await session.commit()
        return True


async def update_owned_project_title(project_id: str, user_id: str, title: str) -> bool:
    async with Session() as session:
        project = await session.scalar(
            select(Project).where(Project.id == project_id, Project.user_id == user_id)
        )
        if project is None:
            return False
        project.title = title
        await session.commit()
        return True


async def owned_project(project_id: str, user_id: str) -> Project | None:
    async with Session() as session:
        return await session.scalar(select(Project).where(Project.id == project_id, Project.user_id == user_id))


async def list_projects(user_id: str) -> list[dict[str, Any]]:
    async with Session() as session:
        projects = (await session.scalars(select(Project).where(Project.user_id == user_id).order_by(Project.created_at.desc()))).all()
        return [{"run_id": row.id, "description": row.description, "status": row.status,
                 "title": row.title, "project_name": row.project_name or row.title,
                 "created_at": row.created_at.isoformat()} for row in projects]


async def project_detail(project_id: str, user_id: str) -> dict[str, Any] | None:
    async with Session() as session:
        project = await session.scalar(select(Project).where(Project.id == project_id, Project.user_id == user_id))
        if project is None:
            return None
        files = (await session.scalars(select(ProjectFile).where(ProjectFile.project_id == project_id))).all()
        return {
            "run_id": project.id,
            "description": project.description,
            "status": project.status,
            "title": project.title,
            "project_name": project.project_name,
            "manuscript": project.manuscript,
            "state": json.loads(project.state_json) if project.state_json else None,
            "uploaded_files": [{"filename": item.filename, "media_type": item.media_type} for item in files],
            "created_at": project.created_at.isoformat(),
        }


async def save_project_papers(project_id: str, papers: list[dict[str, Any]]) -> None:
    """Replace a project's retrieved-paper snapshot within its owning project."""
    async with Session() as session:
        project = await session.get(Project, project_id)
        if project is None:
            return
        await session.execute(
            LiteraturePaper.__table__.delete().where(LiteraturePaper.project_id == project_id)
        )
        rows = []
        for index, paper in enumerate(papers, 1):
            source_id = str(paper.get("source_id") or f"SRC{index}")
            rows.append(LiteraturePaper(
                project_id=project_id,
                source_id=source_id,
                paper_json=json.dumps(paper, ensure_ascii=False),
            ))
        session.add_all(rows)
        await session.commit()


async def owned_project_papers(project_id: str, user_id: str) -> list[dict[str, Any]] | None:
    """Return papers only when the requested project belongs to this user."""
    async with Session() as session:
        project_exists = await session.scalar(
            select(Project.id).where(Project.id == project_id, Project.user_id == user_id)
        )
        if project_exists is None:
            return None
        rows = (await session.scalars(
            select(LiteraturePaper)
            .where(LiteraturePaper.project_id == project_id)
            .order_by(LiteraturePaper.source_id)
        )).all()
        return [json.loads(row.paper_json) for row in rows]


async def delete_stopped_project(project_id: str, user_id: str) -> bool:
    """Delete a stopped project only when it belongs to the requesting user."""
    async with Session() as session:
        project = await session.scalar(
            select(Project).where(
                Project.id == project_id,
                Project.user_id == user_id,
                Project.status == "stopped",
            )
        )
        if project is None:
            return False
        await session.execute(delete(LiteraturePaper).where(LiteraturePaper.project_id == project_id))
        await session.execute(delete(ProjectFile).where(ProjectFile.project_id == project_id))
        await session.delete(project)
        await session.commit()
        return True


async def stored_projects() -> list[dict[str, Any]]:
    async with Session() as session:
        projects = (await session.scalars(select(Project))).all()
        return [{
            "run_id": project.id,
            "user_id": project.user_id,
            "description": project.description,
            "status": project.status,
            "input": json.loads(project.input_json) if project.input_json else None,
            "runtime": json.loads(project.runtime_json) if project.runtime_json else {},
        } for project in projects]


async def get_project_input(project_id: str) -> dict[str, Any] | None:
    async with Session() as session:
        project = await session.get(Project, project_id)
        return json.loads(project.input_json) if project and project.input_json else None


async def project_files(project_id: str) -> list[dict[str, Any]]:
    async with Session() as session:
        files = (await session.scalars(select(ProjectFile).where(ProjectFile.project_id == project_id))).all()
        return [{"filename": row.filename, "media_type": row.media_type, "content": row.content} for row in files]


async def owned_project_file(project_id: str, user_id: str, filename: str) -> dict[str, Any] | None:
    async with Session() as session:
        result = await session.execute(
            select(ProjectFile.filename, ProjectFile.media_type, ProjectFile.content)
            .join(Project, Project.id == ProjectFile.project_id)
            .where(ProjectFile.project_id == project_id, Project.user_id == user_id,
                   ProjectFile.filename == filename)
        )
        row = result.first()
        if row is None:
            return None
        return {"filename": row.filename, "media_type": row.media_type, "content": row.content}
