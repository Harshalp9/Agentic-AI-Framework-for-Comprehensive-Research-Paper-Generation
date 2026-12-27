"""College account authentication helpers."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, Header, HTTPException
from pwdlib import PasswordHash

from storage import User, find_user_by_email

PASSWORD_HASHER = PasswordHash.recommended()
TOKEN_ALGORITHM = "HS256"
TOKEN_LIFETIME_HOURS = 12


def _secret() -> str:
    secret = os.getenv("PAPERFORGE_JWT_SECRET", "").strip()
    if os.getenv("ENVIRONMENT", "development").lower() == "production":
        if len(secret) < 32:
            raise RuntimeError("PAPERFORGE_JWT_SECRET must contain at least 32 characters in production.")
    return secret or "local-development-secret-change-before-deployment"


def issue_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode({
        "sub": user.id,
        "email": user.email,
        "iat": now,
        "exp": now + timedelta(hours=TOKEN_LIFETIME_HOURS),
        "jti": uuid.uuid4().hex,
    }, _secret(), algorithm=TOKEN_ALGORITHM)


async def current_user(authorization: str | None = Header(default=None)) -> User:
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not token:
        raise HTTPException(status_code=401, detail="Sign in with your @vit.edu account.", headers={"WWW-Authenticate": "Bearer"})
    payload = {}
    try:
        payload = jwt.decode(token, _secret(), algorithms=[TOKEN_ALGORITHM])
        user = await find_user_by_email(str(payload.get("email", "")).lower())
    except (jwt.PyJWTError, ValueError):
        user = None
    if user is None or user.id != payload.get("sub"):
        raise HTTPException(status_code=401, detail="Invalid or expired sign-in token.", headers={"WWW-Authenticate": "Bearer"})
    return user
