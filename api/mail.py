"""SMTP delivery for account verification codes."""

from __future__ import annotations

import asyncio
import os
import smtplib
import ssl
from email.message import EmailMessage


def configured() -> bool:
    return all(os.getenv(key, "").strip() for key in ("SMTP_HOST", "SMTP_FROM"))


def required() -> bool:
    return os.getenv("ENVIRONMENT", "development").lower() == "production" or os.getenv(
        "EMAIL_VERIFICATION_REQUIRED", "false"
    ).lower() in {"1", "true", "yes"}


def validate_production_configuration() -> None:
    if required() and not configured():
        raise RuntimeError("SMTP_HOST and SMTP_FROM are required for production account verification.")
    if not required():
        return
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
    except ValueError as exc:
        raise RuntimeError("SMTP_PORT must be a valid TCP port number.") from exc
    if not 1 <= port <= 65535:
        raise RuntimeError("SMTP_PORT must be a valid TCP port number.")
    if bool(os.getenv("SMTP_USERNAME", "").strip()) != bool(os.getenv("SMTP_PASSWORD", "")):
        raise RuntimeError("SMTP_USERNAME and SMTP_PASSWORD must be set together.")


def _send(email: str, code: str) -> None:
    host = os.environ["SMTP_HOST"].strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    message = EmailMessage()
    message["Subject"] = "Your PaperForge verification code"
    message["From"] = os.getenv("SMTP_FROM", "").strip()
    message["To"] = email
    message.set_content(
        f"Your PaperForge verification code is {code}. It expires in 10 minutes. "
        "If you did not create this account, you can ignore this email."
    )
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context()) as server:
            if username:
                server.login(username, password)
            server.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls(context=ssl.create_default_context())
            if username:
                server.login(username, password)
            server.send_message(message)


async def send_verification(email: str, code: str) -> None:
    await asyncio.to_thread(_send, email, code)
