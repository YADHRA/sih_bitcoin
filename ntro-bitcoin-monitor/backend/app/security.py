"""
Security layer for an offline, single-tenant forensic tool - not a
multi-tenant service, so this is deliberately simple:

- Auth: a static bearer token compared against API_KEY loaded from the
  environment / a local .env file (never hardcoded in source). Missing or
  wrong key -> 401. No OAuth, no external identity provider - offline only.
- Audit logging: every request to the three Contract D endpoints gets a
  structured log line (timestamp, endpoint, path params, caller identity,
  response status) written to logs/audit.log - chain-of-custody for a
  forensic tool, wired as middleware so it can't be forgotten on one
  handler and not another.
- File-integrity hashing: see backend/app/services/data_loader.py, which
  computes the SHA-256s this module's /internal/integrity route (in main.py)
  exposes.
"""

from __future__ import annotations

import hmac
import json
import logging
import logging.handlers
import os
import time
from pathlib import Path

from fastapi import Header, HTTPException, Request, status
from starlette.middleware.base import BaseHTTPMiddleware

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "logs"
AUDIT_LOG_PATH = LOG_DIR / "audit.log"

AUDITED_PREFIXES = ("/alerts", "/entity", "/evaluation", "/graph", "/map")

audit_logger = logging.getLogger("ntro.audit")
audit_logger.setLevel(logging.INFO)
audit_logger.propagate = False
if not audit_logger.handlers:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        AUDIT_LOG_PATH, maxBytes=5_000_000, backupCount=3
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(handler)


def _load_api_key() -> str:
    key = os.environ.get("API_KEY")
    if not key:
        raise RuntimeError(
            "API_KEY is not set - copy .env.example to .env and set a key "
            "before starting the server (never hardcode it in source)."
        )
    return key


async def verify_api_key(
    request: Request,
    authorization: str | None = Header(default=None),
    x_analyst_id: str | None = Header(default=None),
) -> str:
    """FastAPI dependency: expects `Authorization: Bearer <API_KEY>`.
    On success, stashes a caller identity on request.state for the audit
    middleware to log (the optional X-Analyst-Id header lets a real caller
    attach a human identity for chain-of-custody; falls back to a masked
    key prefix if not supplied)."""
    expected = _load_api_key()

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header (expected 'Bearer <API_KEY>')",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    caller = x_analyst_id or f"key:{token[:6]}..."
    request.state.caller_id = caller
    return caller


class AuditLogMiddleware(BaseHTTPMiddleware):
    """Structured audit line for every request to the three Contract D
    endpoints - fires regardless of whether auth succeeded, so failed auth
    attempts are part of the chain of custody too."""

    async def dispatch(self, request: Request, call_next):
        if not request.url.path.startswith(AUDITED_PREFIXES):
            return await call_next(request)

        start = time.time()
        response = await call_next(request)
        duration_ms = round((time.time() - start) * 1000, 2)

        caller = getattr(request.state, "caller_id", "unauthenticated")
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "method": request.method,
            "path": request.url.path,
            "path_params": dict(request.path_params),
            "caller": caller,
            "status": response.status_code,
            "duration_ms": duration_ms,
        }
        audit_logger.info(json.dumps(entry))
        return response
