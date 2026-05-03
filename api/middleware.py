"""
api/middleware.py
─────────────────
Request logging middleware.
Logs every request: method, path, status code, and latency.
Writes structured JSON logs to logs/requests.jsonl for later analysis.
"""

import json
import time
import uuid
from pathlib import Path

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from config import settings


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every request with timing to console and to logs/requests.jsonl."""

    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        start      = time.time()

        # Process the request
        response = await call_next(request)

        latency_ms = round((time.time() - start) * 1000)

        # Console log
        status_color = "✓" if response.status_code < 400 else "✗"
        print(
            f"  {status_color} [{request_id}] "
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} "
            f"({latency_ms}ms)"
        )

        # Structured JSON log to file
        log_entry = {
            "request_id": request_id,
            "method":     request.method,
            "path":       request.url.path,
            "status":     response.status_code,
            "latency_ms": latency_ms,
            "timestamp":  time.time(),
        }

        try:
            log_path = settings.logs_dir / "requests.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception:
            pass  # Never let logging break the request

        return response
