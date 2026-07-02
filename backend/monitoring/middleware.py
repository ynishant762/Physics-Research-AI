"""FastAPI middleware — request timing, request ID injection, and structured logging."""

import time
import asyncio

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from monitoring.telemetry import get_metrics
from monitoring.request_context import new_request_id, set_request_id


class RequestTimingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        rid = request.headers.get("X-Request-ID") or new_request_id()
        set_request_id(rid)

        start       = time.monotonic()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            duration_ms = (time.monotonic() - start) * 1000
            registry    = get_metrics()
            path        = request.url.path
            method      = request.method

            # Fire-and-forget — do not delay the response
            asyncio.create_task(registry.record(
                "http.request_duration_ms",
                duration_ms,
                method=method,
                path=path,
                status=str(status_code),
            ))
            asyncio.create_task(registry.increment(
                "http.requests",
                method=method,
                path=path,
                status=str(status_code),
            ))
            if status_code >= 500:
                asyncio.create_task(registry.increment(
                    "http.errors",
                    method=method,
                    path=path,
                    status=str(status_code),
                ))
