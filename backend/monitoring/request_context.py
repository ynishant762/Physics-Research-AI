"""Request context — propagates request_id through async context and loguru."""

import uuid
from contextvars import ContextVar
from typing import Optional

# Set at the start of every HTTP request; read by log sinks and downstream code.
_request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def set_request_id(rid: str) -> None:
    _request_id_var.set(rid)


def get_request_id() -> Optional[str]:
    return _request_id_var.get()


def loguru_patcher(record: dict) -> None:
    """Inject request_id into every loguru log record's extra dict."""
    record["extra"]["request_id"] = _request_id_var.get() or "-"
