"""Structured log ring buffer — keeps the last N log entries for the /logs endpoint."""

import threading
from collections import deque
from typing import Any, Dict, List, Optional

_BUFFER_SIZE = 500


class LogBuffer:
    """Thread-safe ring buffer of structured log records."""

    def __init__(self, maxlen: int = _BUFFER_SIZE):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._buf.append(record)

    def recent(self, n: int = 100, level: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._buf)
        if level:
            lvl = level.upper()
            items = [r for r in items if r.get("level", "").upper() == lvl]
        return items[-n:]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


_buffer = LogBuffer()


def get_log_buffer() -> LogBuffer:
    return _buffer


def loguru_sink(message) -> None:
    """Loguru sink — serializes a log record into the ring buffer."""
    record = message.record
    _buffer.append({
        "time":       record["time"].isoformat(),
        "level":      record["level"].name,
        "message":    record["message"],
        "module":     record["module"],
        "function":   record["function"],
        "line":       record["line"],
        "request_id": record["extra"].get("request_id", "-"),
        "exception":  str(record["exception"]) if record["exception"] else None,
    })
