"""Shared circuit-breaker for I/O backends (ChromaDB, Neo4j, Ollama)."""

import asyncio
import time
from enum import Enum
from typing import Any, Awaitable, Callable, Optional, TypeVar
from loguru import logger

T = TypeVar("T")


class CBState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """
    Three-state circuit breaker: CLOSED → OPEN → HALF_OPEN → CLOSED.

    Transitions:
        CLOSED   → OPEN:      failure_threshold consecutive failures
        OPEN     → HALF_OPEN: recovery_secs elapsed since opening
        HALF_OPEN → CLOSED:   probe call succeeds
        HALF_OPEN → OPEN:     probe call fails (resets timer)
    """

    def __init__(self, name: str, failure_threshold: int = 5, recovery_secs: float = 60.0):
        self.name = name
        self._threshold = failure_threshold
        self._recovery = recovery_secs
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._state = CBState.CLOSED
        self._lock = asyncio.Lock()

    @property
    def state(self) -> str:
        return self._state.value

    async def record_success(self):
        async with self._lock:
            self._failures = 0
            self._state = CBState.CLOSED

    async def record_failure(self):
        async with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                if self._state != CBState.OPEN:
                    self._opened_at = time.monotonic()
                    logger.warning(
                        f"[cb:{self.name}] OPEN after {self._failures} consecutive failures"
                    )
                self._state = CBState.OPEN

    async def allow_request(self) -> bool:
        async with self._lock:
            if self._state == CBState.CLOSED:
                return True
            if self._state == CBState.OPEN:
                if time.monotonic() - (self._opened_at or 0) > self._recovery:
                    self._state = CBState.HALF_OPEN
                    logger.info(f"[cb:{self.name}] HALF-OPEN — probe allowed")
                    return True
                return False
            return True  # HALF_OPEN: allow the one probe through

    async def call(
        self,
        fn: Callable[..., Awaitable[T]],
        *args: Any,
        fallback: Any = None,
        max_retries: int = 2,
        **kwargs: Any,
    ) -> Any:
        """
        Execute async fn with retries and circuit-breaker protection.
        Returns fallback immediately if breaker is OPEN, or after all retries fail.
        Retries use exponential backoff capped at 8s.
        """
        if not await self.allow_request():
            logger.warning(f"[cb:{self.name}] OPEN — call skipped, returning fallback")
            return fallback

        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                result = await fn(*args, **kwargs)
                await self.record_success()
                return result
            except Exception as exc:
                last_exc = exc
                await self.record_failure()
                logger.warning(
                    f"[cb:{self.name}] attempt {attempt}/{max_retries} failed: {exc}"
                )
                if attempt < max_retries:
                    await asyncio.sleep(min(2 ** attempt, 8))

        logger.error(
            f"[cb:{self.name}] all {max_retries} attempts exhausted — returning fallback"
        )
        return fallback
