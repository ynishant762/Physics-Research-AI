"""Ollama LLM client — circuit breaker, exponential-backoff retries, response caching."""

import asyncio
import hashlib
import time
import httpx
import json
import os
from enum import Enum
from typing import AsyncIterator, Optional
from loguru import logger
from monitoring.telemetry import trace_llm

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "qwen2.5:latest")
REASONING_MODEL = os.getenv("REASONING_MODEL", "qwen2.5:latest")

# ── Persistent HTTP client — reuse TCP connections across calls ───────────────
# Created lazily on first use so the event loop is already running.
_http_client: Optional[httpx.AsyncClient] = None


def _get_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _http_client


# ── Circuit-breaker state ──────────────────────────────────────────────────────

class _CBState(str, Enum):
    CLOSED = "closed"      # normal
    OPEN = "open"          # blocking calls
    HALF_OPEN = "half_open"  # probe allowed


class _CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, recovery_secs: float = 60.0):
        self._threshold = failure_threshold
        self._recovery = recovery_secs
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._state = _CBState.CLOSED
        self._lock = asyncio.Lock()

    async def record_success(self):
        async with self._lock:
            self._failures = 0
            self._state = _CBState.CLOSED

    async def record_failure(self):
        async with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._state = _CBState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(f"[circuit-breaker] OPEN after {self._failures} failures")

    async def allow_request(self) -> bool:
        async with self._lock:
            if self._state == _CBState.CLOSED:
                return True
            if self._state == _CBState.OPEN:
                if time.monotonic() - (self._opened_at or 0) > self._recovery:
                    self._state = _CBState.HALF_OPEN
                    logger.info("[circuit-breaker] HALF-OPEN — probing Ollama")
                    return True
                return False
            return True  # HALF_OPEN: allow the probe


_cb = _CircuitBreaker()

# ── LRU/TTL cache (reuse CacheManager if available, else simple dict) ──────────

_llm_cache: dict = {}
_LLM_CACHE_TTL = 1800  # 30 min


def _cache_key(prompt: str, system: str, model: str, temperature: float) -> str:
    raw = f"{model}|{temperature}|{system}|{prompt}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> Optional[str]:
    entry = _llm_cache.get(key)
    if entry is None:
        return None
    value, expires_at = entry
    if time.monotonic() > expires_at:
        del _llm_cache[key]
        return None
    return value


def _cache_set(key: str, value: str):
    _llm_cache[key] = (value, time.monotonic() + _LLM_CACHE_TTL)
    # Evict oldest 10% when over 512 entries
    if len(_llm_cache) > 512:
        oldest = sorted(_llm_cache.keys(),
                        key=lambda k: _llm_cache[k][1])[:51]
        for k in oldest:
            del _llm_cache[k]


# ── Model resolution ──────────────────────────────────────────────────────────

def _resolve_model(model: Optional[str], task_type: Optional[str]) -> str:
    """
    Resolve which Ollama model to use.

    Priority: explicit model > task_type routing > PRIMARY_MODEL env-var.
    Router import is lazy to avoid circular-import issues at module load time.
    """
    if model is not None:
        return model
    if task_type is not None:
        try:
            from utils.model_router import get_router
            return get_router().route_task(task_type)
        except Exception:
            pass
    return PRIMARY_MODEL


# ── Public API ─────────────────────────────────────────────────────────────────

@trace_llm("ollama")
async def ollama_chat(
    prompt: str,
    system: str = "",
    model: str = None,
    task_type: str = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    stream: bool = False,
    use_cache: bool = True,
) -> str:
    """
    Call Ollama chat with circuit breaker, retries, and optional caching.

    Model selection (highest-priority first):
      1. explicit `model=` argument
      2. `task_type=` routed via ModelRouter  (e.g. task_type="hypothesis")
      3. PRIMARY_MODEL env-var
    """
    model = _resolve_model(model, task_type)

    if use_cache and temperature <= 0.5:
        key = _cache_key(prompt, system, model, temperature)
        cached = _cache_get(key)
        if cached is not None:
            logger.debug(f"[llm-cache] HIT model={model}")
            return cached

    if not await _cb.allow_request():
        logger.error("[circuit-breaker] Ollama is OPEN — returning error stub")
        return "[LLM Unavailable: circuit breaker open]"

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }

    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            client = _get_client()
            t_start = time.monotonic()
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            result = data["message"]["content"]
            latency_ms = (time.monotonic() - t_start) * 1000

            await _cb.record_success()

            # Record latency for routing intelligence (fire-and-forget; never raises)
            try:
                from utils.model_router import get_router
                await get_router().record_latency(model, latency_ms, task_type or "")
            except Exception:
                pass

            # Mirror latency into the Model Registry for capability-level stats
            try:
                from registry.model_registry import get_registry as _get_reg
                _get_reg().record_latency(model, latency_ms)
            except Exception:
                pass

            if use_cache and temperature <= 0.5:
                _cache_set(key, result)

            return result

        except Exception as e:
            await _cb.record_failure()
            logger.warning(f"[llm] Attempt {attempt}/{max_attempts} failed (model={model}): {e}")
            if attempt < max_attempts:
                backoff = min(2 ** attempt, 16)
                await asyncio.sleep(backoff)

    return f"[LLM Error: all {max_attempts} attempts failed]"


async def ollama_stream(
    prompt: str,
    system: str = "",
    model: str = None,
    task_type: str = None,
    temperature: float = 0.3,
) -> AsyncIterator[str]:
    """Stream tokens from Ollama (no caching — streaming is inherently stateful)."""
    model = _resolve_model(model, task_type)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature},
    }

    try:
        client = _get_client()
        async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as resp:
            async for line in resp.aiter_lines():
                if line:
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        logger.error(f"Ollama stream failed: {e}")
        yield f"[Stream Error: {e}]"


async def check_ollama_models() -> dict:
    """Check which models are available."""
    try:
        client = _get_client()
        resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
        data = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        return {
            "available": models,
            "primary_ready": any(PRIMARY_MODEL in m for m in models),
            "reasoning_ready": any(REASONING_MODEL in m for m in models),
            "circuit_breaker": _cb._state.value,
        }
    except Exception as e:
        return {"error": str(e), "available": [], "primary_ready": False,
                "reasoning_ready": False, "circuit_breaker": _cb._state.value}
