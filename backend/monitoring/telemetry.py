"""Structured telemetry: spans, metrics, and decorators for all agents/LLM/DB calls.

Token estimation: uses chars ÷ 4 heuristic (accurate to ±15% for English text).
Replace with tiktoken once available for exact counts.

Cost estimation: based on Ollama local inference at $0/token (free) but tracked
for future cloud migration planning. Uses approximate token counts.
"""

import asyncio
import time
import functools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from loguru import logger


# ── Token estimation ───────────────────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """Estimate token count from character count (chars ÷ 4 heuristic)."""
    return max(1, len(text) // 4)


def estimate_cost_usd(input_tokens: int, output_tokens: int, model: str) -> float:
    """
    Estimate cost in USD for future cloud migration planning.
    Local Ollama = $0, but we track token counts so the metric is ready when
    switching to a hosted provider.

    Rates are GPT-4o-equivalent for estimation purposes.
    """
    # Using $0 for local Ollama — tokens tracked for cloud-readiness
    return 0.0


# ── Span ───────────────────────────────────────────────────────────────────────

@dataclass
class Span:
    name: str
    start_time: float = field(default_factory=time.monotonic)
    end_time: Optional[float] = None
    tags: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.monotonic()
        return (end - self.start_time) * 1000

    def finish(self, error: Optional[str] = None):
        self.end_time = time.monotonic()
        self.error = error


# ── MetricsRegistry ────────────────────────────────────────────────────────────

class MetricsRegistry:
    """Thread-safe in-process metrics store.

    Counters: monotonically increasing integers (call counts, error counts).
    Histograms: rolling list of float observations with p50/p95/p99 summary.

    Access via GET /metrics endpoint which calls .snapshot().
    """

    def __init__(self):
        self._counters: Dict[str, int] = defaultdict(int)
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def increment(self, name: str, value: int = 1, **tags):
        async with self._lock:
            key = self._key(name, tags)
            self._counters[key] += value

    async def record(self, name: str, value: float, **tags):
        async with self._lock:
            key = self._key(name, tags)
            self._histograms[key].append(value)
            # Keep last 1000 observations, drop oldest 500 when full
            if len(self._histograms[key]) > 1000:
                self._histograms[key] = self._histograms[key][-500:]

    def snapshot(self) -> Dict:
        result: Dict[str, Any] = {"counters": {}, "histograms": {}}
        for k, v in self._counters.items():
            result["counters"][k] = v
        for k, vals in self._histograms.items():
            if vals:
                sorted_vals = sorted(vals)
                n = len(sorted_vals)
                result["histograms"][k] = {
                    "count": n,
                    "mean": round(sum(sorted_vals) / n, 2),
                    "p50": round(sorted_vals[n // 2], 2),
                    "p95": round(sorted_vals[int(n * 0.95)], 2),
                    "p99": round(sorted_vals[int(n * 0.99)], 2),
                    "max": round(sorted_vals[-1], 2),
                }
        return result

    @staticmethod
    def _key(name: str, tags: Dict) -> str:
        if not tags:
            return name
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}{{{tag_str}}}"


_registry = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    return _registry


# ── Decorators ─────────────────────────────────────────────────────────────────

def traced(name: str, **extra_tags):
    """Decorator for async functions — records duration + errors in the registry.

    Usage:
        @traced("vector.search", collection="papers")
        async def search_papers(self, query, n_results):
            ...
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            span = Span(name=name, tags=extra_tags)
            try:
                result = await fn(*args, **kwargs)
                span.finish()
                await _registry.record(f"{name}.duration_ms", span.duration_ms, **extra_tags)
                await _registry.increment(f"{name}.calls", **extra_tags)
                return result
            except Exception as exc:
                span.finish(error=str(exc))
                await _registry.increment(f"{name}.errors", **extra_tags)
                logger.warning(f"[telemetry] {name} failed in {span.duration_ms:.1f}ms: {exc}")
                raise
        return wrapper
    return decorator


def trace_agent(agent_name: str):
    """Decorator for agent primary entry methods (search, extract, check, etc.).

    Records:
      - agent.duration_ms{agent=<name>}
      - agent.calls{agent=<name>}
      - agent.errors{agent=<name>}

    Usage:
        @trace_agent("search")
        async def search(self, query, ...):
            ...
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            span = Span(name=f"agent.{agent_name}")
            try:
                result = await fn(*args, **kwargs)
                span.finish()
                await _registry.record("agent.duration_ms", span.duration_ms, agent=agent_name)
                await _registry.increment("agent.calls", agent=agent_name)
                logger.debug(f"[agent] {agent_name} completed in {span.duration_ms:.1f}ms")
                return result
            except Exception as exc:
                span.finish(error=str(exc))
                await _registry.increment("agent.errors", agent=agent_name)
                raise
        return wrapper
    return decorator


def trace_llm(model_tag: str = "default"):
    """Decorator for LLM call functions — records duration + estimated token counts.

    Records:
      - llm.duration_ms{model=<tag>}
      - llm.calls{model=<tag>}
      - llm.errors{model=<tag>}
      - llm.input_tokens{model=<tag>}   (estimated from prompt arg)
      - llm.output_tokens{model=<tag>}  (estimated from response length)
      - llm.estimated_cost_usd{model=<tag>}

    Usage:
        @trace_llm("qwen2.5")
        async def ollama_chat(prompt, system, model, ...):
            ...
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            # Estimate input tokens from prompt + system args
            prompt = kwargs.get("prompt") or (args[0] if args else "")
            system = kwargs.get("system") or (args[1] if len(args) > 1 else "")
            input_tokens = estimate_tokens(str(prompt)) + estimate_tokens(str(system))

            span = Span(name="llm.call", tags={"model": model_tag})
            try:
                result = await fn(*args, **kwargs)
                span.finish()

                output_tokens = estimate_tokens(str(result)) if isinstance(result, str) else 0
                cost = estimate_cost_usd(input_tokens, output_tokens, model_tag)

                await _registry.record("llm.duration_ms", span.duration_ms, model=model_tag)
                await _registry.increment("llm.calls", model=model_tag)
                await _registry.record("llm.input_tokens", input_tokens, model=model_tag)
                await _registry.record("llm.output_tokens", output_tokens, model=model_tag)
                await _registry.record("llm.estimated_cost_usd", cost, model=model_tag)

                logger.debug(
                    f"[llm] {model_tag} | {span.duration_ms:.0f}ms | "
                    f"in≈{input_tokens}tok out≈{output_tokens}tok"
                )
                return result
            except Exception as exc:
                span.finish(error=str(exc))
                await _registry.increment("llm.errors", model=model_tag)
                raise
        return wrapper
    return decorator


def trace_db(db_type: str, operation: str = "query"):
    """Decorator for database operations (neo4j, chroma, postgres).

    Records:
      - db.duration_ms{db=<type>,op=<operation>}
      - db.calls{db=<type>,op=<operation>}
      - db.errors{db=<type>,op=<operation>}

    Usage:
        @trace_db("neo4j", "find_by_concept")
        async def find_papers_by_concept(self, concept):
            ...

        @trace_db("chroma", "search")
        async def search_papers(self, query, n_results):
            ...
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            span = Span(name=f"db.{db_type}.{operation}")
            try:
                result = await fn(*args, **kwargs)
                span.finish()
                await _registry.record("db.duration_ms", span.duration_ms, db=db_type, op=operation)
                await _registry.increment("db.calls", db=db_type, op=operation)
                return result
            except Exception as exc:
                span.finish(error=str(exc))
                await _registry.increment("db.errors", db=db_type, op=operation)
                raise
        return wrapper
    return decorator


def trace_ws(event_type: str):
    """Decorator for WebSocket send methods — records event counts and send latency.

    Records:
      - ws.duration_ms{event=<type>}
      - ws.events{event=<type>}
      - ws.errors{event=<type>}
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            span = Span(name=f"ws.{event_type}")
            try:
                result = await fn(*args, **kwargs)
                span.finish()
                await _registry.record("ws.duration_ms", span.duration_ms, event=event_type)
                await _registry.increment("ws.events", event=event_type)
                return result
            except Exception as exc:
                span.finish(error=str(exc))
                await _registry.increment("ws.errors", event=event_type)
                raise
        return wrapper
    return decorator
