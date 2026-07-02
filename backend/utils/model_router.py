"""Intelligent model router — selects Ollama models by task complexity.

At startup, available Ollama models are probed and classified into three tiers:

  FAST      (<2 s target)  — JSON extraction, scoring, classification
  BALANCED  (<15 s target) — Analysis, review, gap discovery
  DEEP      (<60 s target) — Hypothesis generation, report writing, synthesis

Each tier is assigned its best available model.  Empty tiers fall back to the
nearest populated tier (FAST→BALANCED→DEEP).  If Ollama is unreachable, env-var
defaults (PRIMARY_MODEL / REASONING_MODEL) are used for all tiers.

Usage:
    from utils.model_router import get_router
    model = get_router().route_task("hypothesis")  # → DEEP tier model

The router is wired into ollama_chat/ollama_stream via the task_type= parameter
so agents never hard-code model names.
"""

import os
import re
from collections import deque
from enum import Enum
from typing import Deque, Dict, List, Optional

import httpx
from loguru import logger

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "qwen2.5:latest")
REASONING_MODEL = os.getenv("REASONING_MODEL", "qwen2.5:latest")

_LATENCY_WINDOW = 20  # rolling window size per model

_TIER_TARGETS_MS = {
    "fast":     2_000,
    "balanced": 15_000,
    "deep":     60_000,
}

# ── Task type → tier mapping ───────────────────────────────────────────────────

TASK_TIERS: Dict[str, str] = {
    # FAST — simple instruction following, no domain reasoning
    "relevance_scoring": "fast",
    "classification":    "fast",
    "formatting":        "fast",
    "json_parsing":      "fast",
    # BALANCED — structured analysis, moderate reasoning
    "extraction":        "balanced",
    "review":            "balanced",
    "gap_discovery":     "balanced",
    "structural_check":  "balanced",
    # DEEP — creative synthesis, multi-step reasoning, long outputs
    "hypothesis":        "deep",
    "contradiction":     "deep",
    "synthesis":         "deep",
    "report_writing":    "deep",
    "reasoning":         "deep",
}


class TaskComplexity(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


# ── Model tier classification ──────────────────────────────────────────────────

_SIZE_RE = re.compile(r"[:\-.](\d+(?:\.\d+)?)b(?!\w)")


def _classify_model(name: str) -> str:
    """
    Classify an Ollama model name into a tier.

    Checks in priority order:
      1. Reasoning-optimised families (always DEEP, any parameter count)
      2. Explicit parameter count extracted via boundary-aware regex
      3. Model family name heuristics
    """
    n = name.lower()

    # Reasoning-optimised variants are DEEP regardless of size
    if any(t in n for t in (":r1", "-r1", ":r2", "-r2", "reasoning", "thinking", "deepseek-r")):
        return "deep"

    # Extract parameter count (boundary-aware: must follow : - or .)
    m = _SIZE_RE.search(n)
    if m:
        size = float(m.group(1))
        if size <= 4:
            return "fast"
        if size <= 15:
            return "balanced"
        return "deep"

    # No size tag — fall back to family heuristics
    if any(t in n for t in ("phi", "mini", "tiny", "small", "gemma2:2")):
        return "fast"
    if "llama3.2" in n:
        return "fast"   # llama3.2 ships as 1b/3b
    if any(t in n for t in ("deepseek", "mistral", "llama", "qwen", "gemma")):
        return "balanced"

    return "balanced"  # safe default


class ModelRouter:
    """
    Routes LLM tasks to the best available Ollama model for the complexity level.

    `route_task()` is synchronous and reads from a pre-computed map — safe to
    call on every request.  `initialize()` is async and called once at startup.
    """

    def __init__(self):
        # Defaults before initialize() runs
        self._tier_models: Dict[str, str] = {
            "fast":     PRIMARY_MODEL,
            "balanced": PRIMARY_MODEL,
            "deep":     REASONING_MODEL,
        }
        self._available_models: List[str] = []
        self._latencies: Dict[str, Deque[float]] = {}
        self._initialized = False

    async def initialize(self):
        """Probe Ollama for available models and assign the best model per tier."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
                resp.raise_for_status()
                models: List[str] = [m["name"] for m in resp.json().get("models", [])]
        except Exception as e:
            logger.warning(f"[router] Ollama probe failed ({e}) — using env-var defaults")
            self._initialized = True
            return

        self._available_models = models
        logger.info(f"[router] {len(models)} model(s) available: {models}")

        by_tier: Dict[str, List[str]] = {"fast": [], "balanced": [], "deep": []}
        for model in models:
            by_tier[_classify_model(model)].append(model)

        def _pick(candidates: List[str], preferred: str) -> Optional[str]:
            """Prefer the env-var model if it matches one of the candidates."""
            if not candidates:
                return None
            for c in candidates:
                if preferred in c:
                    return c
            return candidates[0]

        deep_pick = _pick(by_tier["deep"], REASONING_MODEL)
        bal_pick = _pick(by_tier["balanced"], PRIMARY_MODEL)
        fast_pick = _pick(by_tier["fast"], PRIMARY_MODEL)

        # Fill empty tiers by cascading
        self._tier_models = {
            "fast":     fast_pick or bal_pick or deep_pick or PRIMARY_MODEL,
            "balanced": bal_pick or fast_pick or deep_pick or PRIMARY_MODEL,
            "deep":     deep_pick or bal_pick or fast_pick or REASONING_MODEL,
        }

        for tier, model in self._tier_models.items():
            logger.info(f"[router]   {tier:8s} → {model}")

        self._initialized = True

    def route_task(self, task_type: str) -> str:
        """Return the model name for a named task type (e.g. 'hypothesis')."""
        tier = TASK_TIERS.get(task_type, "balanced")
        model = self._tier_models.get(tier, PRIMARY_MODEL)
        logger.debug(f"[router] task={task_type!r} → tier={tier} → model={model}")
        return model

    def route(self, complexity: TaskComplexity) -> str:
        """Return the model name for a TaskComplexity enum value."""
        return self._tier_models.get(complexity.value, PRIMARY_MODEL)

    async def record_latency(self, model: str, latency_ms: float, task_type: str = ""):
        """Record a latency sample; warn if it exceeds the tier's target."""
        q = self._latencies.setdefault(model, deque(maxlen=_LATENCY_WINDOW))
        q.append(latency_ms)

        model_tier = next(
            (t for t, m in self._tier_models.items() if m == model),
            "balanced",
        )
        target_ms = _TIER_TARGETS_MS.get(model_tier, 60_000)
        if latency_ms > target_ms:
            logger.warning(
                f"[router] {model} took {latency_ms:.0f} ms for task={task_type!r} "
                f"(tier target: {target_ms} ms)"
            )

    def status(self) -> Dict:
        """Return a status dict suitable for /api/health."""
        latency_stats: Dict[str, Dict] = {}
        for model, samples in self._latencies.items():
            if samples:
                sl = sorted(samples)
                n = len(sl)
                latency_stats[model] = {
                    "samples": n,
                    "mean_ms": round(sum(sl) / n),
                    "p95_ms": round(sl[min(int(0.95 * n), n - 1)]),
                }
        return {
            "initialized": self._initialized,
            "available_models": self._available_models,
            "tier_assignments": dict(self._tier_models),
            "latency_stats": latency_stats,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────

_router: Optional[ModelRouter] = None


def get_router() -> ModelRouter:
    """Return (creating if needed) the module-level ModelRouter singleton."""
    global _router
    if _router is None:
        _router = ModelRouter()
    return _router
