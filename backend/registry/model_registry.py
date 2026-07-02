"""
Model Registry — discovers all locally installed Ollama models and exposes a
capability-based routing API that complements the existing tier-based ModelRouter.

Discovery pipeline per model:
  GET /api/tags  →  list of model names
  POST /api/show →  parameter count, quantization, context length, family

Capability classification uses three layers (highest priority first):
  1. Structural type detection  (embedding model, vision model)
  2. Named family heuristics    (deepseek-r1 → REASONING, codellama → CODING …)
  3. Parameter-count heuristics (≤4B → fast extraction, 7-15B → teaching, 30B+ → reasoning)

Thread safety: all mutations happen inside an asyncio.Lock.  The public read
methods (get_model*, capability_map, status) are lock-free because Python's
GIL makes dict reads atomic enough for the latency-recording hot path.
"""

import asyncio
import os
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

import httpx
from loguru import logger

from registry.capability import ModelCapability, CAPABILITY_TO_TIER

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_MODEL   = os.getenv("PRIMARY_MODEL",   "qwen2.5:latest")

_LATENCY_WINDOW = 20   # rolling window per model

# ── Quantization → bytes-per-parameter ────────────────────────────────────────

_QUANT_BYTES: Dict[str, float] = {
    "F32":    4.00,
    "F16":    2.00,
    "BF16":   2.00,
    "Q8_0":   1.10,
    "Q6_K":   0.78,
    "Q5_K_M": 0.68,
    "Q5_K_S": 0.65,
    "Q5_0":   0.63,
    "Q4_K_M": 0.57,
    "Q4_K_S": 0.53,
    "Q4_0":   0.50,
    "Q3_K_M": 0.42,
    "Q3_K_S": 0.40,
    "Q2_K":   0.31,
    "IQ4_XS": 0.52,
    "IQ3_M":  0.40,
    "IQ2_M":  0.31,
}

# ── Model family sets ─────────────────────────────────────────────────────────

_VISION_FAMILIES = frozenset({
    "llava", "llava-phi3", "llava-llama3", "bakllava",
    "moondream", "cogvlm", "minicpm-v", "qwen-vl",
    "internvl", "deepseek-vl", "phi3-vision", "pixtral",
})

_EMBEDDING_FAMILIES = frozenset({
    "nomic-embed", "nomic-embed-text",
    "mxbai-embed", "mxbai-embed-large",
    "bge-m3", "bge-large", "bge-base", "bge-small",
    "all-minilm", "all-mpnet",
    "e5-mistral", "gte-qwen2",
    "snowflake-arctic-embed", "paraphrase-multilingual",
})

_MATH_FAMILIES = frozenset({
    "mathstral", "deepseek-math", "qwen2.5-math",
    "metamath", "wizard-math", "numina-math",
})

_CODING_FAMILIES = frozenset({
    "codellama", "deepseek-coder", "deepseek-coder-v2",
    "starcoder", "starcoder2",
    "phind-codellama", "magicoder", "codegemma",
    "wizardcoder", "stable-code", "qwen2.5-coder",
    "granite-code", "codestral",
})

_REASONING_KEYWORDS = (":r1", "-r1", ":r2", "-r2", "deepseek-r", "qwq",
                        "sky-t1", "marco-o1", "thinking", "reasoning")

# ── Regex helpers ─────────────────────────────────────────────────────────────

_SIZE_RE  = re.compile(r"[:\-.](\d+(?:\.\d+)?)b(?!\w)", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"[:\-]?(f32|f16|bf16|q8_0|q6_k|q5_k_m|q5_k_s|q5_0|q4_k_m|q4_k_s|q4_0|"
    r"q3_k_m|q3_k_s|q2_k|iq4_xs|iq3_m|iq2_m)(?:[:\-]|$)",
    re.IGNORECASE,
)


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class BenchmarkEntry:
    timestamp:   str
    benchmark:   str
    score:       float
    latency_ms:  float
    task_type:   str = ""


@dataclass
class ModelMetadata:
    name:               str
    provider:           str
    family:             str
    capabilities:       List[ModelCapability]
    parameter_count_b:  Optional[float]
    quantization:       Optional[str]
    context_length:     Optional[int]
    ram_required_gb:    Optional[float]
    gpu_required_gb:    Optional[float]
    avg_latency_ms:     float
    avg_tokens_per_sec: float
    benchmark_history:  List[BenchmarkEntry]
    health_status:      str    # healthy | degraded | unavailable | unknown
    last_checked:       Optional[str]
    size_label:         Optional[str]
    is_embedding_model: bool
    is_vision_model:    bool

    # Rolling stats — excluded from repr / equality
    _latency_q: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_LATENCY_WINDOW),
        repr=False, compare=False,
    )
    _tps_q: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_LATENCY_WINDOW),
        repr=False, compare=False,
    )

    def record(self, latency_ms: float, tokens_per_sec: float = 0.0) -> None:
        """Update running averages after a completed inference call."""
        self._latency_q.append(latency_ms)
        if tokens_per_sec > 0:
            self._tps_q.append(tokens_per_sec)
        self.avg_latency_ms = sum(self._latency_q) / len(self._latency_q)
        if self._tps_q:
            self.avg_tokens_per_sec = sum(self._tps_q) / len(self._tps_q)

    def add_benchmark(self, entry: BenchmarkEntry) -> None:
        self.benchmark_history.append(entry)

    def latency_stats(self) -> Dict[str, float]:
        if not self._latency_q:
            return {"samples": 0, "mean_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
        sl = sorted(self._latency_q)
        n  = len(sl)
        return {
            "samples": n,
            "mean_ms": round(sum(sl) / n, 1),
            "p95_ms":  round(sl[min(int(0.95 * n), n - 1)], 1),
            "min_ms":  round(sl[0], 1),
            "max_ms":  round(sl[-1], 1),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name":               self.name,
            "provider":           self.provider,
            "family":             self.family,
            "capabilities":       [c.value for c in self.capabilities],
            "parameter_count_b":  self.parameter_count_b,
            "quantization":       self.quantization,
            "context_length":     self.context_length,
            "ram_required_gb":    self.ram_required_gb,
            "gpu_required_gb":    self.gpu_required_gb,
            "avg_latency_ms":     round(self.avg_latency_ms, 1),
            "avg_tokens_per_sec": round(self.avg_tokens_per_sec, 1),
            "latency_stats":      self.latency_stats(),
            "health_status":      self.health_status,
            "last_checked":       self.last_checked,
            "size_label":         self.size_label,
            "is_embedding_model": self.is_embedding_model,
            "is_vision_model":    self.is_vision_model,
            "benchmark_count":    len(self.benchmark_history),
            "benchmark_history":  [
                {
                    "timestamp":  b.timestamp,
                    "benchmark":  b.benchmark,
                    "score":      b.score,
                    "latency_ms": b.latency_ms,
                    "task_type":  b.task_type,
                }
                for b in self.benchmark_history[-10:]
            ],
        }


# ── Heuristic helpers (module-level so they're unit-testable) ─────────────────

def _normalize(name: str) -> str:
    return name.lower().split(":")[0]


def _extract_param_count(name: str, details: Dict) -> Optional[float]:
    """Extract parameter count (billions) from Ollama /api/show data or model name."""
    raw = details.get("model_info", {}).get("general.parameter_count")
    if raw:
        try:
            return float(raw) / 1e9
        except (TypeError, ValueError):
            pass

    size_str = details.get("details", {}).get("parameter_size", "")
    if size_str:
        m = re.match(r"([\d.]+)[Bb]", size_str.strip())
        if m:
            return float(m.group(1))

    m = _SIZE_RE.search(name)
    if m:
        return float(m.group(1))

    return None


def _extract_quantization(name: str, details: Dict) -> Optional[str]:
    """Extract quantization level from /api/show or model name."""
    q = details.get("details", {}).get("quantization_level", "")
    if q:
        return q.upper()
    m = _QUANT_RE.search(name)
    if m:
        return m.group(1).upper()
    return None


def _extract_context_length(details: Dict) -> Optional[int]:
    """Extract context window size from model_info."""
    info = details.get("model_info", {})
    for key in (
        "llama.context_length",
        "qwen2.context_length",
        "phi3.context_length",
        "mistral.context_length",
        "gemma.context_length",
        "context_length",
    ):
        v = info.get(key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return None


def _estimate_ram(param_count_b: Optional[float], quantization: Optional[str]) -> Optional[float]:
    """Estimate VRAM/RAM requirement in GB (includes ~10% runtime overhead)."""
    if param_count_b is None:
        return None
    q = (quantization or "Q4_K_M").upper()
    bpp = _QUANT_BYTES.get(q, _QUANT_BYTES["Q4_K_M"])
    return round(param_count_b * 1e9 * bpp / 1e9 * 1.10, 2)


def _extract_family(name: str, details: Dict) -> str:
    info = details.get("details", {})
    fam  = info.get("family") or (info.get("families") or [None])[0]
    if fam:
        return str(fam).lower()
    return _normalize(name)


def _extract_provider(name: str, family: str) -> str:
    n = name.lower()
    if "llama" in n or "meta" in n:          return "Meta"
    if "mistral" in n or "mixtral" in n:     return "Mistral AI"
    if "qwen" in n or "alibaba" in n:        return "Alibaba"
    if "phi" in n:                           return "Microsoft"
    if "gemma" in n:                         return "Google"
    if "deepseek" in n:                      return "DeepSeek"
    if "command" in n:                       return "Cohere"
    if "yi" in n:                            return "01.AI"
    if "solar" in n:                         return "Upstage"
    if "falcon" in n:                        return "TII"
    if "nomic" in n:                         return "Nomic AI"
    if "mxbai" in n:                         return "Mixedbread"
    if "bge" in n or "baai" in n:            return "BAAI"
    if "starcoder" in n or "bigcode" in n:   return "BigCode"
    if "granite" in n:                       return "IBM"
    if "codestral" in n:                     return "Mistral AI"
    return "Community"


def _detect_vision(name: str, details: Dict) -> bool:
    n        = name.lower()
    families = details.get("details", {}).get("families") or []
    if any(f in n for f in _VISION_FAMILIES):
        return True
    if any(kw in n for kw in ("vision", "llava", "-vl", "_vl")):
        return True
    if any("vision" in str(f).lower() for f in families):
        return True
    return False


def _detect_embedding(name: str, details: Dict) -> bool:
    n = name.lower()
    if any(n.startswith(f) or f in n for f in _EMBEDDING_FAMILIES):
        return True
    if "embed" in n:
        return True
    return False


def _classify_capabilities(
    name:            str,
    family:          str,
    param_count_b:   Optional[float],
    is_vision:       bool,
    is_embedding:    bool,
) -> List[ModelCapability]:
    """
    Return an ordered list of ModelCapability values for a model.

    The order matters: the first element indicates the model's primary strength
    and is used to break ties when multiple models cover the same capability.
    """
    n  = name.lower()
    pb = param_count_b or 0.0

    if is_embedding:
        return [ModelCapability.EMBEDDING]

    if is_vision:
        caps = [ModelCapability.VISION]
        if pb >= 7:
            caps += [ModelCapability.EXTRACTION, ModelCapability.TEACHING]
        return caps

    if any(kw in n for kw in _REASONING_KEYWORDS):
        return [
            ModelCapability.REASONING,
            ModelCapability.PLANNING,
            ModelCapability.VERIFICATION,
            ModelCapability.MATHEMATICS,
        ]

    base = family.lower()
    if any(base.startswith(f) for f in _MATH_FAMILIES) or "math" in n:
        return [ModelCapability.MATHEMATICS, ModelCapability.REASONING, ModelCapability.EXTRACTION]

    if any(base.startswith(f) for f in _CODING_FAMILIES) or "coder" in n or "code" in base:
        return [ModelCapability.CODING, ModelCapability.EXTRACTION, ModelCapability.SUMMARIZATION]

    # General-purpose — capability breadth scales with parameter count
    if pb <= 4:
        return [ModelCapability.EXTRACTION, ModelCapability.SUMMARIZATION]
    if pb <= 15:
        return [
            ModelCapability.EXTRACTION,
            ModelCapability.TEACHING,
            ModelCapability.SUMMARIZATION,
            ModelCapability.VERIFICATION,
        ]
    if pb <= 40:
        return [
            ModelCapability.REASONING,
            ModelCapability.PLANNING,
            ModelCapability.TEACHING,
            ModelCapability.EXTRACTION,
            ModelCapability.SUMMARIZATION,
            ModelCapability.VERIFICATION,
            ModelCapability.MATHEMATICS,
        ]
    # Very large (70B+)
    return [c for c in ModelCapability
            if c not in (ModelCapability.EMBEDDING, ModelCapability.VISION, ModelCapability.RERANKING)]


# ── ModelRegistry ─────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    Central registry of all locally-installed Ollama models.

    Key guarantees:
    - initialize() is idempotent and safe to call on every startup.
    - refresh() preserves existing latency/benchmark data.
    - get_model_for_capability() is synchronous and safe to call on every request.
    - record_latency() is synchronous; never raises.
    """

    def __init__(self):
        self._models:          Dict[str, ModelMetadata] = {}
        self._capability_map:  Dict[ModelCapability, str] = {}
        self._initialized:     bool = False
        self._lock:            asyncio.Lock = asyncio.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        async with self._lock:
            await self._discover_all(preserve_stats=False)
            self._rebuild_capability_map()
            self._initialized = True
        logger.info(
            f"[registry] Ready — {len(self._models)} model(s), "
            f"{len(self._capability_map)} capability mapping(s)"
        )

    async def refresh(self) -> None:
        """Re-probe Ollama; preserves existing latency and benchmark data."""
        async with self._lock:
            await self._discover_all(preserve_stats=True)
            self._rebuild_capability_map()
        logger.info(f"[registry] Refreshed — {len(self._models)} model(s)")

    # ── Discovery ─────────────────────────────────────────────────────────────

    async def _discover_all(self, preserve_stats: bool = False) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
                resp.raise_for_status()
                raw = resp.json().get("models", [])
        except Exception as exc:
            logger.warning(f"[registry] Ollama unreachable ({exc}) — keeping existing state")
            if not self._models:
                self._models[PRIMARY_MODEL] = self._make_fallback(PRIMARY_MODEL)
            return

        names     = [m["name"] for m in raw]
        old_state = dict(self._models) if preserve_stats else {}
        self._models = {}

        sem = asyncio.Semaphore(3)

        async def _fetch(name: str) -> None:
            async with sem:
                details = await self._get_details(name)
                meta    = self._build_metadata(name, details)
                if preserve_stats and name in old_state:
                    old = old_state[name]
                    meta._latency_q        = old._latency_q
                    meta._tps_q            = old._tps_q
                    meta.avg_latency_ms    = old.avg_latency_ms
                    meta.avg_tokens_per_sec = old.avg_tokens_per_sec
                    meta.benchmark_history = old.benchmark_history
                    meta.health_status     = old.health_status
                self._models[name] = meta

        await asyncio.gather(*[_fetch(n) for n in names])
        logger.info(f"[registry] Discovered: {names}")

    async def _get_details(self, name: str) -> Dict:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{OLLAMA_BASE_URL}/api/show",
                    json={"name": name},
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            logger.debug(f"[registry] /api/show failed for {name!r}: {exc}")
            return {}

    def _build_metadata(self, name: str, details: Dict) -> ModelMetadata:
        is_vision    = _detect_vision(name, details)
        is_embedding = _detect_embedding(name, details)
        family       = _extract_family(name, details)
        provider     = _extract_provider(name, family)
        param_count  = _extract_param_count(name, details)
        quantization = _extract_quantization(name, details)
        context_len  = _extract_context_length(details)
        ram_gb       = _estimate_ram(param_count, quantization)
        capabilities = _classify_capabilities(name, family, param_count, is_vision, is_embedding)
        size_label   = (
            details.get("details", {}).get("parameter_size")
            or (f"{param_count:.1f}B" if param_count else None)
        )
        return ModelMetadata(
            name=name, provider=provider, family=family,
            capabilities=capabilities,
            parameter_count_b=param_count, quantization=quantization,
            context_length=context_len,
            ram_required_gb=ram_gb, gpu_required_gb=ram_gb,
            avg_latency_ms=0.0, avg_tokens_per_sec=0.0,
            benchmark_history=[],
            health_status="unknown", last_checked=None,
            size_label=size_label,
            is_embedding_model=is_embedding, is_vision_model=is_vision,
        )

    def _make_fallback(self, name: str) -> ModelMetadata:
        return ModelMetadata(
            name=name, provider="Unknown", family=name.split(":")[0],
            capabilities=[ModelCapability.REASONING, ModelCapability.EXTRACTION],
            parameter_count_b=None, quantization=None, context_length=None,
            ram_required_gb=None, gpu_required_gb=None,
            avg_latency_ms=0.0, avg_tokens_per_sec=0.0,
            benchmark_history=[], health_status="unknown",
            last_checked=None, size_label=None,
            is_embedding_model=False, is_vision_model=False,
        )

    # ── Capability map ────────────────────────────────────────────────────────

    def _rebuild_capability_map(self) -> None:
        """
        Assign the best available model to each capability.

        Scoring (ascending = better):
          1. Position of the capability in the model's capabilities list
             (lower index = more specialised for that capability)
          2. Parameter count descending (larger model preferred on ties)
        """
        self._capability_map = {}
        for cap in ModelCapability:
            candidates = [
                (name, meta.capabilities.index(cap), -(meta.parameter_count_b or 0))
                for name, meta in self._models.items()
                if cap in meta.capabilities
            ]
            if candidates:
                candidates.sort(key=lambda x: (x[1], x[2]))
                self._capability_map[cap] = candidates[0][0]

    # ── Public API ────────────────────────────────────────────────────────────

    def get_model_for_capability(
        self,
        capability: ModelCapability,
        fallback: Optional[str] = None,
    ) -> str:
        return self._capability_map.get(capability) or fallback or PRIMARY_MODEL

    def get_models_for_capabilities(
        self,
        capabilities: List[ModelCapability],
    ) -> Dict[ModelCapability, str]:
        return {cap: self.get_model_for_capability(cap) for cap in capabilities}

    def get_all_models(self) -> List[ModelMetadata]:
        return list(self._models.values())

    def get_healthy_models(self) -> List[ModelMetadata]:
        return [m for m in self._models.values() if m.health_status != "unavailable"]

    def get_model(self, name: str) -> Optional[ModelMetadata]:
        return self._models.get(name)

    def record_latency(
        self,
        model: str,
        latency_ms: float,
        tokens_per_sec: float = 0.0,
    ) -> None:
        """Synchronous hot-path update — never raises."""
        try:
            meta = self._models.get(model)
            if meta:
                meta.record(latency_ms, tokens_per_sec)
        except Exception:
            pass

    def record_health(self, model: str, healthy: bool) -> None:
        meta = self._models.get(model)
        if meta:
            meta.health_status = "healthy" if healthy else "degraded"
            meta.last_checked  = datetime.now(timezone.utc).isoformat()

    def add_benchmark(self, model: str, entry: BenchmarkEntry) -> None:
        meta = self._models.get(model)
        if meta:
            meta.add_benchmark(entry)

    def capability_map(self) -> Dict[str, str]:
        return {k.value: v for k, v in self._capability_map.items()}

    def status(self) -> Dict[str, Any]:
        health_counts: Dict[str, int] = {}
        for m in self._models.values():
            health_counts[m.health_status] = health_counts.get(m.health_status, 0) + 1
        return {
            "initialized":            self._initialized,
            "total_models":           len(self._models),
            "models_by_health":       health_counts,
            "capabilities_covered":   [c.value for c in self._capability_map],
            "uncovered_capabilities": [
                c.value for c in ModelCapability if c not in self._capability_map
            ],
            "capability_map":         self.capability_map(),
        }


# ── Singleton ─────────────────────────────────────────────────────────────────

_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
