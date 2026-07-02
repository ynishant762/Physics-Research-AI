"""Unit and API tests for the Model Registry — no Ollama or database required."""

import pytest
from collections import deque
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from registry.capability import (
    ModelCapability,
    TASK_TYPE_TO_CAPABILITY,
    CAPABILITY_TO_TIER,
)
from registry.model_registry import (
    BenchmarkEntry,
    ModelMetadata,
    ModelRegistry,
    _classify_capabilities,
    _detect_embedding,
    _detect_vision,
    _estimate_ram,
    _extract_context_length,
    _extract_family,
    _extract_param_count,
    _extract_provider,
    _extract_quantization,
    get_registry,
)
from api.registry import router as registry_router


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_meta(
    name: str = "test:7b",
    capabilities=None,
    param_count: float = 7.0,
    is_embedding: bool = False,
    is_vision: bool = False,
    health: str = "healthy",
) -> ModelMetadata:
    return ModelMetadata(
        name=name,
        provider="Test",
        family=name.split(":")[0],
        capabilities=capabilities or [ModelCapability.EXTRACTION, ModelCapability.TEACHING],
        parameter_count_b=param_count,
        quantization="Q4_K_M",
        context_length=4096,
        ram_required_gb=4.4,
        gpu_required_gb=4.4,
        avg_latency_ms=0.0,
        avg_tokens_per_sec=0.0,
        benchmark_history=[],
        health_status=health,
        last_checked=None,
        size_label=f"{param_count:.0f}B",
        is_embedding_model=is_embedding,
        is_vision_model=is_vision,
    )


def _populated_registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg._models = {
        "qwen2.5:7b": _make_meta(
            "qwen2.5:7b",
            capabilities=[
                ModelCapability.EXTRACTION,
                ModelCapability.TEACHING,
                ModelCapability.SUMMARIZATION,
                ModelCapability.VERIFICATION,
            ],
            param_count=7.0,
        ),
        "qwen2.5:32b": _make_meta(
            "qwen2.5:32b",
            capabilities=[
                ModelCapability.REASONING,
                ModelCapability.PLANNING,
                ModelCapability.TEACHING,
                ModelCapability.EXTRACTION,
                ModelCapability.SUMMARIZATION,
                ModelCapability.VERIFICATION,
                ModelCapability.MATHEMATICS,
            ],
            param_count=32.0,
        ),
        "nomic-embed-text:latest": _make_meta(
            "nomic-embed-text:latest",
            capabilities=[ModelCapability.EMBEDDING],
            param_count=0.137,
            is_embedding=True,
        ),
        "llava:13b": _make_meta(
            "llava:13b",
            capabilities=[ModelCapability.VISION, ModelCapability.EXTRACTION],
            param_count=13.0,
            is_vision=True,
        ),
    }
    reg._initialized = True
    reg._rebuild_capability_map()
    return reg


@pytest.fixture
def reg() -> ModelRegistry:
    return _populated_registry()


@pytest.fixture
def api_client(reg):
    app = FastAPI()
    app.include_router(registry_router, prefix="/api/registry")
    client = TestClient(app)
    with patch("api.registry.get_registry", return_value=reg):
        yield client


# ── ModelCapability enum ───────────────────────────────────────────────────────

class TestModelCapabilityEnum:

    def test_all_eleven_capabilities_exist(self):
        expected = {
            "reasoning", "coding", "teaching", "extraction",
            "summarization", "planning", "vision", "mathematics",
            "reranking", "embedding", "verification",
        }
        assert {c.value for c in ModelCapability} == expected

    def test_capability_values_are_strings(self):
        for cap in ModelCapability:
            assert isinstance(cap.value, str)

    def test_task_type_bridge_covers_all_existing_task_types(self):
        required = {
            "hypothesis", "contradiction", "synthesis", "reasoning",
            "report_writing", "extraction", "review", "structural_check",
            "gap_discovery", "relevance_scoring", "classification",
            "formatting", "json_parsing",
        }
        assert required <= set(TASK_TYPE_TO_CAPABILITY.keys())

    def test_task_type_values_are_valid_capabilities(self):
        for task, cap in TASK_TYPE_TO_CAPABILITY.items():
            assert isinstance(cap, ModelCapability), f"Bad capability for task {task!r}"

    def test_capability_to_tier_covers_all_capabilities(self):
        for cap in ModelCapability:
            assert cap in CAPABILITY_TO_TIER, f"{cap} missing from CAPABILITY_TO_TIER"

    def test_tier_values_are_valid(self):
        valid = {"fast", "balanced", "deep"}
        for cap, tier in CAPABILITY_TO_TIER.items():
            assert tier in valid, f"Invalid tier {tier!r} for {cap}"

    def test_deep_tier_has_reasoning_planning_verification(self):
        deep = {c for c, t in CAPABILITY_TO_TIER.items() if t == "deep"}
        assert ModelCapability.REASONING    in deep
        assert ModelCapability.PLANNING     in deep
        assert ModelCapability.VERIFICATION in deep

    def test_fast_tier_has_embedding_and_reranking(self):
        fast = {c for c, t in CAPABILITY_TO_TIER.items() if t == "fast"}
        assert ModelCapability.EMBEDDING  in fast
        assert ModelCapability.RERANKING  in fast


# ── _extract_param_count ───────────────────────────────────────────────────────

class TestExtractParamCount:

    def test_from_model_info_raw_integer(self):
        d = {"model_info": {"general.parameter_count": 7_000_000_000}}
        assert _extract_param_count("any", d) == pytest.approx(7.0, rel=0.01)

    def test_from_details_parameter_size_7b(self):
        d = {"details": {"parameter_size": "7B"}}
        assert _extract_param_count("any", d) == 7.0

    def test_from_details_parameter_size_decimal(self):
        d = {"details": {"parameter_size": "13.4B"}}
        assert _extract_param_count("any", d) == 13.4

    def test_from_model_name_colon_tag(self):
        assert _extract_param_count("llama3:8b", {}) == 8.0

    def test_from_model_name_dash(self):
        assert _extract_param_count("mistral-7b-instruct", {}) == 7.0

    def test_from_model_name_float(self):
        assert _extract_param_count("phi3:3.8b", {}) == 3.8

    def test_returns_none_when_absent(self):
        assert _extract_param_count("unknown-model", {}) is None

    def test_model_info_takes_priority_over_name(self):
        d = {"model_info": {"general.parameter_count": 13_000_000_000}}
        assert _extract_param_count("llama3:8b", d) == pytest.approx(13.0, rel=0.01)

    def test_no_false_match_on_non_param_numbers(self):
        # "v2" should not be parsed as 2B
        assert _extract_param_count("deepseek-coder-v2:latest", {}) is None

    def test_70b_model(self):
        assert _extract_param_count("llama3:70b", {}) == 70.0


# ── _extract_quantization ──────────────────────────────────────────────────────

class TestExtractQuantization:

    def test_from_details(self):
        d = {"details": {"quantization_level": "Q4_K_M"}}
        assert _extract_quantization("any", d) == "Q4_K_M"

    def test_from_name_q4_km(self):
        assert _extract_quantization("llama3:8b-q4_k_m", {}) == "Q4_K_M"

    def test_from_name_f16(self):
        assert _extract_quantization("mistral:7b-f16", {}) == "F16"

    def test_from_name_q8_0(self):
        assert _extract_quantization("qwen2.5:7b-q8_0", {}) == "Q8_0"

    def test_none_for_latest_tag(self):
        assert _extract_quantization("llama3:latest", {}) is None

    def test_details_takes_priority_over_name(self):
        d = {"details": {"quantization_level": "Q8_0"}}
        assert _extract_quantization("model:q4_k_m", d) == "Q8_0"


# ── _extract_context_length ────────────────────────────────────────────────────

class TestExtractContextLength:

    def test_llama_context(self):
        d = {"model_info": {"llama.context_length": 4096}}
        assert _extract_context_length(d) == 4096

    def test_qwen_context(self):
        d = {"model_info": {"qwen2.context_length": 32768}}
        assert _extract_context_length(d) == 32768

    def test_generic_context(self):
        d = {"model_info": {"context_length": 8192}}
        assert _extract_context_length(d) == 8192

    def test_none_when_absent(self):
        assert _extract_context_length({}) is None


# ── _estimate_ram ──────────────────────────────────────────────────────────────

class TestEstimateRam:

    def test_7b_q4_km(self):
        # 7e9 * 0.57 / 1e9 * 1.10 = 4.389 GB
        assert _estimate_ram(7.0, "Q4_K_M") == pytest.approx(4.39, rel=0.05)

    def test_7b_f16(self):
        # 7e9 * 2.0 / 1e9 * 1.10 = 15.4 GB
        assert _estimate_ram(7.0, "F16") == pytest.approx(15.4, rel=0.05)

    def test_70b_q4_km(self):
        # 70e9 * 0.57 / 1e9 * 1.10 ≈ 43.89 GB
        assert _estimate_ram(70.0, "Q4_K_M") == pytest.approx(43.89, rel=0.05)

    def test_none_param_count_returns_none(self):
        assert _estimate_ram(None, "Q4_K_M") is None

    def test_unknown_quant_uses_q4_km_default(self):
        ram = _estimate_ram(7.0, "WEIRD_QUANT")
        assert ram is not None
        assert ram > 0


# ── _detect_vision / _detect_embedding ────────────────────────────────────────

class TestModelTypeDetection:

    def test_llava_is_vision(self):
        assert _detect_vision("llava:13b", {}) is True

    def test_moondream_is_vision(self):
        assert _detect_vision("moondream:latest", {}) is True

    def test_vl_suffix_is_vision(self):
        assert _detect_vision("internvl:7b", {}) is True

    def test_qwen25_is_not_vision(self):
        assert _detect_vision("qwen2.5:7b", {}) is False

    def test_nomic_embed_is_embedding(self):
        assert _detect_embedding("nomic-embed-text:latest", {}) is True

    def test_mxbai_embed_is_embedding(self):
        assert _detect_embedding("mxbai-embed-large:latest", {}) is True

    def test_bge_m3_is_embedding(self):
        assert _detect_embedding("bge-m3:latest", {}) is True

    def test_embed_in_name_is_embedding(self):
        assert _detect_embedding("custom-embed-model:latest", {}) is True

    def test_llama_is_not_embedding(self):
        assert _detect_embedding("llama3:8b", {}) is False

    def test_qwen_is_not_embedding(self):
        assert _detect_embedding("qwen2.5:7b", {}) is False


# ── _classify_capabilities ─────────────────────────────────────────────────────

class TestClassifyCapabilities:

    def test_embedding_model_only_gets_embedding(self):
        caps = _classify_capabilities("nomic-embed-text", "nomic", 0.137, False, True)
        assert caps == [ModelCapability.EMBEDDING]

    def test_vision_model_gets_vision_first(self):
        caps = _classify_capabilities("llava:13b", "llama", 13.0, True, False)
        assert caps[0] == ModelCapability.VISION

    def test_large_vision_model_gets_extraction_too(self):
        caps = _classify_capabilities("llava:13b", "llama", 13.0, True, False)
        assert ModelCapability.EXTRACTION in caps

    def test_reasoning_model_r1_gets_reasoning_first(self):
        caps = _classify_capabilities("deepseek-r1:7b", "deepseek", 7.0, False, False)
        assert caps[0] == ModelCapability.REASONING
        assert ModelCapability.PLANNING in caps

    def test_qwq_gets_reasoning(self):
        caps = _classify_capabilities("qwq:32b", "qwen2", 32.0, False, False)
        assert ModelCapability.REASONING in caps

    def test_coder_model_gets_coding_first(self):
        caps = _classify_capabilities("deepseek-coder:6.7b", "deepseek-coder", 6.7, False, False)
        assert caps[0] == ModelCapability.CODING

    def test_math_model_gets_mathematics_first(self):
        caps = _classify_capabilities("qwen2.5-math:7b", "qwen2.5-math", 7.0, False, False)
        assert caps[0] == ModelCapability.MATHEMATICS

    def test_tiny_model_gets_extraction_not_reasoning(self):
        caps = _classify_capabilities("phi3:3.8b", "phi3", 3.8, False, False)
        assert ModelCapability.EXTRACTION in caps
        assert ModelCapability.REASONING  not in caps

    def test_medium_model_gets_teaching(self):
        caps = _classify_capabilities("llama3:8b", "llama", 8.0, False, False)
        assert ModelCapability.TEACHING   in caps
        assert ModelCapability.EXTRACTION in caps

    def test_large_model_gets_reasoning_and_planning(self):
        caps = _classify_capabilities("qwen2.5:32b", "qwen2", 32.0, False, False)
        assert ModelCapability.REASONING in caps
        assert ModelCapability.PLANNING  in caps

    def test_very_large_model_gets_all_general_caps(self):
        caps = _classify_capabilities("llama3:70b", "llama", 70.0, False, False)
        assert ModelCapability.REASONING     in caps
        assert ModelCapability.TEACHING      in caps
        assert ModelCapability.VERIFICATION  in caps
        # Embedding / vision / reranking are excluded for general models
        assert ModelCapability.EMBEDDING  not in caps
        assert ModelCapability.VISION     not in caps


# ── _extract_provider ──────────────────────────────────────────────────────────

class TestExtractProvider:

    def test_llama_is_meta(self):
        assert _extract_provider("llama3:8b", "llama") == "Meta"

    def test_qwen_is_alibaba(self):
        assert _extract_provider("qwen2.5:7b", "qwen2") == "Alibaba"

    def test_phi_is_microsoft(self):
        assert _extract_provider("phi3:3.8b", "phi3") == "Microsoft"

    def test_gemma_is_google(self):
        assert _extract_provider("gemma2:9b", "gemma") == "Google"

    def test_deepseek_is_deepseek(self):
        assert _extract_provider("deepseek-r1:7b", "deepseek") == "DeepSeek"

    def test_mistral_is_mistral_ai(self):
        assert _extract_provider("mistral:7b", "mistral") == "Mistral AI"

    def test_unknown_is_community(self):
        assert _extract_provider("totally-unknown-model:latest", "unknown") == "Community"


# ── ModelMetadata ──────────────────────────────────────────────────────────────

class TestModelMetadata:

    def test_record_updates_avg_latency(self):
        meta = _make_meta()
        meta.record(1000.0)
        meta.record(2000.0)
        assert meta.avg_latency_ms == pytest.approx(1500.0)

    def test_record_updates_avg_tps(self):
        meta = _make_meta()
        meta.record(1000.0, tokens_per_sec=40.0)
        meta.record(1000.0, tokens_per_sec=60.0)
        assert meta.avg_tokens_per_sec == pytest.approx(50.0)

    def test_record_ignores_zero_tps(self):
        meta = _make_meta()
        meta.record(500.0, tokens_per_sec=0.0)
        assert meta.avg_tokens_per_sec == 0.0

    def test_latency_stats_empty(self):
        meta  = _make_meta()
        stats = meta.latency_stats()
        assert stats["samples"] == 0
        assert stats["mean_ms"] == 0.0

    def test_latency_stats_populated(self):
        meta = _make_meta()
        for ms in (100, 200, 300, 400, 500):
            meta.record(float(ms))
        stats = meta.latency_stats()
        assert stats["samples"] == 5
        assert stats["mean_ms"] == pytest.approx(300.0)
        assert stats["min_ms"]  == pytest.approx(100.0)
        assert stats["max_ms"]  == pytest.approx(500.0)

    def test_to_dict_has_all_required_keys(self):
        meta = _make_meta()
        d    = meta.to_dict()
        for key in (
            "name", "provider", "family", "capabilities",
            "parameter_count_b", "quantization", "context_length",
            "ram_required_gb", "health_status", "is_embedding_model",
            "is_vision_model", "avg_latency_ms", "avg_tokens_per_sec",
            "latency_stats", "benchmark_count", "benchmark_history",
        ):
            assert key in d, f"Missing key: {key}"

    def test_to_dict_capabilities_are_strings(self):
        meta = _make_meta()
        assert all(isinstance(c, str) for c in meta.to_dict()["capabilities"])

    def test_add_benchmark_stores_entry(self):
        meta  = _make_meta()
        entry = BenchmarkEntry(
            timestamp="2025-01-01T00:00:00Z",
            benchmark="physics_qa",
            score=0.82,
            latency_ms=3000.0,
            task_type="extraction",
        )
        meta.add_benchmark(entry)
        assert len(meta.benchmark_history) == 1
        assert meta.benchmark_history[0].score == 0.82

    def test_to_dict_caps_benchmark_history_at_10(self):
        meta = _make_meta()
        for i in range(15):
            meta.add_benchmark(BenchmarkEntry(
                timestamp=f"2025-01-{i+1:02d}T00:00:00Z",
                benchmark="test",
                score=float(i) / 14,
                latency_ms=1000.0,
            ))
        assert len(meta.to_dict()["benchmark_history"]) == 10


# ── ModelRegistry ──────────────────────────────────────────────────────────────

class TestModelRegistry:

    def test_get_model_returns_correct_metadata(self, reg):
        meta = reg.get_model("qwen2.5:7b")
        assert meta is not None
        assert meta.name == "qwen2.5:7b"

    def test_get_model_returns_none_for_unknown(self, reg):
        assert reg.get_model("does-not-exist:latest") is None

    def test_get_all_models_count(self, reg):
        assert len(reg.get_all_models()) == 4

    def test_get_model_for_reasoning_prefers_larger(self, reg):
        # qwen2.5:32b is the only model with REASONING as primary capability
        assert reg.get_model_for_capability(ModelCapability.REASONING) == "qwen2.5:32b"

    def test_get_model_for_embedding(self, reg):
        assert reg.get_model_for_capability(ModelCapability.EMBEDDING) == "nomic-embed-text:latest"

    def test_get_model_for_vision(self, reg):
        assert reg.get_model_for_capability(ModelCapability.VISION) == "llava:13b"

    def test_get_model_for_extraction_prefers_most_specific(self, reg):
        # qwen2.5:7b has EXTRACTION at index 0; qwen2.5:32b has it at index 3
        assert reg.get_model_for_capability(ModelCapability.EXTRACTION) == "qwen2.5:7b"

    def test_fallback_when_capability_not_covered(self, reg):
        model = reg.get_model_for_capability(ModelCapability.CODING, fallback="fallback:7b")
        assert model == "fallback:7b"

    def test_fallback_when_capability_not_covered_uses_primary(self, reg):
        import os
        primary = os.getenv("PRIMARY_MODEL", "qwen2.5:latest")
        model   = reg.get_model_for_capability(ModelCapability.CODING)
        assert model == primary

    def test_record_latency_updates_avg(self, reg):
        reg.record_latency("qwen2.5:7b", 1500.0, tokens_per_sec=25.0)
        meta = reg.get_model("qwen2.5:7b")
        assert meta.avg_latency_ms     == pytest.approx(1500.0)
        assert meta.avg_tokens_per_sec == pytest.approx(25.0)

    def test_record_latency_unknown_model_does_not_raise(self, reg):
        reg.record_latency("ghost:latest", 999.0)  # must not raise

    def test_record_health_sets_degraded(self, reg):
        reg.record_health("qwen2.5:7b", healthy=False)
        meta = reg.get_model("qwen2.5:7b")
        assert meta.health_status == "degraded"
        assert meta.last_checked  is not None

    def test_record_health_sets_healthy(self, reg):
        reg.record_health("qwen2.5:7b", healthy=True)
        assert reg.get_model("qwen2.5:7b").health_status == "healthy"

    def test_add_benchmark_stores_entry(self, reg):
        entry = BenchmarkEntry(
            timestamp="2025-01-01T00:00:00Z",
            benchmark="physics_qa",
            score=0.85,
            latency_ms=3000.0,
        )
        reg.add_benchmark("qwen2.5:7b", entry)
        assert len(reg.get_model("qwen2.5:7b").benchmark_history) == 1

    def test_add_benchmark_unknown_model_is_safe(self, reg):
        entry = BenchmarkEntry(
            timestamp="2025-01-01T00:00:00Z",
            benchmark="test",
            score=0.5,
            latency_ms=1000.0,
        )
        reg.add_benchmark("ghost:latest", entry)  # must not raise

    def test_capability_map_is_serializable(self, reg):
        cmap = reg.capability_map()
        assert isinstance(cmap, dict)
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in cmap.items())

    def test_status_has_all_required_keys(self, reg):
        s = reg.status()
        for key in ("initialized", "total_models", "models_by_health",
                    "capabilities_covered", "uncovered_capabilities", "capability_map"):
            assert key in s

    def test_status_total_models(self, reg):
        assert reg.status()["total_models"] == 4

    def test_status_coding_is_uncovered(self, reg):
        # No coding model in the fixture
        assert "coding" in reg.status()["uncovered_capabilities"]

    def test_get_healthy_models_filters_unavailable(self, reg):
        reg._models["qwen2.5:7b"].health_status = "unavailable"
        names = [m.name for m in reg.get_healthy_models()]
        assert "qwen2.5:7b" not in names
        assert "qwen2.5:32b" in names

    def test_get_models_for_capabilities_batch(self, reg):
        result = reg.get_models_for_capabilities([
            ModelCapability.REASONING,
            ModelCapability.EMBEDDING,
        ])
        assert result[ModelCapability.REASONING] == "qwen2.5:32b"
        assert result[ModelCapability.EMBEDDING] == "nomic-embed-text:latest"

    def test_singleton_returns_same_instance(self):
        r1 = get_registry()
        r2 = get_registry()
        assert r1 is r2


# ── API tests ──────────────────────────────────────────────────────────────────

class TestRegistryAPI:

    def test_list_models_returns_all(self, api_client):
        resp = api_client.get("/api/registry/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 4
        assert len(data["models"]) == 4

    def test_list_models_filter_by_capability(self, api_client):
        resp = api_client.get("/api/registry/models?capability=embedding")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["models"][0]["name"] == "nomic-embed-text:latest"

    def test_list_models_invalid_capability_returns_400(self, api_client):
        resp = api_client.get("/api/registry/models?capability=invalid_cap")
        assert resp.status_code == 400

    def test_list_models_healthy_only(self, api_client, reg):
        reg._models["qwen2.5:7b"].health_status = "unavailable"
        resp = api_client.get("/api/registry/models?healthy_only=true")
        assert resp.status_code == 200
        names = [m["name"] for m in resp.json()["models"]]
        assert "qwen2.5:7b" not in names

    def test_get_model_returns_metadata(self, api_client):
        resp = api_client.get("/api/registry/models/qwen2.5:7b")
        assert resp.status_code == 200
        assert resp.json()["name"] == "qwen2.5:7b"

    def test_get_model_not_found_returns_404(self, api_client):
        resp = api_client.get("/api/registry/models/ghost:latest")
        assert resp.status_code == 404

    def test_list_capabilities_returns_map(self, api_client):
        resp = api_client.get("/api/registry/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert "capability_map" in data
        assert "all_capabilities" in data
        assert "uncovered" in data
        assert len(data["all_capabilities"]) == 11

    def test_get_capability_model_extraction(self, api_client):
        resp = api_client.get("/api/registry/capabilities/extraction")
        assert resp.status_code == 200
        d = resp.json()
        assert d["capability"] == "extraction"
        assert d["model"] == "qwen2.5:7b"

    def test_get_capability_model_reasoning(self, api_client):
        resp = api_client.get("/api/registry/capabilities/reasoning")
        assert resp.status_code == 200
        assert resp.json()["model"] == "qwen2.5:32b"

    def test_get_unknown_capability_returns_400(self, api_client):
        resp = api_client.get("/api/registry/capabilities/not-a-cap")
        assert resp.status_code == 400

    def test_resolve_capabilities_batch(self, api_client):
        resp = api_client.post(
            "/api/registry/capabilities/resolve",
            json=["reasoning", "embedding"],
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["resolved"]["reasoning"] == "qwen2.5:32b"
        assert d["resolved"]["embedding"] == "nomic-embed-text:latest"
        assert d["unknown_capabilities"] == []

    def test_resolve_capabilities_unknown_name(self, api_client):
        resp = api_client.post(
            "/api/registry/capabilities/resolve",
            json=["reasoning", "no-such-cap"],
        )
        assert resp.status_code == 200
        d = resp.json()
        assert "no-such-cap" in d["unknown_capabilities"]

    def test_registry_status(self, api_client):
        resp = api_client.get("/api/registry/status")
        assert resp.status_code == 200
        s = resp.json()
        assert s["initialized"] is True
        assert s["total_models"] == 4

    def test_record_benchmark_success(self, api_client):
        resp = api_client.post("/api/registry/benchmark", json={
            "model":      "qwen2.5:7b",
            "benchmark":  "physics_qa",
            "score":      0.85,
            "latency_ms": 3200.0,
            "task_type":  "extraction",
        })
        assert resp.status_code == 200
        assert resp.json()["status"] == "recorded"

    def test_record_benchmark_score_out_of_range(self, api_client):
        resp = api_client.post("/api/registry/benchmark", json={
            "model":      "qwen2.5:7b",
            "benchmark":  "test",
            "score":      1.5,   # > 1.0
            "latency_ms": 1000.0,
        })
        assert resp.status_code == 422

    def test_record_benchmark_unknown_model_returns_404(self, api_client):
        resp = api_client.post("/api/registry/benchmark", json={
            "model":      "ghost:latest",
            "benchmark":  "test",
            "score":      0.5,
            "latency_ms": 1000.0,
        })
        assert resp.status_code == 404

    def test_get_model_benchmarks(self, api_client, reg):
        reg.add_benchmark("qwen2.5:7b", BenchmarkEntry(
            timestamp="2025-01-01T00:00:00Z",
            benchmark="physics_qa",
            score=0.9,
            latency_ms=2500.0,
        ))
        resp = api_client.get("/api/registry/benchmark/qwen2.5:7b")
        assert resp.status_code == 200
        d = resp.json()
        assert d["count"] == 1
        assert d["history"][0]["score"] == 0.9

    def test_get_benchmarks_unknown_model_returns_404(self, api_client):
        resp = api_client.get("/api/registry/benchmark/ghost:latest")
        assert resp.status_code == 404

    def test_update_health_to_degraded(self, api_client):
        resp = api_client.post("/api/registry/health", json={
            "model":   "qwen2.5:7b",
            "healthy": False,
        })
        assert resp.status_code == 200
        assert resp.json()["health_status"] == "degraded"

    def test_update_health_unknown_model_returns_404(self, api_client):
        resp = api_client.post("/api/registry/health", json={
            "model":   "ghost:latest",
            "healthy": True,
        })
        assert resp.status_code == 404

    def test_refresh_returns_immediately(self, api_client):
        resp = api_client.post("/api/registry/refresh")
        assert resp.status_code == 200
        assert resp.json()["status"] == "refresh_started"
