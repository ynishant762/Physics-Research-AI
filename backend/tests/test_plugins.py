"""Tests for Phase 24 — Plugin Architecture."""

import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from plugins.sdk import (
    AgentPlugin, EmbeddingPlugin, PluginBase, PluginMetadata, PluginType,
    RetrievalPlugin, SimulationPlugin, TeachingPlugin, ToolPlugin, VerificationPlugin,
)
from plugins.registry import PluginRegistry, get_plugin_registry


# ──────────────────────────────────────────────
# PluginType
# ──────────────────────────────────────────────

class TestPluginType:
    def test_all_types(self):
        expected = [
            "AGENT", "TOOL", "RETRIEVAL", "EMBEDDING",
            "RERANKER", "VISION", "SIMULATION", "TEACHING", "VERIFICATION",
        ]
        for name in expected:
            assert hasattr(PluginType, name)

    def test_string_enum(self):
        assert PluginType.AGENT == "agent"
        assert PluginType.TOOL == "tool"


# ──────────────────────────────────────────────
# Concrete plugin stubs
# ──────────────────────────────────────────────

class _AgentStub(AgentPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="AgentStub", version="0.1.0",
            plugin_type=PluginType.AGENT, description="test agent", author="tester",
        )

    async def initialize(self, config=None):
        self._initialized = True

    async def handle_message(self, message):
        return {"result": "ok", "input": message}


class _ToolStub(ToolPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="ToolStub", version="1.0",
            plugin_type=PluginType.TOOL, description="tool stub", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def run(self, params):
        return {"called": True, "params": params}


class _EmbeddingStub(EmbeddingPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="EmbedStub", version="1.0",
            plugin_type=PluginType.EMBEDDING, description="embed stub", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def embed(self, texts):
        return [[0.1] * 8 for _ in texts]


class _RetrievalStub(RetrievalPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="RetrievalStub", version="1.0",
            plugin_type=PluginType.RETRIEVAL, description="retrieval", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def retrieve(self, query, top_k=10):
        return [{"doc": f"result for {query}"}]


class _SimulationStub(SimulationPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="SimStub", version="1.0",
            plugin_type=PluginType.SIMULATION, description="sim", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def simulate(self, params):
        return {"output": "simulation result"}


class _TeachingStub(TeachingPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="TeachStub", version="1.0",
            plugin_type=PluginType.TEACHING, description="teach", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def explain(self, concept, level):
        return f"Explanation of {concept} at {level} level"


class _VerificationStub(VerificationPlugin):
    @classmethod
    def metadata(cls) -> PluginMetadata:
        return PluginMetadata(
            name="VerifyStub", version="1.0",
            plugin_type=PluginType.VERIFICATION, description="verify", author="test",
        )

    async def initialize(self, config=None):
        pass

    async def verify(self, claim, evidence):
        return {"verified": True, "claim": claim}


# ──────────────────────────────────────────────
# PluginBase / specialized stubs
# ──────────────────────────────────────────────

class TestPluginBase:
    @pytest.mark.asyncio
    async def test_initialize(self):
        p = _AgentStub()
        await p.initialize()
        assert p._initialized

    @pytest.mark.asyncio
    async def test_execute_delegates_to_handle_message(self):
        p = _AgentStub()
        await p.initialize()
        result = await p.execute({"query": "What is energy?"})
        assert result["result"] == "ok"

    def test_health_check_returns_ok(self):
        p = _AgentStub()
        h = p.health_check()
        assert h["status"] == "ok"
        assert h["name"] == "AgentStub"

    def test_metadata_fields(self):
        p = _AgentStub()
        m = p.metadata()
        assert m.name == "AgentStub"
        assert m.plugin_type == PluginType.AGENT
        assert m.version == "0.1.0"

    @pytest.mark.asyncio
    async def test_tool_execute(self):
        t = _ToolStub()
        await t.initialize()
        result = await t.execute({"x": 1})
        assert result["called"] is True

    @pytest.mark.asyncio
    async def test_embedding_execute(self):
        e = _EmbeddingStub()
        await e.initialize()
        vecs = await e.execute(["hello", "world"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 8

    @pytest.mark.asyncio
    async def test_retrieval_execute(self):
        r = _RetrievalStub()
        await r.initialize()
        results = await r.execute("quantum mechanics")
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_simulation_execute(self):
        s = _SimulationStub()
        await s.initialize()
        result = await s.execute({"param": "value"})
        assert "output" in result

    @pytest.mark.asyncio
    async def test_teaching_execute(self):
        t = _TeachingStub()
        await t.initialize()
        result = await t.execute({"concept": "entropy", "level": "undergraduate"})
        assert "entropy" in result

    @pytest.mark.asyncio
    async def test_verification_execute(self):
        v = _VerificationStub()
        await v.initialize()
        result = await v.execute({"claim": "E=mc^2", "evidence": ["paper1"]})
        assert result["verified"] is True

    @pytest.mark.asyncio
    async def test_teardown_no_error(self):
        p = _AgentStub()
        await p.initialize()
        await p.teardown()


# ──────────────────────────────────────────────
# PluginMetadata
# ──────────────────────────────────────────────

class TestPluginMetadata:
    def test_to_dict(self):
        m = PluginMetadata(
            name="X", version="1.0", plugin_type=PluginType.TOOL,
            description="desc", author="a",
        )
        d = m.to_dict()
        assert d["name"] == "X"
        assert d["plugin_type"] == "tool"

    def test_defaults(self):
        m = PluginMetadata(name="Y", version="1.0", plugin_type=PluginType.AGENT, description="d")
        assert m.dependencies == []
        assert m.config_schema == {}


# ──────────────────────────────────────────────
# PluginRegistry — registry.register(cls) API
# ──────────────────────────────────────────────

class TestPluginRegistry:
    def setup_method(self):
        self.registry = PluginRegistry()

    def test_register_and_get(self):
        self.registry.register(_AgentStub)
        cls = self.registry.get("AgentStub")
        assert cls is _AgentStub

    def test_register_multiple(self):
        self.registry.register(_AgentStub)
        self.registry.register(_ToolStub)
        assert self.registry.get("AgentStub") is _AgentStub
        assert self.registry.get("ToolStub") is _ToolStub

    def test_list_all_returns_metadata(self):
        self.registry.register(_AgentStub)
        plugins = self.registry.list()
        assert any(m.name == "AgentStub" for m in plugins)

    def test_list_filter_by_type(self):
        self.registry.register(_AgentStub)
        self.registry.register(_ToolStub)
        agents = self.registry.list(plugin_type=PluginType.AGENT)
        assert all(m.plugin_type == PluginType.AGENT for m in agents)
        tools = self.registry.list(plugin_type=PluginType.TOOL)
        assert all(m.plugin_type == PluginType.TOOL for m in tools)

    @pytest.mark.asyncio
    async def test_instantiate(self):
        self.registry.register(_AgentStub)
        instance = await self.registry.instantiate("AgentStub")
        assert isinstance(instance, _AgentStub)

    @pytest.mark.asyncio
    async def test_instantiate_cached(self):
        self.registry.register(_AgentStub)
        i1 = await self.registry.instantiate("AgentStub")
        i2 = await self.registry.instantiate("AgentStub")
        assert i1 is i2

    @pytest.mark.asyncio
    async def test_instantiate_unknown_raises(self):
        with pytest.raises(KeyError):
            await self.registry.instantiate("NonExistentPlugin")

    def test_get_nonexistent(self):
        assert self.registry.get("doesnotexist") is None

    def test_unregister(self):
        self.registry.register(_AgentStub)
        result = self.registry.unregister("AgentStub")
        assert result is True
        assert self.registry.get("AgentStub") is None

    def test_unregister_nonexistent(self):
        result = self.registry.unregister("DoesNotExist")
        assert result is False

    def test_stats(self):
        self.registry.register(_AgentStub)
        stats = self.registry.stats()
        assert stats["total"] >= 1
        assert "by_type" in stats
        assert "plugins" in stats

    def test_install_from_module_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_code = textwrap.dedent("""
                from plugins.sdk import AgentPlugin, PluginMetadata, PluginType

                class MyDynamicPlugin(AgentPlugin):
                    @classmethod
                    def metadata(cls):
                        return PluginMetadata(
                            name="MyDynamicPlugin", version="1.0",
                            plugin_type=PluginType.AGENT,
                            description="Dynamic plugin", author="test",
                        )
                    async def initialize(self, config=None):
                        pass
                    async def handle_message(self, message):
                        return {}
            """)
            # Write to a temp module directory
            plugin_file = Path(tmpdir) / "my_dynamic_plugin.py"
            plugin_file.write_text(plugin_code)
            # Add tmpdir to sys.path so importlib can find it
            sys.path.insert(0, tmpdir)
            try:
                registered = self.registry.install("my_dynamic_plugin")
                assert "MyDynamicPlugin" in registered
                assert "MyDynamicPlugin" in self.registry._registry
            finally:
                sys.path.remove(tmpdir)
                # Clean up cached module
                sys.modules.pop("my_dynamic_plugin", None)

    def test_singleton(self):
        r1 = get_plugin_registry()
        r2 = get_plugin_registry()
        assert r1 is r2
