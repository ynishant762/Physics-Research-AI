"""Plugin SDK — base classes for all plugin types (Phase 24)."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class PluginType(str, Enum):
    AGENT = "agent"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    VISION = "vision"
    SIMULATION = "simulation"
    TEACHING = "teaching"
    VERIFICATION = "verification"


@dataclass
class PluginMetadata:
    name: str
    version: str
    plugin_type: PluginType
    description: str
    author: str = ""
    dependencies: List[str] = field(default_factory=list)
    config_schema: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "plugin_type": self.plugin_type.value,
            "description": self.description,
            "author": self.author,
            "dependencies": self.dependencies,
            "config_schema": self.config_schema,
        }


class PluginBase(abc.ABC):
    """Base class all plugins must inherit."""

    @classmethod
    @abc.abstractmethod
    def metadata(cls) -> PluginMetadata:
        ...

    @abc.abstractmethod
    async def initialize(self, config: Dict[str, Any]) -> None:
        ...

    @abc.abstractmethod
    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        ...

    async def teardown(self) -> None:
        pass

    def health_check(self) -> Dict[str, Any]:
        return {"status": "ok", "name": self.metadata().name}


class AgentPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def handle_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        return await self.handle_message(input_data if isinstance(input_data, dict) else {"payload": input_data})


class ToolPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def run(self, params: Dict[str, Any]) -> Any:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        return await self.run(input_data if isinstance(input_data, dict) else {})


class RetrievalPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        q = input_data if isinstance(input_data, str) else str(input_data)
        return await self.retrieve(q)


class EmbeddingPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        texts = input_data if isinstance(input_data, list) else [str(input_data)]
        return await self.embed(texts)


class SimulationPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def simulate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        return await self.simulate(input_data if isinstance(input_data, dict) else {})


class TeachingPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def explain(self, concept: str, level: str) -> str:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        if isinstance(input_data, dict):
            return await self.explain(input_data.get("concept", ""), input_data.get("level", "undergraduate"))
        return await self.explain(str(input_data), "undergraduate")


class VerificationPlugin(PluginBase, abc.ABC):
    @abc.abstractmethod
    async def verify(self, claim: str, evidence: List[str]) -> Dict[str, Any]:
        ...

    async def execute(self, input_data: Any, context: Optional[Dict[str, Any]] = None) -> Any:
        if isinstance(input_data, dict):
            return await self.verify(input_data.get("claim", ""), input_data.get("evidence", []))
        return await self.verify(str(input_data), [])
