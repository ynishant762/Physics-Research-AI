"""Plugin registry — manages installed plugins (Phase 24)."""

from __future__ import annotations

import importlib
import inspect
from typing import Dict, List, Optional, Type

from loguru import logger

from plugins.sdk import PluginBase, PluginMetadata, PluginType


class PluginRegistry:
    """Central registry for all installed plugins."""

    def __init__(self) -> None:
        self._registry: Dict[str, Type[PluginBase]] = {}
        self._instances: Dict[str, PluginBase] = {}

    def register(self, plugin_class: Type[PluginBase]) -> None:
        meta = plugin_class.metadata()
        self._registry[meta.name] = plugin_class
        logger.info(f"[plugins] Registered: {meta.name} v{meta.version} ({meta.plugin_type})")

    def install(self, module_path: str) -> List[str]:
        """Dynamically import a module and register all PluginBase subclasses."""
        try:
            mod = importlib.import_module(module_path)
        except ImportError as exc:
            logger.error(f"[plugins] Cannot import {module_path}: {exc}")
            return []
        registered = []
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, PluginBase) and obj is not PluginBase and not inspect.isabstract(obj):
                try:
                    self.register(obj)
                    registered.append(obj.metadata().name)
                except Exception as exc:
                    logger.warning(f"[plugins] Failed to register {name}: {exc}")
        return registered

    def get(self, name: str) -> Optional[Type[PluginBase]]:
        return self._registry.get(name)

    def list(self, plugin_type: Optional[PluginType] = None) -> List[PluginMetadata]:
        metas = [cls.metadata() for cls in self._registry.values()]
        if plugin_type:
            metas = [m for m in metas if m.plugin_type == plugin_type]
        return metas

    async def instantiate(self, name: str, config: Optional[Dict] = None) -> PluginBase:
        if name in self._instances:
            return self._instances[name]
        cls = self._registry.get(name)
        if cls is None:
            raise KeyError(f"Plugin {name!r} not registered")
        instance = cls()
        await instance.initialize(config or {})
        self._instances[name] = instance
        return instance

    def unregister(self, name: str) -> bool:
        removed = self._registry.pop(name, None)
        self._instances.pop(name, None)
        return removed is not None

    def stats(self) -> Dict:
        by_type: Dict[str, int] = {}
        for cls in self._registry.values():
            k = cls.metadata().plugin_type.value
            by_type[k] = by_type.get(k, 0) + 1
        return {
            "total": len(self._registry),
            "by_type": by_type,
            "plugins": [m.name for m in self.list()],
        }


_registry: Optional[PluginRegistry] = None


def get_plugin_registry() -> PluginRegistry:
    global _registry
    if _registry is None:
        _registry = PluginRegistry()
    return _registry
