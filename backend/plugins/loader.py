"""Plugin loader — discovers plugins from a directory (Phase 24)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import List

from loguru import logger

from plugins.registry import PluginRegistry


class PluginLoader:
    """Scans a directory for Python files containing PluginBase subclasses."""

    def __init__(self, plugin_dir: str = "plugins/installed") -> None:
        self.plugin_dir = Path(plugin_dir)

    def discover(self) -> List[str]:
        """Return list of .py file paths (not __init__.py) in plugin_dir."""
        if not self.plugin_dir.exists():
            return []
        return [
            str(p)
            for p in self.plugin_dir.glob("*.py")
            if p.name != "__init__.py"
        ]

    def load_all(self, registry: PluginRegistry) -> int:
        """Load all discovered plugins. Returns count registered."""
        total = 0
        for path in self.discover():
            names = self.load_file(path, registry)
            total += len(names)
        return total

    def load_file(self, path: str, registry: PluginRegistry) -> List[str]:
        """Load a single plugin file and register its plugins."""
        spec = importlib.util.spec_from_file_location("_plugin_module", path)
        if spec is None or spec.loader is None:
            logger.warning(f"[loader] Cannot load spec for {path}")
            return []
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)  # type: ignore
        except Exception as exc:
            logger.error(f"[loader] Error loading {path}: {exc}")
            return []

        from plugins.sdk import PluginBase
        import inspect

        registered: List[str] = []
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if (issubclass(obj, PluginBase)
                    and obj is not PluginBase
                    and not inspect.isabstract(obj)):
                try:
                    registry.register(obj)
                    registered.append(obj.metadata().name)
                except Exception as exc:
                    logger.warning(f"[loader] Skip {name}: {exc}")
        return registered
