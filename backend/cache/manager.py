"""TTL + LRU cache for search results, embeddings, LLM responses, and graph queries."""

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from functools import wraps
from typing import Any, Callable, Optional, Tuple
from loguru import logger


class TTLCache:
    """In-memory LRU cache with per-entry TTL expiry."""

    def __init__(self, maxsize: int = 512, ttl_seconds: float = 300.0):
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        self._store: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[Any]:
        async with self._lock:
            if key not in self._store:
                return None
            value, expires_at = self._store[key]
            if time.monotonic() > expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        async with self._lock:
            expires_at = time.monotonic() + (ttl if ttl is not None else self._ttl)
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, expires_at)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    async def delete(self, key: str) -> None:
        async with self._lock:
            self._store.pop(key, None)

    async def clear(self) -> None:
        async with self._lock:
            self._store.clear()

    def size(self) -> int:
        return len(self._store)

    async def evict_expired(self) -> int:
        async with self._lock:
            now = time.monotonic()
            expired = [k for k, (_, exp) in self._store.items() if now > exp]
            for k in expired:
                del self._store[k]
            return len(expired)


class CacheManager:
    """Domain-specific named caches with pre-configured TTLs."""

    def __init__(self):
        self.search_results = TTLCache(maxsize=256, ttl_seconds=3600)
        self.embeddings = TTLCache(maxsize=2048, ttl_seconds=86400)
        self.llm_responses = TTLCache(maxsize=512, ttl_seconds=1800)
        self.graph_queries = TTLCache(maxsize=256, ttl_seconds=600)
        self.vector_queries = TTLCache(maxsize=256, ttl_seconds=300)

    def stats(self) -> dict:
        return {
            "search_results": self.search_results.size(),
            "embeddings": self.embeddings.size(),
            "llm_responses": self.llm_responses.size(),
            "graph_queries": self.graph_queries.size(),
            "vector_queries": self.vector_queries.size(),
        }

    async def evict_all_expired(self) -> dict:
        return {
            "search_results": await self.search_results.evict_expired(),
            "embeddings": await self.embeddings.evict_expired(),
            "llm_responses": await self.llm_responses.evict_expired(),
            "graph_queries": await self.graph_queries.evict_expired(),
            "vector_queries": await self.vector_queries.evict_expired(),
        }


_manager: Optional[CacheManager] = None


def get_cache() -> CacheManager:
    global _manager
    if _manager is None:
        _manager = CacheManager()
    return _manager


def make_cache_key(*args, **kwargs) -> str:
    payload = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def cached(cache_attr: str, ttl: Optional[float] = None):
    """Decorator: cache async function results in the named CacheManager attribute.

    Usage:
        @cached("llm_responses")
        async def ollama_chat(prompt, ...): ...
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            mgr = get_cache()
            cache: TTLCache = getattr(mgr, cache_attr)
            key = make_cache_key(fn.__name__, *args, **kwargs)
            hit = await cache.get(key)
            if hit is not None:
                logger.debug(f"[cache] HIT  {fn.__name__} ({cache_attr})")
                return hit
            result = await fn(*args, **kwargs)
            if result is not None:
                await cache.set(key, result, ttl=ttl)
                logger.debug(f"[cache] MISS {fn.__name__} ({cache_attr}) — stored")
            return result
        return wrapper
    return decorator
