"""Shared in-memory DB mock for tests that use AsyncSessionLocal."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional


class _MockResult:
    def __init__(self, rows: list):
        self._rows = rows

    def scalar_one_or_none(self):
        return self._rows[0] if self._rows else None

    def scalars(self):
        return self

    def all(self):
        return list(self._rows)


class InMemorySession:
    """Minimal SQLAlchemy async session mock backed by an in-memory dict."""

    def __init__(self, store: Dict[str, Any]):
        self._store = store
        self._pending: List[Any] = []

    def add(self, obj: Any) -> None:
        # Auto-assign UUID id if not set (simulates SQLAlchemy column default)
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        self._pending.append(obj)

    async def commit(self) -> None:
        for obj in self._pending:
            key = str(getattr(obj, "id", id(obj)))
            self._store[key] = obj
        self._pending.clear()

    async def refresh(self, obj: Any) -> None:
        pass

    async def get(self, model: type, pk: Any) -> Optional[Any]:
        obj = self._store.get(str(pk))
        if obj is not None and isinstance(obj, model):
            return obj
        return None

    async def execute(self, stmt: Any) -> _MockResult:
        rows = list(self._store.values())
        # Filter by entity type
        try:
            entity = stmt.column_descriptions[0]["entity"]
            rows = [r for r in rows if isinstance(r, entity)]
        except Exception:
            pass
        # Apply WHERE clause
        try:
            where = getattr(stmt, "whereclause", None)
            rows = _filter_where(rows, where)
        except Exception:
            pass
        return _MockResult(rows)

    async def __aenter__(self) -> "InMemorySession":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass


class InMemorySessionFactory:
    """Callable that mimics async_sessionmaker — returns an InMemorySession."""

    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}

    def __call__(self) -> InMemorySession:
        return InMemorySession(self._store)

    def clear(self) -> None:
        self._store.clear()

    @property
    def store(self) -> Dict[str, Any]:
        return self._store


def _filter_where(rows: list, where: Any) -> list:
    """Apply a SQLAlchemy WHERE clause to Python objects. Handles simple and compound clauses."""
    if where is None:
        return rows

    # Handle AND/OR conjunction (BooleanClauseList has a .clauses attribute)
    if hasattr(where, "clauses"):
        result = rows
        for clause in where.clauses:
            try:
                result = _filter_where(result, clause)
            except Exception:
                pass
        return result

    # Handle simple BinaryExpression
    try:
        from sqlalchemy.sql.operators import eq, ne, ge, le, gt, lt, like_op, ilike_op, contains_op
        from sqlalchemy.sql.elements import False_, True_
        _cmp = {
            eq: lambda a, b: a == b,
            ne: lambda a, b: a != b,
            ge: lambda a, b: a is not None and a >= b,
            le: lambda a, b: a is not None and a <= b,
            gt: lambda a, b: a is not None and a > b,
            lt: lambda a, b: a is not None and a < b,
        }
        if hasattr(where, "left") and hasattr(where, "operator"):
            op = where.operator
            col_key = getattr(where.left, "key", None)
            if col_key is None:
                col_key = getattr(getattr(where.left, "element", None), "key", None)
            # Resolve right-hand value (handles BindParameter and SQLAlchemy True_/False_ singletons)
            right = where.right
            if isinstance(right, False_):
                val = False
            elif isinstance(right, True_):
                val = True
            else:
                val = getattr(right, "value", None)
            if col_key is not None and op in _cmp:
                cmp_fn = _cmp[op]
                return [r for r in rows if _match_cmp(r, col_key, val, cmp_fn)]
            # LIKE / ilike / contains → substring match
            if col_key is not None and op in (like_op, ilike_op, contains_op):
                pattern = str(val or "").strip("%").lower()
                return [r for r in rows if pattern in str(getattr(r, col_key, "") or "").lower()]
    except Exception:
        pass
    return rows


def _match_cmp(obj: Any, col_key: str, val: Any, cmp_fn) -> bool:
    attr = getattr(obj, col_key, None)
    if attr is None and val is False:
        return True
    if attr is None:
        return False
    if isinstance(attr, uuid.UUID) and isinstance(val, str):
        attr = str(attr)
    elif isinstance(attr, str) and isinstance(val, uuid.UUID):
        val = str(val)
    try:
        return cmp_fn(attr, val)
    except Exception:
        return False


def _match(obj: Any, col_key: str, val: Any) -> bool:
    attr = getattr(obj, col_key, None)
    # NULL boolean treated as False (matches SQLAlchemy server default semantics)
    if attr is None and val is False:
        return True
    if attr is None and val is True:
        return False
    # UUID vs string comparison
    if isinstance(attr, uuid.UUID) and isinstance(val, str):
        return str(attr) == val
    if isinstance(attr, str) and isinstance(val, uuid.UUID):
        return attr == str(val)
    return attr == val
