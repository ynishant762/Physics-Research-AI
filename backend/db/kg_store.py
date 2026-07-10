"""Async PostgreSQL store for the typed physics knowledge graph.

Tables managed here (created on first use):
  kg_nodes  — typed graph nodes with JSONB metadata
  kg_edges  — typed, weighted directed edges between nodes
"""

import json
from typing import Any

from sqlalchemy import text as sa_text

from db.database import AsyncSessionLocal

# ── DDL guard ─────────────────────────────────────────────────────────────────

_TABLES_READY = False


async def _ensure_tables() -> None:
    global _TABLES_READY
    if _TABLES_READY:
        return

    ddl_nodes = sa_text("""
        CREATE TABLE IF NOT EXISTS kg_nodes (
            id           TEXT PRIMARY KEY,
            type         TEXT,
            label        TEXT,
            summary      TEXT,
            domain       TEXT,
            equations    JSONB DEFAULT '[]',
            tags         JSONB DEFAULT '[]',
            confidence   DOUBLE PRECISION DEFAULT 1.0,
            source_refs  JSONB DEFAULT '[]',
            cluster_hint TEXT DEFAULT '',
            created_at   TIMESTAMPTZ DEFAULT NOW(),
            updated_at   TIMESTAMPTZ DEFAULT NOW()
        )
    """)

    ddl_edges = sa_text("""
        CREATE TABLE IF NOT EXISTS kg_edges (
            id         TEXT PRIMARY KEY,
            source_id  TEXT NOT NULL,
            target_id  TEXT NOT NULL,
            relation   TEXT,
            rationale  TEXT DEFAULT '',
            weight     DOUBLE PRECISION DEFAULT 1.0,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """)

    async with AsyncSessionLocal() as session:
        await session.execute(ddl_nodes)
        await session.execute(ddl_edges)
        await session.commit()

    _TABLES_READY = True


# ── Row helpers ───────────────────────────────────────────────────────────────

def _parse_jsonb(value: Any) -> Any:
    """Return the value as a Python object; parse if it arrived as a string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def _row_to_node(row) -> dict:
    return {
        "id":           row[0],
        "type":         row[1],
        "label":        row[2],
        "summary":      row[3],
        "domain":       row[4],
        "equations":    _parse_jsonb(row[5]),
        "tags":         _parse_jsonb(row[6]),
        "confidence":   row[7],
        "source_refs":  _parse_jsonb(row[8]),
        "cluster_hint": row[9],
        "created_at":   str(row[10]),
        "updated_at":   str(row[11]),
    }


def _row_to_edge(row) -> dict:
    return {
        "id":         row[0],
        "source_id":  row[1],
        "target_id":  row[2],
        "relation":   row[3],
        "rationale":  row[4],
        "weight":     row[5],
        "created_at": str(row[6]),
    }


# ── Write operations ──────────────────────────────────────────────────────────

async def upsert_node(node: dict) -> None:
    """INSERT ON CONFLICT DO UPDATE for kg_nodes."""
    await _ensure_tables()

    sql = sa_text("""
        INSERT INTO kg_nodes
            (id, type, label, summary, domain, equations, tags,
             confidence, source_refs, cluster_hint, updated_at)
        VALUES
            (:id, :type, :label, :summary, :domain,
             CAST(:equations AS jsonb), CAST(:tags AS jsonb),
             :confidence, CAST(:source_refs AS jsonb),
             :cluster_hint, NOW())
        ON CONFLICT (id) DO UPDATE SET
            type         = EXCLUDED.type,
            label        = EXCLUDED.label,
            summary      = EXCLUDED.summary,
            domain       = EXCLUDED.domain,
            equations    = EXCLUDED.equations,
            tags         = EXCLUDED.tags,
            confidence   = EXCLUDED.confidence,
            source_refs  = EXCLUDED.source_refs,
            cluster_hint = EXCLUDED.cluster_hint,
            updated_at   = NOW()
    """)

    params = {
        "id":           node.get("id", ""),
        "type":         node.get("type", ""),
        "label":        node.get("label", ""),
        "summary":      node.get("summary", ""),
        "domain":       node.get("domain", ""),
        "equations":    json.dumps(node.get("equations", [])),
        "tags":         json.dumps(node.get("tags", [])),
        "confidence":   node.get("confidence", 1.0),
        "source_refs":  json.dumps(node.get("source_refs", [])),
        "cluster_hint": node.get("cluster_hint", ""),
    }

    async with AsyncSessionLocal() as session:
        await session.execute(sql, params)
        await session.commit()


async def upsert_edge(edge: dict) -> None:
    """INSERT ON CONFLICT DO UPDATE for kg_edges."""
    await _ensure_tables()

    sql = sa_text("""
        INSERT INTO kg_edges
            (id, source_id, target_id, relation, rationale, weight)
        VALUES
            (:id, :source_id, :target_id, :relation, :rationale, :weight)
        ON CONFLICT (id) DO UPDATE SET
            source_id = EXCLUDED.source_id,
            target_id = EXCLUDED.target_id,
            relation  = EXCLUDED.relation,
            rationale = EXCLUDED.rationale,
            weight    = EXCLUDED.weight
    """)

    # edges from the builder use "source" / "target" keys; store uses source_id / target_id
    params = {
        "id":        edge.get("id", ""),
        "source_id": edge.get("source_id") or edge.get("source", ""),
        "target_id": edge.get("target_id") or edge.get("target", ""),
        "relation":  edge.get("relation", ""),
        "rationale": edge.get("rationale", ""),
        "weight":    edge.get("weight", 1.0),
    }

    async with AsyncSessionLocal() as session:
        await session.execute(sql, params)
        await session.commit()


# ── Read operations ───────────────────────────────────────────────────────────

async def get_graph(
    domain: str | None = None,
    cluster: str | None = None,
    limit: int = 400,
) -> dict:
    """Return nodes (filtered by domain/cluster) and their interconnecting edges."""
    await _ensure_tables()

    # Build the WHERE clause for nodes dynamically
    conditions = []
    params: dict = {"limit": limit}

    if domain:
        conditions.append("domain = :domain")
        params["domain"] = domain
    if cluster:
        conditions.append("cluster_hint = :cluster")
        params["cluster"] = cluster

    where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    node_sql = sa_text(f"""
        SELECT id, type, label, summary, domain, equations, tags,
               confidence, source_refs, cluster_hint, created_at, updated_at
        FROM kg_nodes
        {where_clause}
        ORDER BY updated_at DESC
        LIMIT :limit
    """)

    async with AsyncSessionLocal() as session:
        node_rows = (await session.execute(node_sql, params)).fetchall()

    nodes = [_row_to_node(r) for r in node_rows]
    node_ids = {n["id"] for n in nodes}

    if not node_ids:
        return {"nodes": [], "edges": []}

    # Only return edges where BOTH endpoints are in the node set
    # Use ANY(:ids) with an array cast
    edge_sql = sa_text("""
        SELECT id, source_id, target_id, relation, rationale, weight, created_at
        FROM kg_edges
        WHERE source_id = ANY(:ids) AND target_id = ANY(:ids)
    """)

    async with AsyncSessionLocal() as session:
        edge_rows = (await session.execute(
            edge_sql, {"ids": list(node_ids)}
        )).fetchall()

    edges = [_row_to_edge(r) for r in edge_rows]
    return {"nodes": nodes, "edges": edges}


async def search_nodes(q: str, limit: int = 30) -> list:
    """ILIKE search on label, summary, and tags::text."""
    await _ensure_tables()

    sql = sa_text("""
        SELECT id, type, label, summary, domain, equations, tags,
               confidence, source_refs, cluster_hint, created_at, updated_at
        FROM kg_nodes
        WHERE label   ILIKE :pattern
           OR summary ILIKE :pattern
           OR tags::text ILIKE :pattern
        ORDER BY confidence DESC, updated_at DESC
        LIMIT :limit
    """)

    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            sql, {"pattern": f"%{q}%", "limit": limit}
        )).fetchall()

    return [_row_to_node(r) for r in rows]


async def get_node(node_id: str) -> dict | None:
    """Return a single node dict with an additional 'edges' list."""
    await _ensure_tables()

    node_sql = sa_text("""
        SELECT id, type, label, summary, domain, equations, tags,
               confidence, source_refs, cluster_hint, created_at, updated_at
        FROM kg_nodes
        WHERE id = :node_id
    """)

    edge_sql = sa_text("""
        SELECT id, source_id, target_id, relation, rationale, weight, created_at
        FROM kg_edges
        WHERE source_id = :node_id OR target_id = :node_id
    """)

    async with AsyncSessionLocal() as session:
        node_row = (await session.execute(node_sql, {"node_id": node_id})).fetchone()
        if not node_row:
            return None
        edge_rows = (await session.execute(edge_sql, {"node_id": node_id})).fetchall()

    node = _row_to_node(node_row)
    node["edges"] = [_row_to_edge(r) for r in edge_rows]
    return node


async def delete_node(node_id: str) -> bool:
    """Delete a node and all edges referencing it. Returns True if the node existed."""
    await _ensure_tables()

    async with AsyncSessionLocal() as session:
        # Delete referencing edges first
        await session.execute(
            sa_text("DELETE FROM kg_edges WHERE source_id = :id OR target_id = :id"),
            {"id": node_id},
        )
        result = await session.execute(
            sa_text("DELETE FROM kg_nodes WHERE id = :id"),
            {"id": node_id},
        )
        await session.commit()

    return (result.rowcount or 0) > 0


async def get_stats() -> dict:
    """Return aggregate statistics about the knowledge graph."""
    await _ensure_tables()

    sql = sa_text("""
        SELECT
            (SELECT COUNT(*) FROM kg_nodes)                               AS node_count,
            (SELECT COUNT(*) FROM kg_edges)                               AS edge_count,
            (SELECT COALESCE(json_agg(DISTINCT domain), '[]'::json)
               FROM kg_nodes WHERE domain IS NOT NULL AND domain <> '')   AS domains,
            (SELECT COALESCE(json_agg(DISTINCT relation), '[]'::json)
               FROM kg_edges WHERE relation IS NOT NULL AND relation <> '') AS relation_types
    """)

    async with AsyncSessionLocal() as session:
        row = (await session.execute(sql)).fetchone()

    return {
        "node_count":     row[0] or 0,
        "edge_count":     row[1] or 0,
        "domains":        _parse_jsonb(row[2]) if row[2] else [],
        "relation_types": _parse_jsonb(row[3]) if row[3] else [],
    }
