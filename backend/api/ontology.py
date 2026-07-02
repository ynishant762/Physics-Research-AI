"""Physics Ontology API (Phase 22)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ontology.models import NodeType, OntologyNode, OntologyRelation, RelationType
from ontology.ontology import get_ontology

import uuid

router = APIRouter()


class AddNodeRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=500)
    node_type: str
    description: str = ""
    aliases: List[str] = Field(default_factory=list)
    properties: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)


class AddRelationRequest(BaseModel):
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    relation_type: str
    description: str = ""
    strength: float = Field(1.0, ge=0.0, le=1.0)


def _parse_node_type(t: str) -> NodeType:
    try:
        return NodeType(t)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown node_type {t!r}")


def _parse_relation_type(t: str) -> RelationType:
    try:
        return RelationType(t)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown relation_type {t!r}")


@router.get("/stats")
async def ontology_stats() -> Dict[str, Any]:
    return get_ontology().stats()


@router.get("/types")
async def list_types() -> Dict[str, Any]:
    return {
        "node_types": [t.value for t in NodeType],
        "relation_types": [t.value for t in RelationType],
    }


@router.get("/nodes")
async def list_nodes(
    node_type: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
) -> Dict[str, Any]:
    onto = get_ontology()
    if search:
        nt = _parse_node_type(node_type) if node_type else None
        nodes = onto.search(search, node_type=nt, limit=limit)
    else:
        nodes = list(onto._nodes.values())
        if node_type:
            nt = _parse_node_type(node_type)
            nodes = [n for n in nodes if n.node_type == nt]
        nodes = nodes[:limit]
    return {"nodes": [n.to_dict() for n in nodes], "total": len(nodes)}


@router.get("/nodes/{node_id}")
async def get_node(node_id: str) -> Dict[str, Any]:
    onto = get_ontology()
    node = onto.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Node {node_id!r} not found")
    relations = onto.get_relations(node_id)
    return {**node.to_dict(), "relations": [r.to_dict() for r in relations]}


@router.post("/nodes")
async def add_node(body: AddNodeRequest) -> Dict[str, Any]:
    nt = _parse_node_type(body.node_type)
    node_id = body.name.lower().replace(" ", "_").replace("-", "_")
    node = OntologyNode(
        node_id=node_id,
        name=body.name,
        node_type=nt,
        description=body.description,
        aliases=body.aliases,
        properties=body.properties,
        tags=body.tags,
    )
    get_ontology().add_node(node)
    return node.to_dict()


@router.post("/relations")
async def add_relation(body: AddRelationRequest) -> Dict[str, Any]:
    rt = _parse_relation_type(body.relation_type)
    onto = get_ontology()
    if onto.get_node(body.source_id) is None:
        raise HTTPException(status_code=404, detail=f"Source node {body.source_id!r} not found")
    if onto.get_node(body.target_id) is None:
        raise HTTPException(status_code=404, detail=f"Target node {body.target_id!r} not found")
    relation = OntologyRelation(
        relation_id=str(uuid.uuid4()),
        source_id=body.source_id,
        target_id=body.target_id,
        relation_type=rt,
        description=body.description,
        strength=body.strength,
    )
    get_ontology().add_relation(relation)
    return relation.to_dict()


@router.get("/search")
async def search_ontology(
    q: str = Query(..., min_length=1),
    node_type: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
) -> Dict[str, Any]:
    nt = _parse_node_type(node_type) if node_type else None
    nodes = get_ontology().search(q, node_type=nt, limit=limit)
    return {"results": [n.to_dict() for n in nodes], "total": len(nodes)}


@router.get("/path")
async def get_path(
    source: str = Query(...),
    target: str = Query(...),
) -> Dict[str, Any]:
    path = get_ontology().get_path(source, target)
    if path is None:
        return {"found": False, "source": source, "target": target, "path": []}
    return {"found": True, "source": source, "target": target, "path": path, "length": len(path)}


@router.get("/neighborhood/{node_id}")
async def get_neighborhood(
    node_id: str,
    depth: int = Query(1, ge=1, le=3),
) -> Dict[str, Any]:
    onto = get_ontology()
    if onto.get_node(node_id) is None:
        raise HTTPException(status_code=404, detail=f"Node {node_id!r} not found")
    return onto.get_neighborhood(node_id, depth=depth)
