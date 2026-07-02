"""Artifact Repository API (Phase 20)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from artifacts.repository import get_artifact_repo
from artifacts.types import ArtifactType

router = APIRouter()


class CreateArtifactRequest(BaseModel):
    artifact_type: str = Field(..., description="ArtifactType enum value")
    name: str = Field(..., min_length=1, max_length=500)
    content: Any = None
    description: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    agent: str = ""
    tags: List[str] = Field(default_factory=list)
    project_id: Optional[str] = None
    request_id: Optional[str] = None


class UpdateArtifactRequest(BaseModel):
    content: Any = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    agent: str = ""


def _parse_type(t: str) -> ArtifactType:
    try:
        return ArtifactType(t)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown artifact_type {t!r}")


@router.post("/")
async def create_artifact(body: CreateArtifactRequest) -> Dict[str, Any]:
    atype = _parse_type(body.artifact_type)
    record = await get_artifact_repo().create(
        artifact_type=atype,
        name=body.name,
        content=body.content,
        description=body.description,
        metadata=body.metadata,
        agent=body.agent,
        tags=body.tags,
        project_id=body.project_id,
        request_id=body.request_id,
    )
    return record.to_dict()


@router.get("/stats")
async def artifact_stats() -> Dict[str, Any]:
    return get_artifact_repo().stats()


@router.get("/")
async def list_artifacts(
    artifact_type: Optional[str] = Query(None),
    project_id: Optional[str] = Query(None),
    tags: Optional[str] = Query(None, description="Comma-separated tags"),
    limit: int = Query(100, ge=1, le=500),
) -> Dict[str, Any]:
    atype = _parse_type(artifact_type) if artifact_type else None
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    records = await get_artifact_repo().list(
        artifact_type=atype,
        project_id=project_id,
        tags=tag_list,
        limit=limit,
    )
    return {"artifacts": [r.to_dict() for r in records], "total": len(records)}


@router.get("/{artifact_id}")
async def get_artifact(artifact_id: str) -> Dict[str, Any]:
    record = await get_artifact_repo().get(artifact_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id!r} not found")
    return record.to_dict()


@router.put("/{artifact_id}")
async def update_artifact(artifact_id: str, body: UpdateArtifactRequest) -> Dict[str, Any]:
    try:
        record = await get_artifact_repo().update(
            artifact_id=artifact_id,
            content=body.content,
            metadata=body.metadata,
            agent=body.agent,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id!r} not found")
    return record.to_dict()


@router.delete("/{artifact_id}")
async def delete_artifact(artifact_id: str) -> Dict[str, Any]:
    deleted = await get_artifact_repo().delete(artifact_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Artifact {artifact_id!r} not found")
    return {"deleted": True, "artifact_id": artifact_id}


@router.get("/{artifact_id}/versions/{version}")
async def get_artifact_version(artifact_id: str, version: int) -> Dict[str, Any]:
    v = await get_artifact_repo().get_version(artifact_id, version)
    if v is None:
        raise HTTPException(
            status_code=404,
            detail=f"Artifact {artifact_id!r} version {version} not found",
        )
    return v.to_dict()
