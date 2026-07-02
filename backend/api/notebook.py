"""Research Notebook API (Phase 23)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from notebook.notebook import EntryType, get_notebook

router = APIRouter()


class AddEntryRequest(BaseModel):
    entry_type: str
    title: str = Field("", max_length=1000)
    content: str = Field(..., min_length=1)
    project_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    references: List[str] = Field(default_factory=list)
    parent_entry_id: Optional[str] = None


class UpdateEntryRequest(BaseModel):
    content: Optional[str] = None
    tags: Optional[List[str]] = None


def _parse_type(t: str) -> EntryType:
    try:
        return EntryType(t)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown entry_type {t!r}. Valid: {[e.value for e in EntryType]}")


@router.post("/entries", status_code=201)
async def add_entry(body: AddEntryRequest) -> Dict[str, Any]:
    et = _parse_type(body.entry_type)
    entry = await get_notebook().add_entry(
        entry_type=et,
        title=body.title,
        content=body.content,
        project_id=body.project_id,
        tags=body.tags,
        metadata=body.metadata,
        references=body.references,
        parent_entry_id=body.parent_entry_id,
    )
    return entry.to_dict()


@router.get("/entries")
async def search_entries(
    query: Optional[str] = Query(None),
    entry_type: Optional[str] = Query(None),
    project_id: Optional[str] = Query(None),
    tags: Optional[str] = Query(None, description="Comma-separated"),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    et = _parse_type(entry_type) if entry_type else None
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    entries = await get_notebook().search(
        query=query,
        entry_type=et,
        project_id=project_id,
        tags=tag_list,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
    return {"entries": [e.to_dict() for e in entries], "total": len(entries)}


@router.get("/entries/{entry_id}")
async def get_entry(entry_id: str) -> Dict[str, Any]:
    entry = await get_notebook().get_entry(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id!r} not found")
    return entry.to_dict()


@router.put("/entries/{entry_id}")
async def update_entry(entry_id: str, body: UpdateEntryRequest) -> Dict[str, Any]:
    entry = await get_notebook().update_entry(entry_id, content=body.content, tags=body.tags)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id!r} not found")
    return entry.to_dict()


@router.delete("/entries/{entry_id}")
async def archive_entry(entry_id: str) -> Dict[str, Any]:
    ok = await get_notebook().archive(entry_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id!r} not found")
    return {"archived": True, "entry_id": entry_id}


@router.get("/entries/{entry_id}/related")
async def get_related(entry_id: str) -> Dict[str, Any]:
    related = await get_notebook().get_related(entry_id)
    return {"related": [e.to_dict() for e in related], "count": len(related)}


@router.get("/projects/{project_id}/entries")
async def get_project_entries(project_id: str) -> Dict[str, Any]:
    entries = await get_notebook().get_by_project(project_id)
    return {"entries": [e.to_dict() for e in entries], "total": len(entries)}


@router.get("/stats")
async def notebook_stats(project_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    return await get_notebook().stats(project_id=project_id)


@router.get("/types")
async def list_types() -> Dict[str, Any]:
    return {"types": [t.value for t in EntryType]}
