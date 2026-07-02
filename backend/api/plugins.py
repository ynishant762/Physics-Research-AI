"""Plugin Architecture API (Phase 24)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from plugins.registry import get_plugin_registry
from plugins.sdk import PluginType

router = APIRouter()


class InstallRequest(BaseModel):
    module_path: str = Field(..., min_length=1)


class ExecuteRequest(BaseModel):
    input_data: Any = None
    config: Dict[str, Any] = Field(default_factory=dict)
    context: Dict[str, Any] = Field(default_factory=dict)


@router.get("/")
async def list_plugins(
    plugin_type: Optional[str] = None,
) -> Dict[str, Any]:
    pt = None
    if plugin_type:
        try:
            pt = PluginType(plugin_type)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Unknown plugin_type {plugin_type!r}")
    metas = get_plugin_registry().list(plugin_type=pt)
    return {"plugins": [m.to_dict() for m in metas], "total": len(metas)}


@router.get("/stats")
async def plugin_stats() -> Dict[str, Any]:
    return get_plugin_registry().stats()


@router.get("/types")
async def list_types() -> Dict[str, Any]:
    return {"types": [t.value for t in PluginType]}


@router.get("/{name}")
async def get_plugin(name: str) -> Dict[str, Any]:
    cls = get_plugin_registry().get(name)
    if cls is None:
        raise HTTPException(status_code=404, detail=f"Plugin {name!r} not found")
    return cls.metadata().to_dict()


@router.post("/install")
async def install_plugin(body: InstallRequest) -> Dict[str, Any]:
    names = get_plugin_registry().install(body.module_path)
    if not names:
        raise HTTPException(status_code=400, detail=f"No plugins found in {body.module_path!r}")
    return {"installed": names, "count": len(names)}


@router.delete("/{name}")
async def unregister_plugin(name: str) -> Dict[str, Any]:
    removed = get_plugin_registry().unregister(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Plugin {name!r} not found")
    return {"unregistered": True, "name": name}


@router.post("/{name}/execute")
async def execute_plugin(name: str, body: ExecuteRequest) -> Dict[str, Any]:
    try:
        instance = await get_plugin_registry().instantiate(name, body.config)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Plugin {name!r} not found")
    result = await instance.execute(body.input_data, body.context or {})
    return {"result": result, "plugin": name}


@router.get("/{name}/health")
async def plugin_health(name: str) -> Dict[str, Any]:
    try:
        instance = await get_plugin_registry().instantiate(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Plugin {name!r} not found")
    return instance.health_check()
