"""Protocol API — message history inspection and bus management (Phase 19)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from protocol.bus import get_bus
from protocol.message import AgentMessage, MessageType
from protocol.replay import ReplayDebugger

router = APIRouter()
debugger = ReplayDebugger()


class PublishRequest(BaseModel):
    source_agent: str = Field(..., min_length=1)
    destination_agent: str = ""
    message_type: str = "event"
    payload: Any = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)


@router.get("/history")
async def list_history(
    agent: Optional[str] = Query(None),
    request_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
) -> Dict[str, Any]:
    """List recent messages from the bus history."""
    msgs = get_bus().get_history(request_id=request_id, agent=agent, limit=limit)
    return {"messages": [m.to_dict() for m in msgs], "total": len(msgs)}


@router.get("/history/{request_id}")
async def get_request_chain(request_id: str) -> Dict[str, Any]:
    """Return the full message chain for a request_id."""
    msgs = debugger.replay_request(request_id)
    if not msgs:
        raise HTTPException(status_code=404, detail=f"No messages for request_id {request_id!r}")
    return {
        "request_id": request_id,
        "messages": [m.to_dict() for m in msgs],
        "count": len(msgs),
    }


@router.get("/stats")
async def bus_stats() -> Dict[str, Any]:
    """Return message bus statistics."""
    return get_bus().stats()


@router.post("/publish")
async def publish_message(body: PublishRequest) -> Dict[str, Any]:
    """Publish a test message to the bus (dev/debug only)."""
    try:
        msg_type = MessageType(body.message_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown message_type {body.message_type!r}")
    msg = AgentMessage(
        source_agent=body.source_agent,
        destination_agent=body.destination_agent,
        message_type=msg_type,
        payload=body.payload,
        confidence=body.confidence,
    )
    await get_bus().publish(msg)
    return {"published": True, "request_id": msg.request_id}


@router.get("/agents")
async def list_subscribed_agents() -> Dict[str, Any]:
    """List agents currently subscribed to the bus."""
    stats = get_bus().stats()
    return {"agents": stats["subscribers"], "count": stats["subscriber_count"]}
