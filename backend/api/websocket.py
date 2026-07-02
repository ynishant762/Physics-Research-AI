"""WebSocket connection manager with per-event telemetry."""

import json
import time
from typing import Any, Dict
from fastapi import WebSocket
from loguru import logger
from monitoring.telemetry import get_metrics


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        registry = get_metrics()
        await registry.increment("ws.connections_total")
        logger.info(f"[ws] {client_id} connected (active: {len(self.active_connections)})")

    def disconnect(self, client_id: str):
        self.active_connections.pop(client_id, None)
        logger.info(f"[ws] {client_id} disconnected (remaining: {len(self.active_connections)})")

    async def send(self, client_id: str, message: Dict[str, Any]):
        ws = self.active_connections.get(client_id)
        if not ws:
            return
        t0 = time.monotonic()
        try:
            await ws.send_text(json.dumps(message))
            duration_ms = (time.monotonic() - t0) * 1000
            registry = get_metrics()
            event_type = message.get("type", "unknown")
            await registry.record("ws.send_duration_ms", duration_ms, event=event_type)
            await registry.increment("ws.messages_sent", event=event_type)
        except Exception as e:
            logger.warning(f"[ws] send to {client_id} failed: {e}")
            registry = get_metrics()
            await registry.increment("ws.send_errors")
            self.disconnect(client_id)

    async def broadcast(self, message: Dict[str, Any]):
        for client_id in list(self.active_connections):
            await self.send(client_id, message)

    async def send_agent_update(
        self,
        client_id: str,
        agent: str,
        status: str,
        message: str,
        data: Any = None,
    ):
        """Emit a structured agent lifecycle event to the frontend."""
        registry = get_metrics()
        await registry.increment("ws.agent_updates", agent=agent, status=status)
        await self.send(client_id, {
            "type": "agent_update",
            "agent": agent,
            "status": status,   # running | done | error
            "message": message,
            "data": data,
        })

    async def send_stream_token(self, client_id: str, token: str, done: bool = False):
        """Emit a streaming token (used by ReportWriterAgent)."""
        await self.send(client_id, {
            "type": "stream_token",
            "token": token,
            "done": done,
        })
        registry = get_metrics()
        await registry.increment("ws.stream_tokens_sent")

    async def send_progress(self, client_id: str, step: str, progress: int, total: int):
        """Emit a pipeline progress update."""
        await self.send(client_id, {
            "type": "progress",
            "step": step,
            "progress": progress,
            "total": total,
        })
