"""In-memory async message bus with replay support (Phase 19)."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Dict, List, Optional

from loguru import logger

from protocol.message import AgentMessage


class MessageBus:
    """
    Pub/sub bus for agent-to-agent communication.
    All messages are stored in a bounded history deque for replay.
    """

    def __init__(self, max_history: int = 10_000) -> None:
        self._subscribers: Dict[str, asyncio.Queue] = {}
        self._history: deque[AgentMessage] = deque(maxlen=max_history)

    async def publish(self, msg: AgentMessage) -> None:
        """Broadcast message to all subscribers and append to history."""
        self._history.append(msg)
        dest = msg.destination_agent
        if dest and dest in self._subscribers:
            await self._subscribers[dest].put(msg)
        elif not dest:
            for q in self._subscribers.values():
                await q.put(msg)
        logger.debug(
            f"[bus] {msg.source_agent} → {msg.destination_agent or '*'} "
            f"({msg.message_type}) req={msg.request_id[:8]}"
        )

    def subscribe(self, agent_name: str) -> asyncio.Queue:
        """Subscribe an agent to incoming messages. Returns its queue."""
        if agent_name not in self._subscribers:
            self._subscribers[agent_name] = asyncio.Queue()
        return self._subscribers[agent_name]

    def unsubscribe(self, agent_name: str) -> None:
        self._subscribers.pop(agent_name, None)

    def get_history(
        self,
        request_id: Optional[str] = None,
        agent: Optional[str] = None,
        limit: int = 200,
    ) -> List[AgentMessage]:
        msgs = list(self._history)
        if request_id:
            msgs = [m for m in msgs if m.request_id == request_id]
        if agent:
            msgs = [
                m for m in msgs
                if m.source_agent == agent or m.destination_agent == agent
            ]
        return msgs[-limit:]

    def stats(self) -> dict:
        return {
            "history_size": len(self._history),
            "max_history": self._history.maxlen,
            "subscriber_count": len(self._subscribers),
            "subscribers": list(self._subscribers.keys()),
        }


_bus: Optional[MessageBus] = None


def get_bus() -> MessageBus:
    global _bus
    if _bus is None:
        _bus = MessageBus()
    return _bus
