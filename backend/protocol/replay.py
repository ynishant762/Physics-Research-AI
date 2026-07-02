"""Message replay and debugging utilities (Phase 19)."""

from __future__ import annotations

from typing import Dict, List, Optional

from protocol.bus import get_bus
from protocol.message import AgentMessage


class ReplayDebugger:
    """Inspects and replays messages from the bus history."""

    def replay_request(self, request_id: str) -> List[AgentMessage]:
        """Return all messages belonging to a request chain."""
        return get_bus().get_history(request_id=request_id, limit=1000)

    def trace_chain(self, request_id: str) -> List[AgentMessage]:
        """Follow parent_request_id links to reconstruct full chain."""
        seen: set[str] = set()
        result: List[AgentMessage] = []
        queue = [request_id]
        while queue:
            rid = queue.pop(0)
            if rid in seen:
                continue
            seen.add(rid)
            msgs = get_bus().get_history(request_id=rid, limit=1000)
            result.extend(msgs)
            for m in msgs:
                if m.parent_request_id and m.parent_request_id not in seen:
                    queue.append(m.parent_request_id)
        result.sort(key=lambda m: m.timestamp)
        return result

    def get_agent_messages(
        self, agent_name: str, limit: int = 50
    ) -> List[AgentMessage]:
        return get_bus().get_history(agent=agent_name, limit=limit)

    def message_stats(self) -> Dict:
        return get_bus().stats()
