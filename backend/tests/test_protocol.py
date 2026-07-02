"""Tests for Phase 19 — Agent Communication Protocol."""

import asyncio
import uuid
from datetime import datetime, timezone

import pytest

from protocol.message import (
    AgentMessage, Citation, MessageArtifact, MessageType,
)
from protocol.bus import MessageBus, get_bus
from protocol.replay import ReplayDebugger


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _make_msg(
    src="AgentA",
    dst="AgentB",
    msg_type=MessageType.REQUEST,
    payload=None,
    parent=None,
    request_id=None,
) -> AgentMessage:
    return AgentMessage(
        request_id=request_id or str(uuid.uuid4()),
        source_agent=src,
        destination_agent=dst,
        message_type=msg_type,
        payload=payload or {"text": "hello"},
        parent_request_id=parent,
    )


# ──────────────────────────────────────────────
# AgentMessage
# ──────────────────────────────────────────────

class TestAgentMessage:
    def test_creation_defaults(self):
        msg = _make_msg()
        assert msg.source_agent == "AgentA"
        assert msg.destination_agent == "AgentB"
        assert isinstance(msg.timestamp, str)
        assert msg.confidence == 1.0
        assert msg.citations == []
        assert msg.artifacts == []

    def test_to_dict_roundtrip(self):
        msg = _make_msg(payload={"key": "value"})
        d = msg.to_dict()
        assert d["source_agent"] == "AgentA"
        assert d["payload"] == {"key": "value"}
        restored = AgentMessage.from_dict(d)
        assert restored.request_id == msg.request_id
        assert restored.payload == msg.payload
        assert restored.message_type == msg.message_type

    def test_from_dict_message_type_string(self):
        msg = _make_msg()
        d = msg.to_dict()
        d["message_type"] = "response"
        restored = AgentMessage.from_dict(d)
        assert restored.message_type == MessageType.RESPONSE

    def test_citations_serialized(self):
        cit = Citation(paper_id="p1", title="Quantum", authors=["Alice"], year=2020)
        msg = _make_msg()
        msg.citations = [cit]
        d = msg.to_dict()
        assert len(d["citations"]) == 1
        assert d["citations"][0]["paper_id"] == "p1"

    def test_artifacts_serialized(self):
        art = MessageArtifact(artifact_id="a1", artifact_type="summary", content="text", metadata={})
        msg = _make_msg()
        msg.artifacts = [art]
        d = msg.to_dict()
        assert d["artifacts"][0]["artifact_id"] == "a1"

    def test_parent_request_id(self):
        parent_id = str(uuid.uuid4())
        msg = _make_msg(parent=parent_id)
        assert msg.parent_request_id == parent_id
        d = msg.to_dict()
        assert d["parent_request_id"] == parent_id

    def test_message_type_in_dict_is_string(self):
        msg = _make_msg(msg_type=MessageType.EVENT)
        d = msg.to_dict()
        assert d["message_type"] == "event"


# ──────────────────────────────────────────────
# MessageType enum
# ──────────────────────────────────────────────

class TestMessageType:
    def test_all_types_exist(self):
        for name in ["REQUEST", "RESPONSE", "EVENT", "ERROR", "ARTIFACT"]:
            assert hasattr(MessageType, name)

    def test_value_strings(self):
        assert MessageType.REQUEST.value == "request"
        assert MessageType.RESPONSE.value == "response"
        assert MessageType.EVENT.value == "event"


# ──────────────────────────────────────────────
# MessageBus
# ──────────────────────────────────────────────

class TestMessageBus:
    def setup_method(self):
        self.bus = MessageBus()

    @pytest.mark.asyncio
    async def test_publish_to_subscriber(self):
        q = self.bus.subscribe("AgentB")
        msg = _make_msg(dst="AgentB")
        await self.bus.publish(msg)
        received = await asyncio.wait_for(q.get(), timeout=1.0)
        assert received.request_id == msg.request_id

    @pytest.mark.asyncio
    async def test_publish_broadcast_empty_destination(self):
        # Empty destination triggers broadcast to all subscribers
        q1 = self.bus.subscribe("AgentA")
        q2 = self.bus.subscribe("AgentB")
        msg = _make_msg(dst="")  # empty string = broadcast
        await self.bus.publish(msg)
        r1 = await asyncio.wait_for(q1.get(), timeout=1.0)
        r2 = await asyncio.wait_for(q2.get(), timeout=1.0)
        assert r1.request_id == r2.request_id == msg.request_id

    @pytest.mark.asyncio
    async def test_unsubscribe(self):
        self.bus.subscribe("AgentX")
        self.bus.unsubscribe("AgentX")
        assert "AgentX" not in self.bus._subscribers

    @pytest.mark.asyncio
    async def test_history_stored(self):
        msg = _make_msg()
        await self.bus.publish(msg)
        history = self.bus.get_history(request_id=msg.request_id)
        assert len(history) == 1
        assert history[0].request_id == msg.request_id

    @pytest.mark.asyncio
    async def test_history_filter_agent(self):
        msg1 = _make_msg(src="Alpha", dst="Beta")
        msg2 = _make_msg(src="Gamma", dst="Delta")
        await self.bus.publish(msg1)
        await self.bus.publish(msg2)
        result = self.bus.get_history(agent="Alpha")
        assert all(m.source_agent == "Alpha" or m.destination_agent == "Alpha" for m in result)

    @pytest.mark.asyncio
    async def test_history_limit(self):
        for i in range(10):
            await self.bus.publish(_make_msg())
        limited = self.bus.get_history(limit=5)
        assert len(limited) <= 5

    @pytest.mark.asyncio
    async def test_stats(self):
        await self.bus.publish(_make_msg())
        s = self.bus.stats()
        assert s["history_size"] >= 1
        assert "subscribers" in s
        assert "subscriber_count" in s

    @pytest.mark.asyncio
    async def test_no_subscriber_no_error(self):
        msg = _make_msg(dst="Nonexistent")
        await self.bus.publish(msg)  # should not raise

    def test_subscribe_returns_queue(self):
        q = self.bus.subscribe("AgentZ")
        assert isinstance(q, asyncio.Queue)

    def test_subscribe_same_agent_returns_same_queue(self):
        q1 = self.bus.subscribe("AgentZ")
        q2 = self.bus.subscribe("AgentZ")
        assert q1 is q2

    def test_get_bus_singleton(self):
        b1 = get_bus()
        b2 = get_bus()
        assert b1 is b2


# ──────────────────────────────────────────────
# ReplayDebugger
# ──────────────────────────────────────────────

class TestReplayDebugger:
    """ReplayDebugger uses the global get_bus() singleton internally."""

    def setup_method(self):
        # Use the global bus so debugger can see messages
        self.bus = get_bus()
        self.debugger = ReplayDebugger()

    @pytest.mark.asyncio
    async def test_replay_request(self):
        rid = str(uuid.uuid4())
        msg = _make_msg(request_id=rid)
        await self.bus.publish(msg)
        result = self.debugger.replay_request(rid)
        assert len(result) >= 1
        assert any(m.request_id == rid for m in result)

    @pytest.mark.asyncio
    async def test_trace_chain(self):
        parent_id = str(uuid.uuid4())
        child_id = str(uuid.uuid4())
        parent_msg = _make_msg(request_id=parent_id)
        child_msg = _make_msg(request_id=child_id, parent=parent_id)
        await self.bus.publish(parent_msg)
        await self.bus.publish(child_msg)
        chain = self.debugger.trace_chain(parent_id)
        request_ids = {m.request_id for m in chain}
        assert parent_id in request_ids

    @pytest.mark.asyncio
    async def test_get_agent_messages(self):
        unique_src = f"UniqueAgent_{uuid.uuid4().hex[:8]}"
        msg = _make_msg(src=unique_src)
        await self.bus.publish(msg)
        msgs = self.debugger.get_agent_messages(unique_src)
        assert any(m.source_agent == unique_src for m in msgs)

    @pytest.mark.asyncio
    async def test_message_stats(self):
        await self.bus.publish(_make_msg())
        stats = self.debugger.message_stats()
        # Returns bus.stats() which has history_size
        assert "history_size" in stats or "subscriber_count" in stats
