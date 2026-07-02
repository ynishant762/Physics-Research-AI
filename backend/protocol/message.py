"""Standardized inter-agent message format (Phase 19)."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class MessageType(str, Enum):
    REQUEST = "request"
    RESPONSE = "response"
    EVENT = "event"
    ERROR = "error"
    ARTIFACT = "artifact"


@dataclass
class Citation:
    paper_id: str
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    relevance: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "relevance": self.relevance,
        }


@dataclass
class MessageArtifact:
    artifact_id: str
    artifact_type: str
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass
class AgentMessage:
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_agent: str = ""
    destination_agent: str = ""
    message_type: MessageType = MessageType.REQUEST
    payload: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    citations: List[Citation] = field(default_factory=list)
    artifacts: List[MessageArtifact] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parent_request_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "source_agent": self.source_agent,
            "destination_agent": self.destination_agent,
            "message_type": self.message_type.value,
            "payload": self.payload,
            "metadata": self.metadata,
            "confidence": self.confidence,
            "citations": [c.to_dict() for c in self.citations],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "timestamp": self.timestamp,
            "parent_request_id": self.parent_request_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentMessage":
        return cls(
            request_id=d.get("request_id", str(uuid.uuid4())),
            source_agent=d.get("source_agent", ""),
            destination_agent=d.get("destination_agent", ""),
            message_type=MessageType(d.get("message_type", "request")),
            payload=d.get("payload"),
            metadata=d.get("metadata", {}),
            confidence=d.get("confidence", 1.0),
            citations=[
                Citation(**c) for c in d.get("citations", [])
            ],
            artifacts=[
                MessageArtifact(**a) for a in d.get("artifacts", [])
            ],
            timestamp=d.get("timestamp", datetime.now(timezone.utc).isoformat()),
            parent_request_id=d.get("parent_request_id"),
        )
