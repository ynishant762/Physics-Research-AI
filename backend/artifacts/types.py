"""Artifact type definitions (Phase 20)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class ArtifactType(str, Enum):
    SUMMARY = "summary"
    REFERENCE_LIST = "reference_list"
    LITERATURE_REVIEW = "literature_review"
    SYMBOLIC_EXPRESSION = "symbolic_expression"
    DERIVATION = "derivation"
    EQUATION = "equation"
    SIMULATION_OUTPUT = "simulation_output"
    SIMULATION_GRAPH = "simulation_graph"
    VERIFICATION_REPORT = "verification_report"
    LESSON_PLAN = "lesson_plan"
    EXERCISE = "exercise"
    LEARNING_PATH = "learning_path"
    RAW_DATA = "raw_data"
    ANNOTATION = "annotation"
    HYPOTHESIS = "hypothesis"


@dataclass
class ArtifactVersion:
    version: int
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    created_by: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "created_by": self.created_by,
        }


@dataclass
class ArtifactRecord:
    artifact_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    artifact_type: ArtifactType = ArtifactType.RAW_DATA
    name: str = ""
    description: str = ""
    versions: List[ArtifactVersion] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    project_id: Optional[str] = None
    request_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def current_version(self) -> Optional[ArtifactVersion]:
        return self.versions[-1] if self.versions else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type.value,
            "name": self.name,
            "description": self.description,
            "version_count": len(self.versions),
            "current_version": self.current_version.to_dict() if self.current_version else None,
            "versions": [v.to_dict() for v in self.versions],
            "tags": self.tags,
            "project_id": self.project_id,
            "request_id": self.request_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
