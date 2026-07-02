"""Physics ontology data models (Phase 22)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class NodeType(str, Enum):
    THEORY = "theory"
    EQUATION = "equation"
    EXPERIMENT = "experiment"
    CONSTANT = "constant"
    PARTICLE = "particle"
    ASTRONOMICAL_OBJECT = "astronomical_object"
    MATHEMATICAL_CONCEPT = "mathematical_concept"
    PHENOMENON = "phenomenon"
    FIELD = "field"


class RelationType(str, Enum):
    DERIVES_FROM = "derives_from"
    CONTRADICTS = "contradicts"
    EXTENDS = "extends"
    PROVES = "proves"
    APPROXIMATES = "approximates"
    MEASURES = "measures"
    VALIDATED_BY = "validated_by"
    RELATED_TO = "related_to"
    PART_OF = "part_of"
    DISCOVERED_BY = "discovered_by"


@dataclass
class OntologyNode:
    node_id: str
    name: str
    node_type: NodeType
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "node_type": self.node_type.value,
            "description": self.description,
            "aliases": self.aliases,
            "properties": self.properties,
            "tags": self.tags,
        }


@dataclass
class OntologyRelation:
    relation_id: str
    source_id: str
    target_id: str
    relation_type: RelationType
    description: str = ""
    strength: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type.value,
            "description": self.description,
            "strength": self.strength,
            "metadata": self.metadata,
        }
