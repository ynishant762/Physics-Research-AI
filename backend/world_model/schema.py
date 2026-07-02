"""Dataclasses for the Physics World Model entities."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PhysicsConcept:
    name: str
    domain: str
    description: str
    aliases: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5


@dataclass
class PhysicsLaw:
    name: str
    domain: str
    description: str
    equation: str = ""          # LaTeX
    conditions: List[str] = field(default_factory=list)
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)


@dataclass
class PhysicsRelation:
    from_concept: str
    to_concept: str
    relation_type: str          # derivation|application|contradiction|generalization|specialization|analogy
    description: str
    strength: float = 0.5
    source: str = "seed"


@dataclass
class PhysicsHypothesis:
    title: str
    hypothesis: str
    concepts: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    plausibility: Optional[float] = None
    novelty_score: Optional[float] = None
    status: str = "generated"   # generated|validated|refuted
    evidence: List[Dict[str, Any]] = field(default_factory=list)
