"""Discovery engine — hypothesis generation, frontier detection, cross-domain bridging."""

from discovery.hypothesis_generator import HypothesisGenerator, get_generator
from discovery.frontier_detector import FrontierDetector, get_detector
from discovery.discovery_engine import DiscoveryEngine, get_engine

__all__ = [
    "HypothesisGenerator", "get_generator",
    "FrontierDetector", "get_detector",
    "DiscoveryEngine", "get_engine",
]
