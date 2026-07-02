"""Scientific verification layer — claim extraction, consistency checks, cross-referencing."""

from verification.claim_extractor import ClaimExtractor, get_extractor
from verification.consistency_checker import ConsistencyChecker, get_checker
from verification.cross_referencer import CrossReferencer, get_cross_referencer
from verification.verifier import VerificationEngine, get_engine

__all__ = [
    "ClaimExtractor", "get_extractor",
    "ConsistencyChecker", "get_checker",
    "CrossReferencer", "get_cross_referencer",
    "VerificationEngine", "get_engine",
]
