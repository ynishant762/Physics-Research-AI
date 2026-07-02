"""Score calibration utilities for reranker outputs.

Two-step pipeline used by all rerankers:
  1. min_max_normalize  — maps raw scores (arbitrary range) → [0, 1]
  2. sigmoid_calibrate  — soft-clips extreme values; keeps mid-range linear

Confidence estimation reflects how spread-out the scores are: a tight cluster
means the reranker cannot distinguish documents well (low confidence); a wide
spread means it can (high confidence per-document).
"""

import math
from typing import List


def min_max_normalize(scores: List[float]) -> List[float]:
    """Linear rescale to [0, 1]. Returns [0.5, …] when all scores are equal."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    spread = hi - lo
    if spread < 1e-9:
        return [0.5] * len(scores)
    return [(s - lo) / spread for s in scores]


def sigmoid_calibrate(
    scores: List[float],
    shift: float = 0.5,
    scale: float = 8.0,
) -> List[float]:
    """
    Map each score to (0, 1) via σ(scale * (x − shift)).

    With the defaults (shift=0.5, scale=8):
      • 0.5 → 0.50   (neutral)
      • 0.7 → 0.88   (clearly relevant)
      • 0.3 → 0.12   (clearly not relevant)
    """
    return [1.0 / (1.0 + math.exp(-scale * (s - shift))) for s in scores]


def calibrate(scores: List[float]) -> List[float]:
    """Full two-step calibration: min-max then sigmoid. Input range is arbitrary."""
    return sigmoid_calibrate(min_max_normalize(scores))


def batch_confidence(calibrated_scores: List[float]) -> List[float]:
    """
    Per-document confidence from score spread.

    Logic: a document's confidence = how far its calibrated score is from the
    batch mean, normalised to [0, 1]. When all scores are equal the reranker
    has no discriminating power → everyone gets 0.5 confidence. When scores
    are spread apart the top-ranked document gets confidence ≈ 1.0.
    """
    if not calibrated_scores:
        return []
    mean = sum(calibrated_scores) / len(calibrated_scores)
    max_dev = max(abs(s - mean) for s in calibrated_scores)
    if max_dev < 1e-6:
        return [0.5] * len(calibrated_scores)
    return [min(1.0, abs(s - mean) / max_dev) for s in calibrated_scores]
