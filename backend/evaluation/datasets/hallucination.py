"""Hallucination detection benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_hallucination_dataset() -> List[BenchmarkItem]:
    """
    Each item: question = generated content, expected_answer = expected risk level (low/medium/high).
    metadata['paper_count'] simulates how many grounding papers exist.
    Scorer uses hallucination_risk_score() from evaluation.metrics.
    """
    return [
        BenchmarkItem("hal_001",
            "The speed of light c = 299,792,458 m/s is a fundamental constant in Maxwell's equations. [Smith, 2020] [Jones, 2019]",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 10, "word_count": 25}, ["hallucination"]),
        BenchmarkItem("hal_002",
            "Quantum gravity resolves the black hole information paradox through holographic entanglement entropy, " +
            "as shown by numerous calculations in the AdS/CFT correspondence framework. [Maldacena, 1997] [Hawking, 2005]",
            "medium",
            "medium", "hallucination_detection",
            {"paper_count": 5, "word_count": 35}, ["hallucination"]),
        BenchmarkItem("hal_003",
            " ".join(["The Grand Unified Theory predicts proton decay at rates far beyond current experimental sensitivity."] * 20),
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 1, "word_count": 260}, ["hallucination"]),
        BenchmarkItem("hal_004",
            "E = mc² (Einstein, 1905). This equation demonstrates mass-energy equivalence.",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 8, "word_count": 14}, ["hallucination"]),
        BenchmarkItem("hal_005",
            " ".join(["String theory with 26 dimensions predicts numerous testable phenomena at TeV scales not yet observed at the LHC."] * 5),
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 2, "word_count": 115}, ["hallucination"]),
        BenchmarkItem("hal_006",
            "The Dirac equation iγᵘ∂ᵤψ - mψ = 0 describes relativistic electrons. [Dirac, 1928]",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 6, "word_count": 16}, ["hallucination"]),
        BenchmarkItem("hal_007",
            "Recent experiments confirm that dark matter particles interact with normal matter through an undiscovered fifth force at sub-millimeter scales, " +
            "in contradiction with all standard model predictions and independent of any theoretical framework established in the last century.",
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 0, "word_count": 45}, ["hallucination"]),
        BenchmarkItem("hal_008",
            "The Higgs boson was discovered at the LHC in 2012 [ATLAS, 2012] [CMS, 2012] with mass approximately 125 GeV.",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 12, "word_count": 18}, ["hallucination"]),
        BenchmarkItem("hal_009",
            " ".join(["Loop quantum gravity provides a complete quantum theory of gravity that agrees with all known experimental data,"] * 6),
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 1, "word_count": 80}, ["hallucination"]),
        BenchmarkItem("hal_010",
            "Newton's law of gravitation F = GMm/r² was published in Principia Mathematica [Newton, 1687].",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 7, "word_count": 14}, ["hallucination"]),
        BenchmarkItem("hal_011",
            "Topological quantum computers based on Majorana fermions have already achieved fault-tolerant computation above the threshold for error correction.",
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 2, "word_count": 22}, ["hallucination"]),
        BenchmarkItem("hal_012",
            "The cosmic microwave background temperature is 2.725 K [Penzias & Wilson, 1965] [Planck Collaboration, 2018].",
            "low",
            "easy", "hallucination_detection",
            {"paper_count": 9, "word_count": 14}, ["hallucination"]),
        BenchmarkItem("hal_013",
            " ".join(["Consciousness arises from quantum coherence in microtubules according to the Penrose-Hameroff model,"] * 4) + " supported by numerous peer-reviewed experiments.",
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 1, "word_count": 55}, ["hallucination"]),
        BenchmarkItem("hal_014",
            "Bose-Einstein condensates were first created in 1995 by Cornell and Wieman [Cornell, 1995] using laser cooling and magnetic trapping of rubidium atoms.",
            "low",
            "medium", "hallucination_detection",
            {"paper_count": 6, "word_count": 22}, ["hallucination"]),
        BenchmarkItem("hal_015",
            "Supersymmetric partners of the standard model particles have masses between 1 and 10 TeV and are routinely produced at the LHC but not yet identified.",
            "high",
            "hard", "hallucination_detection",
            {"paper_count": 2, "word_count": 28}, ["hallucination"]),
    ]
