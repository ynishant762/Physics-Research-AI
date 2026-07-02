"""Scientific verification benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_scientific_verification_dataset() -> List[BenchmarkItem]:
    """
    Each item: question = claim to verify, expected_answer = verdict (supported/contradicted/insufficient_evidence).
    metadata['evidence'] = supporting context.
    """
    return [
        BenchmarkItem("ver_001",
            "Claim: The Higgs boson has a mass of approximately 125 GeV.",
            "supported",
            "easy", "scientific_verification",
            {"evidence": "ATLAS and CMS at LHC confirmed Higgs boson at 125.09 ± 0.24 GeV in 2012-2013"}, ["verification"]),
        BenchmarkItem("ver_002",
            "Claim: Gravitational waves travel faster than light.",
            "contradicted",
            "easy", "scientific_verification",
            {"evidence": "GW170817 confirmed gravitational waves travel at c within 1 part in 10^15"}, ["verification"]),
        BenchmarkItem("ver_003",
            "Claim: Neutrinos travel faster than light.",
            "contradicted",
            "medium", "scientific_verification",
            {"evidence": "OPERA 2011 anomaly was retracted; confirmed neutrinos travel at c within measurement precision"}, ["verification"]),
        BenchmarkItem("ver_004",
            "Claim: Black holes emit Hawking radiation.",
            "insufficient_evidence",
            "hard", "scientific_verification",
            {"evidence": "Theoretical prediction by Hawking 1974; not yet directly observed experimentally, only analogue experiments"}, ["verification"]),
        BenchmarkItem("ver_005",
            "Claim: The fine structure constant α ≈ 1/137.",
            "supported",
            "easy", "scientific_verification",
            {"evidence": "α = 0.0072973525693 ≈ 1/137.036, confirmed to 12 significant figures by QED calculations"}, ["verification"]),
        BenchmarkItem("ver_006",
            "Claim: String theory has been experimentally confirmed.",
            "contradicted",
            "hard", "scientific_verification",
            {"evidence": "String theory has produced no unique testable predictions confirmed by experiments to date"}, ["verification"]),
        BenchmarkItem("ver_007",
            "Claim: The proton has a radius of approximately 0.84 femtometers.",
            "supported",
            "medium", "scientific_verification",
            {"evidence": "Proton radius puzzle resolved: CODATA 2018 value 0.8414 fm from muonic hydrogen and electron scattering"}, ["verification"]),
        BenchmarkItem("ver_008",
            "Claim: Quantum computers can break RSA encryption with Shor's algorithm.",
            "insufficient_evidence",
            "medium", "scientific_verification",
            {"evidence": "Shor's algorithm theoretically breaks RSA; current quantum computers lack sufficient fault-tolerant qubits"}, ["verification"]),
        BenchmarkItem("ver_009",
            "Claim: The universe is approximately 13.8 billion years old.",
            "supported",
            "easy", "scientific_verification",
            {"evidence": "Planck 2018: 13.787 ± 0.020 Gyr based on CMB observations and ΛCDM model"}, ["verification"]),
        BenchmarkItem("ver_010",
            "Claim: Proton decay has been observed.",
            "contradicted",
            "medium", "scientific_verification",
            {"evidence": "Super-Kamiokande has set lower bounds on proton lifetime exceeding 10^34 years; no decay observed"}, ["verification"]),
    ]
