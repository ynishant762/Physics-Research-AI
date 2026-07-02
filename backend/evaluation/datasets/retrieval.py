"""Retrieval benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_retrieval_dataset() -> List[BenchmarkItem]:
    """
    Each item: query → expected_answer contains keywords that should appear in relevant docs.
    The retrieval scorer checks keyword overlap between retrieved paper titles/abstracts and expected_answer.
    """
    return [
        BenchmarkItem("ret_001", "quantum entanglement experiments",
            "quantum entanglement Bell inequality photon correlation measurement",
            "easy", "retrieval", {"relevant_keywords": ["quantum", "entanglement", "Bell"]}, ["retrieval"]),
        BenchmarkItem("ret_002", "black hole information paradox",
            "black hole information paradox Hawking radiation entropy evaporation",
            "medium", "retrieval", {"relevant_keywords": ["black hole", "Hawking", "information"]}, ["retrieval"]),
        BenchmarkItem("ret_003", "superconductivity BCS theory",
            "superconductivity BCS Cooper pairs phonon electron pairing condensate",
            "medium", "retrieval", {"relevant_keywords": ["superconductivity", "BCS", "Cooper"]}, ["retrieval"]),
        BenchmarkItem("ret_004", "general relativity gravitational waves",
            "gravitational waves LIGO general relativity binary merger detection",
            "easy", "retrieval", {"relevant_keywords": ["gravitational waves", "LIGO", "detection"]}, ["retrieval"]),
        BenchmarkItem("ret_005", "quantum chromodynamics quark gluon plasma",
            "QCD quark gluon plasma strong force confinement asymptotic freedom",
            "hard", "retrieval", {"relevant_keywords": ["QCD", "quark", "gluon"]}, ["retrieval"]),
        BenchmarkItem("ret_006", "Higgs boson discovery LHC",
            "Higgs boson LHC ATLAS CMS discovery electroweak symmetry breaking",
            "easy", "retrieval", {"relevant_keywords": ["Higgs", "LHC", "boson"]}, ["retrieval"]),
        BenchmarkItem("ret_007", "dark matter candidates axion WIMP",
            "dark matter axion WIMP direct detection neutralino candidates",
            "medium", "retrieval", {"relevant_keywords": ["dark matter", "axion", "WIMP"]}, ["retrieval"]),
        BenchmarkItem("ret_008", "quantum computing error correction",
            "quantum error correction surface code fault tolerant qubit decoherence",
            "medium", "retrieval", {"relevant_keywords": ["quantum", "error correction", "qubit"]}, ["retrieval"]),
        BenchmarkItem("ret_009", "cosmic microwave background anisotropy",
            "CMB anisotropy Planck satellite cosmological parameters ΛCDM inflation",
            "medium", "retrieval", {"relevant_keywords": ["CMB", "cosmic", "microwave"]}, ["retrieval"]),
        BenchmarkItem("ret_010", "topological insulators quantum Hall effect",
            "topological insulator quantum Hall effect Berry phase Chern number edge states",
            "hard", "retrieval", {"relevant_keywords": ["topological", "insulator", "Hall"]}, ["retrieval"]),
        BenchmarkItem("ret_011", "laser cooling atom trapping Bose-Einstein condensate",
            "laser cooling atom trapping BEC Bose-Einstein condensate optical lattice",
            "medium", "retrieval", {"relevant_keywords": ["laser cooling", "BEC", "condensate"]}, ["retrieval"]),
        BenchmarkItem("ret_012", "neutron star equation of state nuclear matter",
            "neutron star equation of state nuclear matter dense QCD pulsar timing",
            "hard", "retrieval", {"relevant_keywords": ["neutron star", "equation of state", "nuclear"]}, ["retrieval"]),
        BenchmarkItem("ret_013", "string theory extra dimensions M-theory",
            "string theory extra dimensions M-theory compactification Calabi-Yau",
            "hard", "retrieval", {"relevant_keywords": ["string theory", "dimensions", "M-theory"]}, ["retrieval"]),
        BenchmarkItem("ret_014", "solar neutrino problem oscillation",
            "solar neutrino oscillation mixing angle mass SNO SuperKamiokande",
            "medium", "retrieval", {"relevant_keywords": ["neutrino", "oscillation", "solar"]}, ["retrieval"]),
        BenchmarkItem("ret_015", "Josephson junction quantum tunneling",
            "Josephson junction superconductor tunneling Cooper pairs quantum interference SQUID",
            "hard", "retrieval", {"relevant_keywords": ["Josephson", "superconductor", "tunneling"]}, ["retrieval"]),
    ]
