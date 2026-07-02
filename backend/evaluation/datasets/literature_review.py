"""Literature review benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_literature_dataset() -> List[BenchmarkItem]:
    return [
        BenchmarkItem("lit_001",
            "Identify the main theme across these papers: quantum error correction, surface codes, fault-tolerant gates, threshold theorem.",
            "fault-tolerant quantum computing error correction threshold",
            "medium", "literature_review",
            {"papers": ["Shor 1995", "Kitaev 1997", "Aharonov-Ben-Or 1997"]}, ["literature"]),
        BenchmarkItem("lit_002",
            "What research gap exists given papers on: dark matter direct detection null results, indirect detection limits, collider non-observation?",
            "dark matter detection gap null results alternative models",
            "hard", "literature_review",
            {"papers": ["XENON", "AMS-02", "LHC"]}, ["literature", "gap"]),
        BenchmarkItem("lit_003",
            "Synthesize the contradiction between these papers: paper A reports proton radius 0.87 fm from electron scattering, paper B reports 0.84 fm from muonic hydrogen.",
            "contradiction proton radius discrepancy muonic hydrogen electron scattering puzzle",
            "medium", "literature_review",
            {"papers": ["Pohl 2010", "Antognini 2013"]}, ["literature", "contradiction"]),
        BenchmarkItem("lit_004",
            "What is the common finding across papers on: Lamb shift measurement, anomalous magnetic moment, hydrogen energy levels?",
            "precision QED test fine structure constant radiative corrections",
            "hard", "literature_review",
            {"papers": ["Lamb 1947", "Schwinger 1948", "CODATA"]}, ["literature"]),
        BenchmarkItem("lit_005",
            "Identify research gaps from papers on: gravitational wave detection, electromagnetic counterpart, neutrino observation from merger.",
            "multi-messenger astronomy gravitational wave counterpart observation gap",
            "medium", "literature_review",
            {"papers": ["GW170817", "Fermi GBM", "IceCube"]}, ["literature"]),
        BenchmarkItem("lit_006",
            "Synthesize findings from papers on inflation: slow-roll inflation, eternal inflation, and inflationary models constrained by CMB.",
            "inflation slow-roll CMB spectral index tensor-to-scalar ratio constraints",
            "hard", "literature_review",
            {"papers": ["Guth 1981", "Linde 1982", "Planck inflation 2018"]}, ["literature"]),
        BenchmarkItem("lit_007",
            "What contradiction exists between papers claiming SUSY naturalness requires light stops vs. LHC null results?",
            "supersymmetry naturalness fine-tuning LHC exclusion stop mass constraint",
            "hard", "literature_review",
            {"papers": ["naturalness review", "ATLAS SUSY 2021", "CMS SUSY 2021"]}, ["literature", "contradiction"]),
        BenchmarkItem("lit_008",
            "Identify the main theme from papers on: decoherence in quantum systems, environment-induced superselection, pointer states.",
            "decoherence quantum measurement problem environment pointer states",
            "hard", "literature_review",
            {"papers": ["Zurek 1981", "Joos-Zeh 1985", "Schlosshauer 2005"]}, ["literature"]),
        BenchmarkItem("lit_009",
            "What gap exists in the literature on axion dark matter when papers focus on: photon coupling searches, mass range 1-100 μeV, ADMX results?",
            "axion dark matter mass range photon coupling sensitivity gap higher mass",
            "medium", "literature_review",
            {"papers": ["ADMX 2018", "HAYSTAC", "axion review"]}, ["literature"]),
        BenchmarkItem("lit_010",
            "Synthesize the relationship between these papers: AdS/CFT correspondence, holographic entanglement entropy, black hole information.",
            "AdS/CFT holography entanglement entropy black hole information holographic principle",
            "hard", "literature_review",
            {"papers": ["Maldacena 1997", "Ryu-Takayanagi 2006", "AMPS 2013"]}, ["literature"]),
    ]
