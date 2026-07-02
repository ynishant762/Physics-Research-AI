"""Research synthesis benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_research_synthesis_dataset() -> List[BenchmarkItem]:
    return [
        BenchmarkItem("synth_001",
            "Synthesize findings from papers on quantum gravity approaches.",
            "loop quantum gravity string theory AdS/CFT holographic principle black hole information spin foam",
            "hard", "research_synthesis",
            {"papers": ["LQG review", "String theory review", "AdS/CFT"]}, ["synthesis"]),
        BenchmarkItem("synth_002",
            "Synthesize findings from papers on dark matter direct detection experiments.",
            "WIMP dark matter direct detection XENON LUX PandaX exclusion limits cross section",
            "medium", "research_synthesis",
            {"papers": ["XENON1T", "LUX", "PandaX-II"]}, ["synthesis", "dark_matter"]),
        BenchmarkItem("synth_003",
            "Synthesize recent advances in topological quantum computing.",
            "topological qubit Majorana anyons non-Abelian fault tolerant error correction",
            "hard", "research_synthesis",
            {"papers": ["Kitaev 2003", "Nayak 2008", "Microsoft research"]}, ["synthesis", "quantum_computing"]),
        BenchmarkItem("synth_004",
            "Summarize the current understanding of the strong CP problem.",
            "strong CP problem axion Peccei-Quinn symmetry theta term neutron electric dipole moment",
            "hard", "research_synthesis",
            {"papers": ["Peccei-Quinn 1977", "axion review", "nEDM bounds"]}, ["synthesis", "particle_physics"]),
        BenchmarkItem("synth_005",
            "Synthesize observational evidence for dark energy.",
            "dark energy supernova Type Ia cosmic acceleration BAO CMB equation of state w",
            "medium", "research_synthesis",
            {"papers": ["Perlmutter 1999", "Riess 1998", "Planck 2018"]}, ["synthesis", "cosmology"]),
        BenchmarkItem("synth_006",
            "Synthesize developments in gravitational wave astronomy.",
            "LIGO Virgo gravitational waves binary black hole neutron star merger multi-messenger",
            "medium", "research_synthesis",
            {"papers": ["GW150914", "GW170817", "O3 catalog"]}, ["synthesis", "gravitational_waves"]),
        BenchmarkItem("synth_007",
            "Summarize understanding of high-temperature superconductivity.",
            "cuprate high-temperature superconductor d-wave pairing mechanism pseudogap Mott insulator",
            "hard", "research_synthesis",
            {"papers": ["Bednorz-Muller 1986", "Anderson 1987", "RVB review"]}, ["synthesis", "superconductivity"]),
        BenchmarkItem("synth_008",
            "Synthesize the evidence for the Standard Model of cosmology (ΛCDM).",
            "CMB ΛCDM dark matter dark energy Hubble constant baryon acoustic oscillation structure formation",
            "medium", "research_synthesis",
            {"papers": ["Planck 2018", "BOSS", "DES"]}, ["synthesis", "cosmology"]),
        BenchmarkItem("synth_009",
            "Summarize advances in quantum error correction codes.",
            "surface code stabilizer code threshold fault tolerant logical qubit threshold theorem",
            "hard", "research_synthesis",
            {"papers": ["Shor 1995", "Kitaev surface code", "threshold theorem"]}, ["synthesis", "quantum_computing"]),
        BenchmarkItem("synth_010",
            "Synthesize key results from precision tests of QED.",
            "QED electron anomalous magnetic moment g-2 Lamb shift precision test fine structure constant",
            "hard", "research_synthesis",
            {"papers": ["Schwinger 1948", "Lamb-Retherford", "g-2 experiment"]}, ["synthesis", "qed"]),
    ]
