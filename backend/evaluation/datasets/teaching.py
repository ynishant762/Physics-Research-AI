"""Teaching quality benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_teaching_dataset() -> List[BenchmarkItem]:
    """
    Each item: question = concept + level, expected_answer = quality criteria keywords.
    Scorer checks if explanation contains key pedagogical elements.
    """
    return [
        BenchmarkItem("teach_001",
            "Explain quantum superposition to a high school student.",
            "superposition state both possibilities measurement collapse analogy",
            "easy", "teaching",
            {"concept": "quantum_superposition", "level": "high_school"}, ["teaching", "quantum"]),
        BenchmarkItem("teach_002",
            "Explain the concept of entropy to an undergraduate physics student.",
            "entropy disorder second law thermodynamics irreversibility statistical mechanics Boltzmann",
            "medium", "teaching",
            {"concept": "entropy", "level": "undergraduate"}, ["teaching", "thermodynamics"]),
        BenchmarkItem("teach_003",
            "Explain Newton's laws of motion to a middle school student.",
            "force mass acceleration inertia action reaction everyday examples",
            "easy", "teaching",
            {"concept": "newtons_laws", "level": "middle_school"}, ["teaching", "mechanics"]),
        BenchmarkItem("teach_004",
            "Explain special relativity to a first-year physics graduate student.",
            "Lorentz transformation spacetime invariant four-vector time dilation length contraction proper time",
            "hard", "teaching",
            {"concept": "special_relativity", "level": "graduate"}, ["teaching", "relativity"]),
        BenchmarkItem("teach_005",
            "Explain the photoelectric effect to an undergraduate student.",
            "photon energy work function threshold frequency Einstein quanta experiment",
            "medium", "teaching",
            {"concept": "photoelectric_effect", "level": "undergraduate"}, ["teaching", "quantum"]),
        BenchmarkItem("teach_006",
            "Explain Faraday's law to a high school student.",
            "changing magnetic field induces current flux loop conductor generator",
            "easy", "teaching",
            {"concept": "faraday_law", "level": "high_school"}, ["teaching", "electromagnetism"]),
        BenchmarkItem("teach_007",
            "Explain wave-particle duality to an undergraduate physics student.",
            "double-slit experiment interference pattern photon electron de Broglie wavelength complementarity",
            "medium", "teaching",
            {"concept": "wave_particle_duality", "level": "undergraduate"}, ["teaching", "quantum"]),
        BenchmarkItem("teach_008",
            "Explain general relativity to a physics enthusiast with undergraduate mathematics.",
            "curved spacetime mass energy gravity geodesic equivalence principle Einstein field equations tensor",
            "hard", "teaching",
            {"concept": "general_relativity", "level": "advanced_undergraduate"}, ["teaching", "relativity"]),
        BenchmarkItem("teach_009",
            "Explain conservation of energy to a middle school student.",
            "energy cannot created destroyed transformed kinetic potential examples everyday",
            "easy", "teaching",
            {"concept": "conservation_of_energy", "level": "middle_school"}, ["teaching", "mechanics"]),
        BenchmarkItem("teach_010",
            "Explain the Schrödinger equation to a physics graduate student.",
            "Hamiltonian operator wavefunction time evolution probability amplitude eigenvalue stationary states",
            "hard", "teaching",
            {"concept": "schrodinger_equation", "level": "graduate"}, ["teaching", "quantum"]),
    ]
