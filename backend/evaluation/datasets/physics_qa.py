"""Physics Q&A benchmark dataset (Phase 16)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class BenchmarkItem:
    item_id: str
    question: str
    expected_answer: str
    difficulty: str  # easy, medium, hard
    category: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)


def get_physics_qa_dataset() -> List[BenchmarkItem]:
    return [
        BenchmarkItem("phys_qa_001", "What is the escape velocity from Earth's surface?",
            "approximately 11.2 km/s", "easy", "physics_qa",
            {"topic": "classical_mechanics", "formula": "v = sqrt(2GM/R)"}, ["gravity", "mechanics"]),
        BenchmarkItem("phys_qa_002", "State Newton's second law of motion.",
            "The net force on an object equals its mass times acceleration: F = ma",
            "easy", "physics_qa", {"topic": "classical_mechanics"}, ["newton", "force"]),
        BenchmarkItem("phys_qa_003", "What is the speed of light in a vacuum?",
            "approximately 3×10^8 m/s or 299,792,458 m/s",
            "easy", "physics_qa", {"constant": "c"}, ["relativity", "electromagnetism"]),
        BenchmarkItem("phys_qa_004", "State Heisenberg's uncertainty principle.",
            "The product of uncertainties in position and momentum satisfies Δx·Δp ≥ ħ/2",
            "medium", "physics_qa", {"formula": "ΔxΔp≥ħ/2"}, ["quantum", "uncertainty"]),
        BenchmarkItem("phys_qa_005", "What is Planck's constant?",
            "h ≈ 6.626×10^-34 J·s",
            "easy", "physics_qa", {"constant": "h"}, ["quantum", "planck"]),
        BenchmarkItem("phys_qa_006", "Describe the photoelectric effect.",
            "Light incident on a metal surface ejects electrons when photon energy exceeds the work function",
            "medium", "physics_qa", {"topic": "quantum"}, ["photoelectric", "einstein"]),
        BenchmarkItem("phys_qa_007", "What is the Schrödinger equation?",
            "iħ∂ψ/∂t = Ĥψ, the fundamental equation governing quantum state evolution",
            "hard", "physics_qa", {"formula": "iħ∂ψ/∂t=Ĥψ"}, ["quantum", "schrodinger"]),
        BenchmarkItem("phys_qa_008", "What is the first law of thermodynamics?",
            "Energy is conserved: ΔU = Q - W, where Q is heat added and W is work done by the system",
            "easy", "physics_qa", {"formula": "ΔU=Q-W"}, ["thermodynamics", "energy"]),
        BenchmarkItem("phys_qa_009", "What does E=mc² mean?",
            "Mass and energy are equivalent; energy equals mass times the square of the speed of light",
            "easy", "physics_qa", {"formula": "E=mc²"}, ["relativity", "einstein"]),
        BenchmarkItem("phys_qa_010", "What is Coulomb's law?",
            "The electrostatic force between two charges is F = kq₁q₂/r², inversely proportional to distance squared",
            "easy", "physics_qa", {"formula": "F=kq1q2/r²"}, ["electromagnetism", "coulomb"]),
        BenchmarkItem("phys_qa_011", "What is the Lorentz factor?",
            "γ = 1/√(1-v²/c²), which appears in time dilation and length contraction formulas",
            "medium", "physics_qa", {"formula": "γ=1/√(1-v²/c²)"}, ["relativity", "lorentz"]),
        BenchmarkItem("phys_qa_012", "What is entropy?",
            "A thermodynamic quantity measuring disorder; dS = dQ/T for reversible processes",
            "medium", "physics_qa", {"topic": "thermodynamics"}, ["entropy", "thermodynamics"]),
        BenchmarkItem("phys_qa_013", "State Faraday's law of electromagnetic induction.",
            "The induced EMF equals the negative rate of change of magnetic flux: ε = -dΦ/dt",
            "medium", "physics_qa", {"formula": "ε=-dΦ/dt"}, ["electromagnetism", "faraday"]),
        BenchmarkItem("phys_qa_014", "What is wave-particle duality?",
            "Quantum objects exhibit both wave and particle behavior depending on the measurement",
            "medium", "physics_qa", {"topic": "quantum"}, ["quantum", "duality", "de_broglie"]),
        BenchmarkItem("phys_qa_015", "What is the de Broglie wavelength?",
            "λ = h/p = h/(mv), associating a wavelength with a particle's momentum",
            "medium", "physics_qa", {"formula": "λ=h/p"}, ["quantum", "de_broglie"]),
        BenchmarkItem("phys_qa_016", "What is time dilation in special relativity?",
            "Moving clocks run slower: Δt' = γΔt, where γ is the Lorentz factor",
            "medium", "physics_qa", {"formula": "Δt'=γΔt"}, ["relativity", "time_dilation"]),
        BenchmarkItem("phys_qa_017", "What is the strong nuclear force?",
            "The fundamental force binding quarks into protons and neutrons and holding nucleons in nuclei",
            "medium", "physics_qa", {"topic": "nuclear"}, ["nuclear", "quarks", "standard_model"]),
        BenchmarkItem("phys_qa_018", "What is a black hole?",
            "A region of spacetime where gravity is so strong that nothing, not even light, can escape from within the event horizon",
            "easy", "physics_qa", {"topic": "astrophysics"}, ["black_hole", "relativity", "astrophysics"]),
        BenchmarkItem("phys_qa_019", "What is the Pauli exclusion principle?",
            "No two identical fermions can occupy the same quantum state simultaneously",
            "medium", "physics_qa", {"topic": "quantum"}, ["pauli", "fermion", "quantum"]),
        BenchmarkItem("phys_qa_020", "What is Ohm's law?",
            "V = IR: voltage equals current times resistance",
            "easy", "physics_qa", {"formula": "V=IR"}, ["electricity", "circuits"]),
        BenchmarkItem("phys_qa_021", "What is the Higgs boson?",
            "An elementary particle associated with the Higgs field that gives mass to other fundamental particles",
            "hard", "physics_qa", {"topic": "particle_physics"}, ["higgs", "standard_model"]),
        BenchmarkItem("phys_qa_022", "What is quantum entanglement?",
            "A phenomenon where two or more particles become correlated such that the quantum state of each cannot be described independently",
            "hard", "physics_qa", {"topic": "quantum"}, ["entanglement", "quantum", "nonlocality"]),
    ]
