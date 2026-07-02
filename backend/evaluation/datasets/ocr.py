"""OCR extraction benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_ocr_dataset() -> List[BenchmarkItem]:
    """
    Each item: question = text with embedded equations, expected_answer = extracted LaTeX.
    Tests whether the system can extract physics equations from text.
    """
    return [
        BenchmarkItem("ocr_001",
            "The Einstein field equations Rμν - (1/2)gμν R + Λgμν = (8πG/c⁴)Tμν describe spacetime curvature.",
            r"R_{\mu\nu} - \frac{1}{2}g_{\mu\nu}R + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}T_{\mu\nu}",
            "hard", "ocr_extraction",
            {"equation_type": "tensor"}, ["ocr", "general_relativity"]),
        BenchmarkItem("ocr_002",
            "The Schrödinger equation reads: iħ ∂ψ/∂t = -(ħ²/2m)∇²ψ + V(r)ψ",
            r"i\hbar\frac{\partial\psi}{\partial t} = -\frac{\hbar^2}{2m}\nabla^2\psi + V(\mathbf{r})\psi",
            "medium", "ocr_extraction",
            {"equation_type": "pde"}, ["ocr", "quantum"]),
        BenchmarkItem("ocr_003",
            "Maxwell's equations in differential form include ∇·E = ρ/ε₀ and ∇×B = μ₀J + μ₀ε₀∂E/∂t",
            r"\nabla \cdot \mathbf{E} = \rho/\varepsilon_0",
            "medium", "ocr_extraction",
            {"equation_type": "vector_calculus"}, ["ocr", "electromagnetism"]),
        BenchmarkItem("ocr_004",
            "The Lorentz factor γ = 1/√(1 - v²/c²) appears in time dilation Δt' = γΔt",
            r"\gamma = \frac{1}{\sqrt{1-v^2/c^2}}",
            "easy", "ocr_extraction",
            {"equation_type": "algebraic"}, ["ocr", "relativity"]),
        BenchmarkItem("ocr_005",
            "The partition function Z = Σᵢ e^(-βEᵢ) where β = 1/kBT",
            r"Z = \sum_i e^{-\beta E_i}",
            "medium", "ocr_extraction",
            {"equation_type": "statistical"}, ["ocr", "statistical_mechanics"]),
        BenchmarkItem("ocr_006",
            "The Dirac equation (iγᵘ∂μ - m)ψ = 0 in natural units",
            r"(i\gamma^\mu\partial_\mu - m)\psi = 0",
            "hard", "ocr_extraction",
            {"equation_type": "spinor"}, ["ocr", "quantum_field_theory"]),
        BenchmarkItem("ocr_007",
            "The path integral formulation: ⟨xf|e^(-iHt/ħ)|xi⟩ = ∫Dx e^(iS[x]/ħ)",
            r"\langle x_f|e^{-iHt/\hbar}|x_i\rangle = \int \mathcal{D}x\, e^{iS[x]/\hbar}",
            "hard", "ocr_extraction",
            {"equation_type": "functional_integral"}, ["ocr", "quantum"]),
        BenchmarkItem("ocr_008",
            "The uncertainty principle: ΔxΔp ≥ ħ/2 sets a fundamental limit on simultaneous knowledge",
            r"\Delta x \Delta p \geq \frac{\hbar}{2}",
            "easy", "ocr_extraction",
            {"equation_type": "inequality"}, ["ocr", "quantum"]),
    ]
