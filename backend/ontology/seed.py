"""Seed data for the physics ontology (Phase 22)."""

from __future__ import annotations

import uuid

from ontology.models import NodeType, OntologyNode, OntologyRelation, RelationType
from ontology.ontology import PhysicsOntology


def _n(name: str, ntype: NodeType, desc: str = "", aliases=None, props=None, tags=None) -> OntologyNode:
    slug = name.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
    return OntologyNode(
        node_id=slug,
        name=name,
        node_type=ntype,
        description=desc,
        aliases=aliases or [],
        properties=props or {},
        tags=tags or [],
    )


def _r(src: str, rel: RelationType, tgt: str, desc: str = "", strength: float = 1.0) -> OntologyRelation:
    src_id = src.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
    tgt_id = tgt.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
    return OntologyRelation(
        relation_id=str(uuid.uuid4()),
        source_id=src_id,
        target_id=tgt_id,
        relation_type=rel,
        description=desc,
        strength=strength,
    )


def seed_ontology(onto: PhysicsOntology) -> None:
    T, E, C, P, AO, MC, PH, F, EX = (
        NodeType.THEORY, NodeType.EQUATION, NodeType.CONSTANT,
        NodeType.PARTICLE, NodeType.ASTRONOMICAL_OBJECT,
        NodeType.MATHEMATICAL_CONCEPT, NodeType.PHENOMENON,
        NodeType.FIELD, NodeType.EXPERIMENT,
    )
    R = RelationType

    # ── Theories ──────────────────────────────────────────────────────────────
    theories = [
        _n("General Relativity", T, "Einstein's theory of gravity as spacetime curvature", ["GR", "GTR"]),
        _n("Special Relativity", T, "Lorentz-invariant mechanics; E=mc²", ["SR"]),
        _n("Quantum Mechanics", T, "Non-relativistic quantum theory", ["QM"]),
        _n("Quantum Field Theory", T, "Relativistic quantum theory of fields", ["QFT"]),
        _n("Standard Model", T, "Theory of fundamental particles and forces", ["SM"]),
        _n("Thermodynamics", T, "Macroscopic theory of heat and energy"),
        _n("Classical Mechanics", T, "Newtonian mechanics", ["Newtonian Mechanics"]),
        _n("Electromagnetism", T, "Theory of electric and magnetic fields", ["EM", "Classical Electrodynamics"]),
        _n("String Theory", T, "Quantum gravity candidate using 1D strings", ["Superstring Theory"]),
        _n("Loop Quantum Gravity", T, "Non-perturbative quantum gravity", ["LQG"]),
        _n("Statistical Mechanics", T, "Bridge between microscopic and macroscopic thermodynamics"),
        _n("Condensed Matter Theory", T, "Theory of condensed phases of matter"),
        _n("Lambda-CDM", T, "Standard cosmological model with dark energy and dark matter", ["ΛCDM", "Standard Model of Cosmology"]),
        _n("Quantum Chromodynamics", T, "Theory of the strong nuclear force", ["QCD"]),
        _n("Quantum Electrodynamics", T, "Quantum field theory of electromagnetism", ["QED"]),
    ]

    # ── Equations ─────────────────────────────────────────────────────────────
    equations = [
        _n("Einstein Field Equations", E, "Rμν - ½gμνR + Λgμν = 8πG/c⁴ Tμν", props={"latex": r"R_{\mu\nu} - \frac{1}{2}g_{\mu\nu}R + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}T_{\mu\nu}"}),
        _n("Schrödinger Equation", E, "iħ∂ψ/∂t = Ĥψ", props={"latex": r"i\hbar\frac{\partial\psi}{\partial t} = \hat{H}\psi"}),
        _n("Dirac Equation", E, "(iγᵘ∂μ - m)ψ = 0", props={"latex": r"(i\gamma^\mu\partial_\mu - m)\psi = 0"}),
        _n("Maxwell Equations", E, "∇·E=ρ/ε₀, ∇×B=μ₀J+μ₀ε₀∂E/∂t, ...", props={"count": 4}),
        _n("Newton Second Law", E, "F = ma", props={"latex": "F=ma"}),
        _n("Lorentz Transformation", E, "t'=γ(t-vx/c²), x'=γ(x-vt)", props={"latex": r"t'=\gamma(t-vx/c^2)"}),
        _n("de Broglie Relation", E, "λ = h/p", props={"latex": r"\lambda=h/p"}),
        _n("Heisenberg Uncertainty", E, "ΔxΔp ≥ ħ/2", props={"latex": r"\Delta x\Delta p \geq \hbar/2"}),
        _n("Boltzmann Distribution", E, "P(E) ∝ e^(-E/kBT)", props={"latex": r"P(E) \propto e^{-E/k_BT}"}),
        _n("Planck Radiation Law", E, "Spectral radiance of blackbody radiation"),
        _n("Navier-Stokes Equations", E, "ρ(∂v/∂t + v·∇v) = -∇p + μ∇²v"),
        _n("Euler-Lagrange Equation", E, "d/dt(∂L/∂q̇) - ∂L/∂q = 0"),
        _n("Hamilton Equations", E, "q̇=∂H/∂p, ṗ=-∂H/∂q"),
        _n("Path Integral", E, "⟨xf|e^(-iHt)|xi⟩ = ∫Dx e^(iS)"),
        _n("E=mc²", E, "Mass-energy equivalence", aliases=["Mass-energy equivalence"]),
        _n("Wave Equation", E, "∂²u/∂t² = c²∇²u"),
        _n("Heat Equation", E, "∂u/∂t = α∇²u"),
        _n("Coulomb Law", E, "F = kq₁q₂/r²"),
        _n("Faraday Law", E, "ε = -dΦ/dt"),
        _n("Bose-Einstein Statistics", E, "n̄ = 1/(e^(E/kBT)-1)"),
    ]

    # ── Constants ─────────────────────────────────────────────────────────────
    constants = [
        _n("Speed of Light", C, "c ≈ 3×10⁸ m/s", ["c"], {"value": "299792458 m/s", "symbol": "c"}),
        _n("Planck Constant", C, "h ≈ 6.626×10⁻³⁴ J·s", ["h", "ħ"], {"value": "6.626e-34 J·s", "symbol": "h"}),
        _n("Gravitational Constant", C, "G ≈ 6.674×10⁻¹¹ N·m²/kg²", ["G"], {"value": "6.674e-11", "symbol": "G"}),
        _n("Boltzmann Constant", C, "kB ≈ 1.381×10⁻²³ J/K", ["kB"], {"value": "1.381e-23 J/K", "symbol": "k_B"}),
        _n("Elementary Charge", C, "e ≈ 1.602×10⁻¹⁹ C", ["e"], {"value": "1.602e-19 C", "symbol": "e"}),
        _n("Fine Structure Constant", C, "α ≈ 1/137", ["alpha", "α"], {"value": "0.0072973525693", "symbol": "α"}),
        _n("Avogadro Number", C, "NA ≈ 6.022×10²³ mol⁻¹", ["NA"], {"value": "6.022e23 mol⁻¹", "symbol": "N_A"}),
        _n("Electron Mass", C, "me ≈ 9.109×10⁻³¹ kg", ["me"], {"value": "9.109e-31 kg"}),
        _n("Proton Mass", C, "mp ≈ 1.673×10⁻²⁷ kg", ["mp"], {"value": "1.673e-27 kg"}),
        _n("Vacuum Permittivity", C, "ε₀ ≈ 8.854×10⁻¹² F/m", ["epsilon_0"], {"symbol": "ε₀"}),
        _n("Vacuum Permeability", C, "μ₀ = 4π×10⁻⁷ H/m", ["mu_0"], {"symbol": "μ₀"}),
        _n("Rydberg Constant", C, "R∞ ≈ 1.097×10⁷ m⁻¹", ["R_infinity"]),
        _n("Stefan-Boltzmann Constant", C, "σ ≈ 5.67×10⁻⁸ W/(m²K⁴)"),
        _n("Compton Wavelength", C, "λC = h/mec ≈ 2.426×10⁻¹² m"),
        _n("Magnetic Flux Quantum", C, "Φ₀ = h/2e ≈ 2.068×10⁻¹⁵ Wb"),
    ]

    # ── Particles ─────────────────────────────────────────────────────────────
    particles = [
        _n("Electron", P, "Fundamental lepton, charge -e", ["e⁻"], {"charge": -1, "mass_MeV": 0.511}),
        _n("Proton", P, "Baryon with charge +e, made of uud quarks", ["p"], {"charge": 1, "mass_MeV": 938.3}),
        _n("Neutron", P, "Neutral baryon, made of udd quarks", ["n"], {"charge": 0, "mass_MeV": 939.6}),
        _n("Photon", P, "Gauge boson of electromagnetism", ["γ"], {"charge": 0, "mass_MeV": 0, "spin": 1}),
        _n("Graviton", P, "Hypothetical gauge boson of gravity", [], {"charge": 0, "spin": 2}),
        _n("Higgs Boson", P, "Scalar boson giving mass via Higgs mechanism", ["H⁰"], {"mass_GeV": 125.09, "spin": 0}),
        _n("Up Quark", P, "Lightest quark, charge +2/3", ["u"], {"charge": 2/3}),
        _n("Down Quark", P, "Second lightest quark, charge -1/3", ["d"], {"charge": -1/3}),
        _n("Strange Quark", P, "Second generation quark", ["s"]),
        _n("Muon", P, "Heavy lepton, 207× electron mass", ["μ"], {"mass_MeV": 105.7}),
        _n("Tau Lepton", P, "Heaviest lepton", ["τ"], {"mass_GeV": 1.78}),
        _n("Neutrino", P, "Neutral lepton with tiny mass", ["ν"], {"charge": 0}),
        _n("Gluon", P, "Gauge boson of QCD, mediates strong force", ["g"], {"charge": 0, "spin": 1}),
        _n("W Boson", P, "Gauge boson of weak force, charged", ["W±"], {"charge": "±1", "mass_GeV": 80.4}),
        _n("Z Boson", P, "Gauge boson of weak force, neutral", ["Z⁰"], {"charge": 0, "mass_GeV": 91.2}),
        _n("Positron", P, "Antiparticle of electron, charge +e", ["e⁺"], {"charge": 1}),
        _n("Pion", P, "Lightest meson, mediates nuclear force", ["π"], {"mass_MeV": 139.6}),
    ]

    # ── Mathematical Concepts ─────────────────────────────────────────────────
    math_concepts = [
        _n("Hilbert Space", MC, "Complete inner product space for quantum states"),
        _n("Lie Algebra", MC, "Algebraic structure underlying continuous symmetry groups"),
        _n("Tensor Calculus", MC, "Mathematical framework for general covariant equations"),
        _n("Differential Geometry", MC, "Geometry of smooth manifolds, basis of GR"),
        _n("Fourier Transform", MC, "Decomposition of functions into frequency components"),
        _n("Laplace Transform", MC, "Integral transform for solving linear ODEs"),
        _n("Path Integral Formulation", MC, "Feynman's sum-over-paths formulation of QM"),
        _n("Symmetry Group", MC, "Group encoding invariances of physical systems"),
        _n("Renormalization Group", MC, "Framework for handling UV divergences in QFT"),
        _n("Perturbation Theory", MC, "Approximation method for nearly solvable systems"),
        _n("Variational Calculus", MC, "Optimization over function spaces, basis of Lagrangian mechanics"),
        _n("Topology", MC, "Study of global properties preserved under continuous deformation"),
    ]

    # ── Astronomical Objects ───────────────────────────────────────────────────
    astro_objects = [
        _n("Black Hole", AO, "Region of spacetime with escape velocity exceeding c"),
        _n("Neutron Star", AO, "Compact remnant of supernova, densest observed matter"),
        _n("White Dwarf", AO, "Stellar remnant supported by electron degeneracy pressure"),
        _n("Pulsar", AO, "Rotating neutron star emitting beams of electromagnetic radiation"),
        _n("Quasar", AO, "Extremely luminous active galactic nucleus", ["QSO"]),
        _n("Galaxy", AO, "Gravitationally bound system of stars, gas, dust, and dark matter"),
        _n("Dark Matter Halo", AO, "Extended halo of non-baryonic matter surrounding galaxies"),
        _n("Gravitational Wave Source", AO, "Compact binary or other object emitting GW"),
        _n("Cosmic Microwave Background", AO, "Relic radiation from recombination epoch at z≈1100", ["CMB"]),
    ]

    # ── Phenomena ─────────────────────────────────────────────────────────────
    phenomena = [
        _n("Superconductivity", PH, "Zero-resistance electrical conduction below critical temperature"),
        _n("Quantum Entanglement", PH, "Non-classical correlations between separated quantum systems"),
        _n("Photoelectric Effect", PH, "Ejection of electrons from metal by incident photons"),
        _n("Gravitational Lensing", PH, "Bending of light by gravitational fields"),
        _n("Hawking Radiation", PH, "Thermal radiation from black holes due to quantum effects"),
        _n("Bose-Einstein Condensation", PH, "Macroscopic quantum state of bosons at ultra-low temperature", ["BEC"]),
        _n("Quantum Tunneling", PH, "Quantum particle traversing classically forbidden barrier"),
        _n("Dark Energy", PH, "Hypothetical energy causing accelerating expansion of universe"),
        _n("Spontaneous Symmetry Breaking", PH, "Mechanism by which symmetry of equations is not reflected in ground state"),
    ]

    # ── Fields ─────────────────────────────────────────────────────────────────
    fields = [
        _n("Electromagnetic Field", F, "Combined electric and magnetic field"),
        _n("Gravitational Field", F, "Field describing gravitational interactions"),
        _n("Higgs Field", F, "Scalar field whose non-zero VEV gives particles mass"),
        _n("Quantum Vacuum", F, "Lowest energy state of QFT, non-zero fluctuations"),
        _n("Inflaton Field", F, "Hypothetical field driving cosmic inflation"),
    ]

    # ── Add all nodes ─────────────────────────────────────────────────────────
    for node in (theories + equations + constants + particles + math_concepts + astro_objects + phenomena + fields):
        onto.add_node(node)

    # ── Relations ─────────────────────────────────────────────────────────────
    relations = [
        # Theory → Equation
        _r("General Relativity", R.PART_OF, "Einstein Field Equations"),
        _r("Schrödinger Equation", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Dirac Equation", R.DERIVES_FROM, "Quantum Field Theory"),
        _r("Maxwell Equations", R.PART_OF, "Electromagnetism"),
        _r("Newton Second Law", R.PART_OF, "Classical Mechanics"),
        _r("E=mc²", R.DERIVES_FROM, "Special Relativity"),
        _r("Lorentz Transformation", R.PART_OF, "Special Relativity"),
        _r("de Broglie Relation", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Heisenberg Uncertainty", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Boltzmann Distribution", R.DERIVES_FROM, "Statistical Mechanics"),
        _r("Euler-Lagrange Equation", R.DERIVES_FROM, "Variational Calculus"),
        _r("Hamilton Equations", R.DERIVES_FROM, "Classical Mechanics"),
        _r("Path Integral", R.DERIVES_FROM, "Quantum Field Theory"),
        _r("Coulomb Law", R.PART_OF, "Electromagnetism"),
        _r("Faraday Law", R.PART_OF, "Electromagnetism"),
        # Theory → Theory
        _r("Quantum Field Theory", R.EXTENDS, "Quantum Mechanics"),
        _r("Quantum Field Theory", R.EXTENDS, "Special Relativity"),
        _r("Quantum Electrodynamics", R.PART_OF, "Quantum Field Theory"),
        _r("Quantum Chromodynamics", R.PART_OF, "Quantum Field Theory"),
        _r("Standard Model", R.EXTENDS, "Quantum Field Theory"),
        _r("Statistical Mechanics", R.DERIVES_FROM, "Classical Mechanics"),
        _r("Thermodynamics", R.APPROXIMATES, "Statistical Mechanics"),
        _r("Quantum Mechanics", R.CONTRADICTS, "Classical Mechanics", "at small scales"),
        _r("General Relativity", R.EXTENDS, "Special Relativity"),
        _r("Lambda-CDM", R.EXTENDS, "General Relativity"),
        # Theory → Constant
        _r("Quantum Mechanics", R.RELATED_TO, "Planck Constant"),
        _r("Electromagnetism", R.RELATED_TO, "Speed of Light"),
        _r("General Relativity", R.RELATED_TO, "Gravitational Constant"),
        _r("Thermodynamics", R.RELATED_TO, "Boltzmann Constant"),
        _r("Quantum Electrodynamics", R.RELATED_TO, "Fine Structure Constant"),
        # Theory → Particle
        _r("Quantum Chromodynamics", R.RELATED_TO, "Gluon"),
        _r("Quantum Chromodynamics", R.RELATED_TO, "Up Quark"),
        _r("Standard Model", R.RELATED_TO, "Higgs Boson"),
        _r("Standard Model", R.RELATED_TO, "W Boson"),
        _r("Standard Model", R.RELATED_TO, "Z Boson"),
        _r("Quantum Electrodynamics", R.RELATED_TO, "Photon"),
        # Phenomena
        _r("Hawking Radiation", R.DERIVES_FROM, "Quantum Field Theory"),
        _r("Hawking Radiation", R.RELATED_TO, "Black Hole"),
        _r("Bose-Einstein Condensation", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Superconductivity", R.RELATED_TO, "Quantum Mechanics"),
        _r("Photoelectric Effect", R.PROVES, "Quantum Mechanics"),
        _r("Quantum Entanglement", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Quantum Tunneling", R.DERIVES_FROM, "Quantum Mechanics"),
        _r("Gravitational Lensing", R.VALIDATED_BY, "General Relativity"),
        _r("Spontaneous Symmetry Breaking", R.RELATED_TO, "Higgs Field"),
        _r("Higgs Boson", R.RELATED_TO, "Higgs Field"),
        # Math → Theory
        _r("Hilbert Space", R.RELATED_TO, "Quantum Mechanics"),
        _r("Tensor Calculus", R.RELATED_TO, "General Relativity"),
        _r("Differential Geometry", R.RELATED_TO, "General Relativity"),
        _r("Lie Algebra", R.RELATED_TO, "Quantum Field Theory"),
        _r("Path Integral Formulation", R.RELATED_TO, "Quantum Field Theory"),
        _r("Renormalization Group", R.RELATED_TO, "Quantum Field Theory"),
        _r("Symmetry Group", R.RELATED_TO, "Standard Model"),
        # Astro
        _r("Black Hole", R.VALIDATED_BY, "General Relativity"),
        _r("Neutron Star", R.RELATED_TO, "Quantum Chromodynamics"),
        _r("Cosmic Microwave Background", R.VALIDATED_BY, "Lambda-CDM"),
        _r("Gravitational Wave Source", R.MEASURES, "General Relativity"),
    ]

    for rel in relations:
        onto.add_relation(rel)
