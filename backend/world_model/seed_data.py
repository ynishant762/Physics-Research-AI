"""Seed data for the Physics World Model — ~35 concepts, 20 laws, 45 relations."""

from world_model.schema import PhysicsConcept, PhysicsLaw, PhysicsRelation

SEED_CONCEPTS = [
    # ── Classical mechanics ───────────────────────────────────────────────────
    PhysicsConcept("force", "classical", "Interaction that causes acceleration; F = ma", importance=0.9),
    PhysicsConcept("momentum", "classical", "Product of mass and velocity; p = mv", importance=0.9),
    PhysicsConcept("energy", "classical", "Capacity to do work; kinetic + potential", importance=1.0),
    PhysicsConcept("angular momentum", "classical", "Rotational analog of linear momentum; L = r×p", importance=0.8),
    PhysicsConcept("action", "classical", "Time integral of Lagrangian; S = ∫L dt", importance=0.8),

    # ── Quantum mechanics ─────────────────────────────────────────────────────
    PhysicsConcept("wavefunction", "quantum", "Complex amplitude encoding quantum state probability", importance=1.0),
    PhysicsConcept("superposition", "quantum", "Quantum states can be combined linearly", importance=0.9),
    PhysicsConcept("entanglement", "quantum", "Non-local quantum correlations between particles", importance=0.9),
    PhysicsConcept("spin", "quantum", "Intrinsic angular momentum with no classical analog", importance=0.85),
    PhysicsConcept("quantum field", "quantum", "Operator-valued field obeying quantum commutation relations", importance=0.9),
    PhysicsConcept("decoherence", "quantum", "Loss of quantum coherence through environment interaction", importance=0.8),

    # ── Thermodynamics ────────────────────────────────────────────────────────
    PhysicsConcept("entropy", "thermodynamics", "Measure of disorder; dS ≥ dQ/T", importance=1.0),
    PhysicsConcept("temperature", "thermodynamics", "Average kinetic energy of particles in equilibrium", importance=0.9),
    PhysicsConcept("free energy", "thermodynamics", "F = U - TS; determines spontaneous processes", importance=0.85),
    PhysicsConcept("heat", "thermodynamics", "Energy transfer driven by temperature gradient", importance=0.85),
    PhysicsConcept("phase transition", "thermodynamics", "Abrupt change in thermodynamic state; first/second order", importance=0.85),

    # ── Electromagnetism ──────────────────────────────────────────────────────
    PhysicsConcept("electric field", "electromagnetic", "Force per unit charge; E = F/q", importance=0.9),
    PhysicsConcept("magnetic field", "electromagnetic", "Field acting on moving charges; F = qv×B", importance=0.9),
    PhysicsConcept("photon", "electromagnetic", "Quantum of electromagnetic radiation; E = hν", importance=0.95),
    PhysicsConcept("gauge invariance", "electromagnetic", "Physical laws unchanged under local phase transformations", importance=0.85),

    # ── Statistical mechanics ─────────────────────────────────────────────────
    PhysicsConcept("partition function", "statistical", "Sum over microstates; Z = Σexp(-βE_i)", importance=0.9),
    PhysicsConcept("ensemble", "statistical", "Collection of all possible microstates of a system", importance=0.8),
    PhysicsConcept("order parameter", "statistical", "Quantity distinguishing phases; zero above Tc", importance=0.85),
    PhysicsConcept("renormalization group", "statistical", "Framework for scale-dependent physics", importance=0.9),

    # ── Relativity ────────────────────────────────────────────────────────────
    PhysicsConcept("spacetime", "relativity", "Unified 4D manifold of space and time", importance=0.95),
    PhysicsConcept("metric tensor", "relativity", "Encodes geometry of spacetime; g_μν", importance=0.9),
    PhysicsConcept("gravitational wave", "gravitational_wave", "Ripples in spacetime; detected by LIGO", importance=0.85),
    PhysicsConcept("black hole", "relativity", "Region where escape velocity exceeds c", importance=0.85),

    # ── Condensed matter ──────────────────────────────────────────────────────
    PhysicsConcept("Cooper pair", "condensed_matter", "Bound electron pair mediating superconductivity", importance=0.85),
    PhysicsConcept("band structure", "condensed_matter", "Energy spectrum of electrons in periodic potential", importance=0.85),
    PhysicsConcept("topological invariant", "condensed_matter", "Integer quantity robust to smooth deformations", importance=0.85),
    PhysicsConcept("phonon", "condensed_matter", "Quantized lattice vibration; mediates heat conduction", importance=0.8),

    # ── Particle physics ──────────────────────────────────────────────────────
    PhysicsConcept("quark", "particle", "Fundamental fermion; constituent of hadrons", importance=0.85),
    PhysicsConcept("Higgs field", "particle", "Scalar field giving mass to W/Z bosons via SSB", importance=0.9),
    PhysicsConcept("Standard Model", "particle", "Gauge theory of EM, weak, and strong forces", importance=0.95),
]

SEED_LAWS = [
    PhysicsLaw("Newton's Second Law", "classical", "Net force equals rate of change of momentum",
               r"F = \frac{dp}{dt}", year=1687, authors=["Newton"]),
    PhysicsLaw("Conservation of Energy", "classical", "Total energy of an isolated system is constant",
               r"E_{total} = \text{const}", year=1847),
    PhysicsLaw("Conservation of Momentum", "classical", "Total momentum of an isolated system is constant",
               r"p_{total} = \text{const}"),
    PhysicsLaw("Schrödinger Equation", "quantum", "Time evolution of a quantum wavefunction",
               r"i\hbar\frac{\partial}{\partial t}|\psi\rangle = \hat{H}|\psi\rangle",
               year=1926, authors=["Schrödinger"]),
    PhysicsLaw("Heisenberg Uncertainty Principle", "quantum", "Cannot simultaneously know position and momentum precisely",
               r"\Delta x \Delta p \geq \frac{\hbar}{2}",
               year=1927, authors=["Heisenberg"]),
    PhysicsLaw("Pauli Exclusion Principle", "quantum", "No two fermions can occupy the same quantum state",
               year=1925, authors=["Pauli"]),
    PhysicsLaw("Maxwell's Equations", "electromagnetic", "Unified theory of electricity, magnetism, and light",
               r"\nabla \cdot E = \rho/\epsilon_0;\; \nabla \times B = \mu_0 J + \mu_0\epsilon_0 \partial_t E",
               year=1865, authors=["Maxwell"]),
    PhysicsLaw("Second Law of Thermodynamics", "thermodynamics", "Entropy of an isolated system never decreases",
               r"dS \geq \frac{dQ}{T}"),
    PhysicsLaw("Boltzmann Entropy Formula", "thermodynamics", "Statistical definition of entropy",
               r"S = k_B \ln\Omega", year=1877, authors=["Boltzmann"]),
    PhysicsLaw("Einstein Field Equations", "relativity", "Spacetime curvature equals energy-momentum content",
               r"G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}",
               year=1915, authors=["Einstein"]),
    PhysicsLaw("Special Relativity", "relativity", "Laws of physics identical in all inertial frames; c is constant",
               r"E^2 = (pc)^2 + (mc^2)^2", year=1905, authors=["Einstein"]),
    PhysicsLaw("BCS Theory", "condensed_matter", "Microscopic theory of conventional superconductivity via Cooper pairs",
               year=1957, authors=["Bardeen", "Cooper", "Schrieffer"]),
    PhysicsLaw("Fluctuation-Dissipation Theorem", "statistical", "Response of a system in equilibrium to small perturbation",
               r"\chi''(\omega) = \frac{1}{2k_BT} S(\omega)"),
    PhysicsLaw("Noether's Theorem", "classical", "Every differentiable symmetry corresponds to a conservation law",
               year=1915, authors=["Noether"]),
    PhysicsLaw("Dirac Equation", "quantum", "Relativistic wave equation for spin-1/2 particles",
               r"(i\gamma^\mu \partial_\mu - m)\psi = 0", year=1928, authors=["Dirac"]),
]

SEED_RELATIONS = [
    # Quantum → Classical
    PhysicsRelation("wavefunction", "energy", "application", "Energy eigenstates via Schrödinger equation"),
    PhysicsRelation("wavefunction", "momentum", "application", "Momentum as -iℏ∇ acting on wavefunction"),
    PhysicsRelation("quantum field", "photon", "specialization", "Photon is excitation of EM quantum field"),
    PhysicsRelation("superposition", "entanglement", "generalization", "Entanglement is superposition of composite system states"),
    PhysicsRelation("action", "wavefunction", "application", "Path integral formulation connects action to amplitude"),
    PhysicsRelation("spin", "angular momentum", "specialization", "Spin is intrinsic quantum angular momentum"),
    PhysicsRelation("decoherence", "superposition", "contradiction", "Decoherence destroys quantum superposition"),

    # Thermodynamics ↔ Statistical
    PhysicsRelation("entropy", "partition function", "derivation", "S = k_B (ln Z + β⟨E⟩) from statistical mechanics"),
    PhysicsRelation("free energy", "partition function", "derivation", "F = -k_BT ln Z"),
    PhysicsRelation("temperature", "ensemble", "derivation", "Temperature emerges from canonical ensemble condition"),
    PhysicsRelation("phase transition", "order parameter", "application", "Order parameter distinguishes phases"),
    PhysicsRelation("phase transition", "renormalization group", "application", "RG explains universality at phase transitions"),

    # EM ↔ Quantum
    PhysicsRelation("photon", "electric field", "derivation", "Photon is quantum of oscillating E/B fields"),
    PhysicsRelation("gauge invariance", "electric field", "application", "EM fields arise from local U(1) gauge symmetry"),
    PhysicsRelation("gauge invariance", "quantum field", "generalization", "QFTs are defined by gauge symmetry groups"),

    # Classical ↔ Quantum
    PhysicsRelation("action", "wavefunction", "analogy", "Least action ↔ stationary phase of path integral"),
    PhysicsRelation("energy", "quantum field", "application", "Energy quanta emerge from quantum field excitations"),
    PhysicsRelation("angular momentum", "spin", "analogy", "Classical angular momentum → quantum spin operators"),

    # Relativity ↔ Classical
    PhysicsRelation("spacetime", "energy", "application", "E=mc² from spacetime symmetry"),
    PhysicsRelation("metric tensor", "gravitational wave", "derivation", "Gravitational waves are perturbations of metric"),
    PhysicsRelation("black hole", "metric tensor", "application", "Black holes are solutions to Einstein's equations"),

    # Condensed matter links
    PhysicsRelation("Cooper pair", "phase transition", "application", "Superconducting transition is a phase transition"),
    PhysicsRelation("Cooper pair", "wavefunction", "application", "Macroscopic BCS wavefunction describes Cooper pairs"),
    PhysicsRelation("band structure", "quantum field", "application", "Band theory from periodic quantum Hamiltonian"),
    PhysicsRelation("topological invariant", "gauge invariance", "analogy", "Topological invariants related to gauge bundle topology"),
    PhysicsRelation("phonon", "quantum field", "specialization", "Phonons are quanta of lattice displacement field"),

    # Particle physics links
    PhysicsRelation("Higgs field", "phase transition", "analogy", "Electroweak SSB as a phase transition in Higgs field"),
    PhysicsRelation("quark", "gauge invariance", "application", "Quarks interact via SU(3) gauge (QCD)"),
    PhysicsRelation("Standard Model", "gauge invariance", "application", "SM is SU(3)×SU(2)×U(1) gauge theory"),
    PhysicsRelation("Standard Model", "quantum field", "application", "SM is a quantum field theory"),

    # Cross-domain analogies (discovery bridges)
    PhysicsRelation("renormalization group", "black hole", "analogy", "Holographic RG flow related to AdS black holes"),
    PhysicsRelation("topological invariant", "entanglement", "application", "Topological order characterized by entanglement entropy"),
    PhysicsRelation("entropy", "black hole", "application", "Bekenstein-Hawking entropy of black holes"),
    PhysicsRelation("phase transition", "cosmology", "application", "Cosmic phase transitions in early universe"),
    PhysicsRelation("partition function", "quantum field", "analogy", "Euclidean QFT partition function maps to stat mech"),

    # Open frontiers (contradictions / tensions)
    PhysicsRelation("metric tensor", "quantum field", "contradiction",
                    "Quantum gravity: QFT and GR are incompatible at Planck scale"),
    PhysicsRelation("entropy", "wavefunction", "contradiction",
                    "Arrow of time paradox: unitary QM ↔ entropy increase"),
    PhysicsRelation("Standard Model", "spacetime", "contradiction",
                    "SM ignores gravity; no consistent quantum gravity theory"),
]

# Known open questions / anomalies — research frontiers
SEED_FRONTIERS = [
    {"area": "Quantum Gravity", "description": "Reconciling quantum mechanics with general relativity",
     "domains": ["quantum", "relativity"], "severity": "critical"},
    {"area": "Dark Matter", "description": "Nature of the non-baryonic matter comprising 27% of the universe",
     "domains": ["particle", "cosmology"], "severity": "critical"},
    {"area": "Dark Energy", "description": "Origin of accelerating cosmic expansion; cosmological constant problem",
     "domains": ["relativity", "cosmology"], "severity": "critical"},
    {"area": "High-Tc Superconductivity", "description": "Mechanism behind room-temperature superconductors",
     "domains": ["condensed_matter", "quantum"], "severity": "high"},
    {"area": "Measurement Problem", "description": "What constitutes a quantum measurement and wavefunction collapse",
     "domains": ["quantum"], "severity": "high"},
    {"area": "Matter-Antimatter Asymmetry", "description": "Why the universe has more matter than antimatter",
     "domains": ["particle", "cosmology"], "severity": "high"},
    {"area": "Turbulence", "description": "Analytic description of fully developed turbulent flows",
     "domains": ["classical", "statistical"], "severity": "medium"},
    {"area": "Protein Folding / Quantum Biology", "description": "Role of quantum effects in biological systems",
     "domains": ["quantum", "condensed_matter"], "severity": "medium"},
]
