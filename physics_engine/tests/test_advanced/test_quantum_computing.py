"""Tests for physics_engine.advanced.quantum_computing"""

import os
import math
import numpy as np
import pytest
from physics_engine.advanced.quantum_computing import create_circuit, QuantumCircuit
from physics_engine._types import PhysicsResult


def test_bell_state():
    """Bell state: P(|00⟩) ≈ P(|11⟩) ≈ 0.5 (within ±10% at 1000 shots)."""
    qc = create_circuit(2)
    result = qc.simulate("bell_state")
    probs = np.array(result.arrays["measurement_probabilities"])
    # Index 0 = |00⟩, index 3 = |11⟩
    p00 = probs[0]
    p11 = probs[3]
    assert 0.4 <= p00 <= 0.6, f"P(|00⟩) = {p00:.4f}, expected ~0.5"
    assert 0.4 <= p11 <= 0.6, f"P(|11⟩) = {p11:.4f}, expected ~0.5"
    # Other states should be ~0
    assert probs[1] < 0.01, f"P(|01⟩) = {probs[1]:.4f}, expected ~0"
    assert probs[2] < 0.01, f"P(|10⟩) = {probs[2]:.4f}, expected ~0"


def test_ghz_state():
    """3-qubit GHZ state: P(|000⟩) ≈ P(|111⟩) ≈ 0.5 within 10%."""
    qc = create_circuit(3)
    result = qc.simulate("ghz_state")
    probs = np.array(result.arrays["measurement_probabilities"])
    # |000⟩ = index 0, |111⟩ = index 7
    p000 = probs[0]
    p111 = probs[7]
    assert 0.4 <= p000 <= 0.6, f"P(|000⟩) = {p000:.4f}, expected ~0.5"
    assert 0.4 <= p111 <= 0.6, f"P(|111⟩) = {p111:.4f}, expected ~0.5"


def test_normalisation():
    """State vector should always be normalised: |‖ψ‖² - 1| < 1e-14."""
    qc = create_circuit(2)
    result = qc.simulate("bell_state")
    assert result.error_estimate is not None
    assert result.error_estimate < 1e-14, (
        f"Normalisation error {result.error_estimate:.2e} exceeds 1e-14"
    )


def test_x_gate_flips():
    """X gate on 1-qubit system: |0⟩ → |1⟩ with P(|1⟩) = 1.0."""
    qc = create_circuit(1)
    qc.x(0)
    counts = qc.measure(shots=100, seed=0)
    sv = qc.statevector()
    probs = np.abs(sv) ** 2
    assert probs[1] > 0.999, f"P(|1⟩) = {probs[1]:.6f} after X gate, expected 1.0"
    assert probs[0] < 0.001, f"P(|0⟩) = {probs[0]:.6f} after X gate, expected 0.0"


def test_h_gate_superposition():
    """H gate on 1-qubit: P(|0⟩) ≈ P(|1⟩) ≈ 0.5 within 5%."""
    qc = create_circuit(1)
    qc.h(0)
    sv = qc.statevector()
    probs = np.abs(sv) ** 2
    assert 0.45 <= probs[0] <= 0.55, f"P(|0⟩) = {probs[0]:.4f}, expected ~0.5"
    assert 0.45 <= probs[1] <= 0.55, f"P(|1⟩) = {probs[1]:.4f}, expected ~0.5"


def test_grover_amplifies_target():
    """Grover 2-qubit: P(|11⟩) > 0.8 after one oracle + diffusion."""
    qc = create_circuit(2)
    result = qc.simulate("grover_2qubit")
    probs = np.array(result.arrays["measurement_probabilities"])
    p11 = probs[3]  # |11⟩ = index 3
    assert p11 > 0.8, f"P(|11⟩) = {p11:.4f} after Grover, expected > 0.8"


def test_measurement_reproducible():
    """Same seed → same measurement counts."""
    qc1 = create_circuit(2)
    qc1.h(0).h(1)
    counts1 = qc1.measure(shots=200, seed=77)

    qc2 = create_circuit(2)
    qc2.h(0).h(1)
    counts2 = qc2.measure(shots=200, seed=77)

    assert counts1 == counts2, "Measurements are not reproducible with the same seed"


def test_plot_exists():
    """Plot file must be created on disk."""
    qc = create_circuit(2)
    result = qc.simulate("bell_state")
    assert result.plot_path is not None
    assert os.path.isfile(result.plot_path), f"Plot not found: {result.plot_path}"


def test_statevector_bell():
    """Bell state statevector: [1/√2, 0, 0, 1/√2] to machine precision."""
    qc = create_circuit(2)
    qc.h(0).cnot(0, 1)
    sv = qc.statevector()
    expected = np.array(
        [1.0 / math.sqrt(2), 0.0, 0.0, 1.0 / math.sqrt(2)], dtype=complex
    )
    max_err = float(np.max(np.abs(sv - expected)))
    assert max_err < 1e-14, (
        f"Statevector error {max_err:.2e} exceeds 1e-14; sv = {sv}"
    )
