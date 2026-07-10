"""
Quantum Computing State Vector Simulator — physics_engine.advanced.quantum_computing
=====================================================================================

State-vector simulation of quantum circuits for ≤10 qubits.
Gates: H, X, Y, Z, S, T, CNOT, phase R_z(φ).

Classes:
    QuantumCircuit — build and simulate quantum circuits

Functions:
    create_circuit — factory for QuantumCircuit
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics_engine._types import PhysicsResult
from physics_engine._plotting import save_figure
from physics_engine._registry import register


# ---------------------------------------------------------------------------
# Gate matrices (2×2 single-qubit gates)
# ---------------------------------------------------------------------------

def _gate_H() -> np.ndarray:
    return np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)

def _gate_X() -> np.ndarray:
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _gate_Y() -> np.ndarray:
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _gate_Z() -> np.ndarray:
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _gate_S() -> np.ndarray:
    return np.array([[1, 0], [0, 1j]], dtype=complex)

def _gate_T() -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=complex)

def _gate_Rz(phi: float) -> np.ndarray:
    return np.array(
        [[np.exp(-1j * phi / 2.0), 0], [0, np.exp(1j * phi / 2.0)]],
        dtype=complex,
    )

def _gate_CNOT() -> np.ndarray:
    """Standard CNOT (control=0, target=1) in the |00⟩, |01⟩, |10⟩, |11⟩ basis."""
    return np.array(
        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 1, 0]], dtype=complex
    )


# ---------------------------------------------------------------------------
# Helper: build full N-qubit gate matrix from single-qubit gate
# ---------------------------------------------------------------------------

def _embed_1q_gate(gate2x2: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Embed a 2×2 single-qubit gate into the 2^n × 2^n space.

    Qubit 0 is the most-significant (leftmost) qubit in the tensor product.
    """
    ops = [np.eye(2, dtype=complex) for _ in range(n_qubits)]
    ops[qubit] = gate2x2
    full = ops[0]
    for op in ops[1:]:
        full = np.kron(full, op)
    return full


def _embed_cnot_gate(control: int, target: int, n_qubits: int) -> np.ndarray:
    """Embed a CNOT gate (control, target) into 2^n × 2^n space.

    Build the matrix by acting on basis states.
    """
    dim = 2 ** n_qubits
    mat = np.zeros((dim, dim), dtype=complex)
    for state in range(dim):
        # Extract bits for control and target
        c_bit = (state >> (n_qubits - 1 - control)) & 1
        t_bit = (state >> (n_qubits - 1 - target)) & 1
        if c_bit == 1:
            # Flip target bit
            new_state = state ^ (1 << (n_qubits - 1 - target))
        else:
            new_state = state
        mat[new_state, state] = 1.0
    return mat


def _swap_gate(q0: int, q1: int, n_qubits: int) -> np.ndarray:
    """SWAP gate between qubits q0 and q1."""
    dim = 2 ** n_qubits
    mat = np.zeros((dim, dim), dtype=complex)
    for state in range(dim):
        b0 = (state >> (n_qubits - 1 - q0)) & 1
        b1 = (state >> (n_qubits - 1 - q1)) & 1
        if b0 != b1:
            new_state = state ^ (1 << (n_qubits - 1 - q0)) ^ (1 << (n_qubits - 1 - q1))
        else:
            new_state = state
        mat[new_state, state] = 1.0
    return mat


# ---------------------------------------------------------------------------
# QuantumCircuit class
# ---------------------------------------------------------------------------

class QuantumCircuit:
    """State-vector quantum circuit simulator for n ≤ 10 qubits.

    Qubits are indexed 0, 1, ..., n-1.
    Qubit 0 is the most-significant (leftmost) in the computational basis.

    All gate methods return ``self`` for fluent chaining.
    """

    def __init__(self, n_qubits: int) -> None:
        if not 1 <= n_qubits <= 10:
            raise ValueError(f"n_qubits must be in [1, 10]; got {n_qubits}")
        self.n_qubits = n_qubits
        self._dim     = 2 ** n_qubits
        # Initial state |000...0⟩
        self._state   = np.zeros(self._dim, dtype=complex)
        self._state[0] = 1.0
        self._n_gates  = 0
        self._gate_log: list[str] = []

    # --- Internal gate application ---

    def _apply(self, matrix: np.ndarray, label: str) -> "QuantumCircuit":
        self._state = matrix @ self._state
        self._n_gates += 1
        self._gate_log.append(label)
        return self

    # --- Single-qubit gates ---

    def h(self, qubit: int) -> "QuantumCircuit":
        """Apply Hadamard gate to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_H(), qubit, self.n_qubits), f"H({qubit})")

    def x(self, qubit: int) -> "QuantumCircuit":
        """Apply Pauli-X (NOT) gate to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_X(), qubit, self.n_qubits), f"X({qubit})")

    def y(self, qubit: int) -> "QuantumCircuit":
        """Apply Pauli-Y gate to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_Y(), qubit, self.n_qubits), f"Y({qubit})")

    def z(self, qubit: int) -> "QuantumCircuit":
        """Apply Pauli-Z gate to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_Z(), qubit, self.n_qubits), f"Z({qubit})")

    def s(self, qubit: int) -> "QuantumCircuit":
        """Apply S gate (R_z(π/2)) to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_S(), qubit, self.n_qubits), f"S({qubit})")

    def t(self, qubit: int) -> "QuantumCircuit":
        """Apply T gate (R_z(π/4)) to *qubit*."""
        return self._apply(_embed_1q_gate(_gate_T(), qubit, self.n_qubits), f"T({qubit})")

    def phase(self, qubit: int, phi: float) -> "QuantumCircuit":
        """Apply R_z(phi) phase rotation to *qubit*."""
        return self._apply(
            _embed_1q_gate(_gate_Rz(phi), qubit, self.n_qubits), f"Rz({qubit}, {phi:.4f})"
        )

    # --- Two-qubit gates ---

    def cnot(self, control: int, target: int) -> "QuantumCircuit":
        """Apply CNOT gate with given control and target qubits."""
        return self._apply(
            _embed_cnot_gate(control, target, self.n_qubits),
            f"CNOT({control},{target})",
        )

    def swap(self, q0: int, q1: int) -> "QuantumCircuit":
        """Apply SWAP gate between q0 and q1."""
        return self._apply(
            _swap_gate(q0, q1, self.n_qubits),
            f"SWAP({q0},{q1})",
        )

    # --- Measurement ---

    def statevector(self) -> np.ndarray:
        """Return the current complex state vector (length 2^n)."""
        return self._state.copy()

    def measure(self, shots: int = 1000, seed: int = 42) -> dict[str, int]:
        """Measure the circuit in the computational basis.

        Parameters
        ----------
        shots : int
            Number of measurement shots.
        seed : int
            RNG seed for reproducibility.

        Returns
        -------
        dict[str, int]
            Counts for each observed bitstring.
        """
        probs = np.abs(self._state) ** 2
        probs = probs / (probs.sum() + 1e-300)  # re-normalise for safety

        rng    = np.random.default_rng(seed)
        draws  = rng.choice(self._dim, size=shots, p=probs)
        counts: dict[str, int] = {}
        for draw in draws:
            bitstr = format(int(draw), f"0{self.n_qubits}b")
            counts[bitstr] = counts.get(bitstr, 0) + 1
        return counts

    # --- Preset circuits ---

    def simulate(self, preset: str) -> PhysicsResult:
        """Run a preset circuit and return a PhysicsResult.

        Presets
        -------
        ``'bell_state'``      : 2-qubit Bell state.
        ``'ghz_state'``       : 3-qubit GHZ state.
        ``'grover_2qubit'``   : 2-qubit Grover search for |11⟩.
        ``'quantum_fourier_2'``: 2-qubit QFT.
        """
        if preset == "bell_state":
            self.h(0).cnot(0, 1)
        elif preset == "ghz_state":
            self.h(0).cnot(0, 1).cnot(0, 2)
        elif preset == "grover_2qubit":
            # Initialise: H⊗H
            self.h(0).h(1)
            # Oracle for |11⟩: applies −1 phase to |11⟩
            # Use CZ = H-CNOT-H: phase-flip |11⟩
            # CZ: H(1) → CNOT(0,1) → H(1)
            self.h(1).cnot(0, 1).h(1)
            # Diffusion operator: H⊗H, flip about |00⟩, H⊗H
            # Flip about |00⟩ = −I + 2|00⟩⟨00|
            self.h(0).h(1)
            self.x(0).x(1)
            self.h(1).cnot(0, 1).h(1)   # CZ for |11⟩ = |00⟩ in flipped basis
            self.x(0).x(1)
            self.h(0).h(1)
        elif preset == "quantum_fourier_2":
            # 2-qubit QFT: H(0) → controlled-R_z(π/2) from qubit 1 to qubit 0 → H(1) → SWAP
            self.h(0)
            # Controlled phase R_z(π/2) controlled on qubit 1, target qubit 0
            # Implement as: phase gate on qubit 0 conditioned on qubit 1
            # We build this as a controlled-phase gate
            _cp = _controlled_phase_gate(1, 0, math.pi / 2, self.n_qubits)
            self._apply(_cp, "CP(1→0, π/2)")
            self.h(1)
            self.swap(0, 1)
        else:
            raise ValueError(
                f"Unknown preset '{preset}'. Choose from "
                "'bell_state', 'ghz_state', 'grover_2qubit', 'quantum_fourier_2'."
            )

        sv      = self.statevector()
        counts  = self.measure(shots=1000, seed=42)
        probs   = np.abs(sv) ** 2
        norm_sq = float(np.sum(probs))

        # Normalisation error
        norm_error = abs(norm_sq - 1.0)

        arrays: dict[str, Any] = {
            "state_amplitudes_real":   sv.real.tolist(),
            "state_amplitudes_imag":   sv.imag.tolist(),
            "measurement_probabilities": probs.tolist(),
        }

        scalars: dict[str, float] = {
            "n_qubits": float(self.n_qubits),
            "n_gates":  float(self._n_gates),
        }

        # --- Plot: measurement probability bar chart ---
        dim = self._dim
        basis_labels = [format(i, f"0{self.n_qubits}b") for i in range(dim)]
        fig, ax = plt.subplots(figsize=(max(6, dim * 0.4 + 2), 4))
        ax.bar(range(dim), probs, color="steelblue", edgecolor="navy", linewidth=0.5)
        ax.set_xticks(range(dim))
        ax.set_xticklabels(basis_labels, rotation=90, fontsize=8)
        ax.set_xlabel("Basis state |i⟩")
        ax.set_ylabel("Probability")
        ax.set_title(f"Quantum Circuit — {preset.replace('_', ' ')}")
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        plot_path = save_figure(
            fig, f"qc_{preset}.png", subdir="advanced/quantum_computing"
        )

        result = PhysicsResult(
            function_name=f"QuantumCircuit.simulate({preset})",
            equation_latex=(
                r"|\psi\rangle = U_n \cdots U_2 U_1 |0\rangle^{\otimes n}"
            ),
            parameters={
                "preset":   preset,
                "n_qubits": self.n_qubits,
            },
            numerical_result=counts,
            arrays=arrays,
            scalars=scalars,
            error_estimate=float(norm_error),
            assumptions=[
                "Ideal quantum computer (no noise/decoherence)",
                "State-vector simulation (exponential in n)",
                "Practical limit: n ≤ 10 qubits (2^10 = 1024 amplitudes)",
            ],
            plot_path=plot_path,
            metadata={
                "preset":         preset,
                "circuit_depth":  self._n_gates,
                "gate_log":       self._gate_log,
                "category":       "advanced/quantum_computing",
            },
        )
        result.build_accuracy_statement()
        return result


def _controlled_phase_gate(
    control: int, target: int, phi: float, n_qubits: int
) -> np.ndarray:
    """Build a controlled-R_z(phi) gate: applies R_z(phi) on target when control=|1⟩."""
    dim = 2 ** n_qubits
    mat = np.eye(dim, dtype=complex)
    rz  = _gate_Rz(phi)
    for state in range(dim):
        c_bit = (state >> (n_qubits - 1 - control)) & 1
        if c_bit == 1:
            # Apply R_z to target qubit
            t_bit = (state >> (n_qubits - 1 - target)) & 1
            # Diagonal element: just multiply the diagonal entry
            mat[state, state] = rz[t_bit, t_bit]
    return mat


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def create_circuit(n_qubits: int = 2) -> QuantumCircuit:
    """Create a new QuantumCircuit with n_qubits qubits in state |0...0⟩."""
    return QuantumCircuit(n_qubits)


# ---------------------------------------------------------------------------
# TOOL_REGISTRY
# ---------------------------------------------------------------------------

register(
    name="create_circuit",
    description=(
        "Create a quantum computing circuit simulator for up to 10 qubits. "
        "Supports H, X, Y, Z, S, T, CNOT, phase (R_z) gates. "
        "Built-in presets: bell_state, ghz_state, grover_2qubit, quantum_fourier_2."
    ),
    equation=(
        r"|\psi\rangle = U_n \cdots U_2 U_1 |0\rangle^{\otimes n}"
    ),
    category="advanced/quantum_computing",
    parameters={
        "n_qubits": {
            "type": "int", "description": "Number of qubits (1–10)",
            "default": 2, "min": 1, "max": 10,
        },
    },
    returns=(
        "QuantumCircuit object. Call .simulate(preset) for a PhysicsResult with "
        "arrays[state_amplitudes_real, state_amplitudes_imag, measurement_probabilities], "
        "scalars[n_qubits, n_gates], error_estimate=|‖ψ‖²−1|, plot_path"
    ),
    fn=create_circuit,
)
