"""
Tests for physics_engine.simulations.quantum
============================================

Tests cover:
    solve_infinite_square_well     — energy levels, scaling, normalisation, orthogonality
    solve_quantum_harmonic_oscillator — energy levels, spacing, normalisation
    solve_quantum_tunneling        — T→0 at low E, classical limit, above-barrier resonance
    simulate_wavepacket            — norm conservation, group velocity, barrier tunnelling,
                                     harmonic stability, plot/animation existence
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from physics_engine.simulations.quantum import (
    solve_infinite_square_well,
    solve_quantum_harmonic_oscillator,
    solve_quantum_tunneling,
    simulate_wavepacket,
)
from physics_engine._types import PhysicsResult

# Physical constants (SI) — replicated here to keep tests self-contained
HBAR = 1.0545718e-34   # J·s
M_E  = 9.10938e-31     # kg
EV   = 1.60218e-19     # J per eV
AMU  = 1.66054e-27     # kg per amu


# ===========================================================================
# Infinite Square Well
# ===========================================================================

class TestInfiniteSquareWell:

    def test_returns_physics_result(self):
        res = solve_infinite_square_well(L_nm=1.0, n_levels=3)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_infinite_square_well"

    def test_energy_levels_analytical(self):
        """E_1 = pi^2 * hbar^2 / (2 * m_e * L^2).  Relative error must be < 1e-6."""
        L_nm = 1.0
        L_m = L_nm * 1e-9
        mass_kg = 1.0 * AMU  # 1 amu  (default)
        expected_E1_J = (math.pi ** 2 * HBAR ** 2) / (2.0 * mass_kg * L_m ** 2)
        expected_E1_eV = expected_E1_J / EV

        res = solve_infinite_square_well(L_nm=L_nm, n_levels=5, mass_amu=1.0)
        got_E1 = res.scalars["E_1_eV"]

        rel_err = abs(got_E1 - expected_E1_eV) / expected_E1_eV
        assert rel_err < 1e-6, (
            f"E_1 mismatch: expected {expected_E1_eV:.6e} eV, "
            f"got {got_E1:.6e} eV, rel_err={rel_err:.2e}"
        )

    def test_energy_scaling(self):
        """E_n / E_1 = n^2 exactly.  Check n=2 (ratio=4) and n=3 (ratio=9) to 1e-6."""
        res = solve_infinite_square_well(L_nm=0.5, n_levels=4, mass_amu=1.0)
        E1 = res.scalars["E_1_eV"]
        E2 = res.scalars["E_2_eV"]
        E3 = res.scalars["E_3_eV"]

        assert abs(E2 / E1 - 4.0) < 1e-6, f"E2/E1 = {E2/E1}, expected 4"
        assert abs(E3 / E1 - 9.0) < 1e-6, f"E3/E1 = {E3/E1}, expected 9"

    def test_normalisation(self):
        """∫|ψ_n|²dx = 1 for all n; max deviation from 1 must be < 1e-6."""
        res = solve_infinite_square_well(L_nm=1.0, n_levels=5, mass_amu=1.0)
        x_nm = np.array(res.arrays["x_nm"])
        x_m = x_nm * 1e-9

        for n in range(1, 6):
            prob_n = np.array(res.arrays[f"prob_{n}"])
            norm = float(np.trapezoid(prob_n, x_m))
            assert abs(norm - 1.0) < 1e-6, (
                f"psi_{n}: norm = {norm:.8f}, deviation = {abs(norm-1.0):.2e}"
            )

    def test_error_estimate_small(self):
        """error_estimate = max |norm - 1| should be < 1e-6."""
        res = solve_infinite_square_well(L_nm=1.0, n_levels=5, mass_amu=1.0)
        assert res.error_estimate is not None
        assert res.error_estimate < 1e-6

    def test_orthogonality(self):
        """∫ψ_1 * ψ_2 dx ≈ 0 to within 1e-5 (numerical)."""
        res = solve_infinite_square_well(L_nm=1.0, n_levels=3, mass_amu=1.0)
        x_nm = np.array(res.arrays["x_nm"])
        x_m = x_nm * 1e-9
        psi1 = np.array(res.arrays["psi_1"])
        psi2 = np.array(res.arrays["psi_2"])

        inner = float(np.trapezoid(psi1 * psi2, x_m))
        assert abs(inner) < 1e-5, f"<psi_1|psi_2> = {inner:.2e}, expected ≈ 0"

    def test_arrays_present(self):
        res = solve_infinite_square_well(L_nm=1.0, n_levels=3, mass_amu=1.0)
        assert "x_nm" in res.arrays
        for n in range(1, 4):
            assert f"psi_{n}" in res.arrays
            assert f"prob_{n}" in res.arrays

    def test_scalars_present(self):
        res = solve_infinite_square_well(L_nm=1.0, n_levels=3, mass_amu=1.0)
        assert "zero_point_energy_eV" in res.scalars
        assert res.scalars["zero_point_energy_eV"] == res.scalars["E_1_eV"]
        for n in range(1, 4):
            assert f"E_{n}_eV" in res.scalars

    def test_plot_exists(self):
        res = solve_infinite_square_well(L_nm=1.0, n_levels=3, mass_amu=1.0)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path), f"Plot not found: {res.plot_path}"

    def test_electron_mass_well(self):
        """Re-run with electron mass (mass_amu ≈ 5.486e-4 amu). E_1 should scale correctly."""
        m_e_amu = M_E / AMU
        res = solve_infinite_square_well(L_nm=1.0, n_levels=2, mass_amu=m_e_amu)
        L_m = 1e-9
        expected_E1_eV = (math.pi ** 2 * HBAR ** 2) / (2.0 * M_E * L_m ** 2) / EV
        got = res.scalars["E_1_eV"]
        rel_err = abs(got - expected_E1_eV) / expected_E1_eV
        assert rel_err < 1e-6


# ===========================================================================
# Quantum Harmonic Oscillator
# ===========================================================================

class TestQuantumHarmonicOscillator:

    def test_returns_physics_result(self):
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=3)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_quantum_harmonic_oscillator"

    def test_energy_levels_analytical(self):
        """E_0 = hbar*omega/2 (zero-point energy). Relative error < 1e-6."""
        omega_thz = 10.0
        omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
        expected_E0_eV = 0.5 * HBAR * omega_rad_s / EV

        res = solve_quantum_harmonic_oscillator(
            omega_thz=omega_thz, n_levels=5, mass_amu=1.0
        )
        got_E0 = res.scalars["E_0_eV"]
        rel_err = abs(got_E0 - expected_E0_eV) / expected_E0_eV
        assert rel_err < 1e-6, (
            f"E_0 mismatch: expected {expected_E0_eV:.6e} eV, "
            f"got {got_E0:.6e} eV, rel_err={rel_err:.2e}"
        )

    def test_constant_level_spacing(self):
        """E_{n+1} - E_n = hbar*omega for all n. Check to 1e-6 relative."""
        omega_thz = 5.0
        omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
        expected_spacing_eV = HBAR * omega_rad_s / EV

        res = solve_quantum_harmonic_oscillator(omega_thz=omega_thz, n_levels=5)
        for n in range(4):
            E_n = res.scalars[f"E_{n}_eV"]
            E_np1 = res.scalars[f"E_{n+1}_eV"]
            spacing = E_np1 - E_n
            rel_err = abs(spacing - expected_spacing_eV) / expected_spacing_eV
            assert rel_err < 1e-6, (
                f"Level spacing between {n} and {n+1}: "
                f"got {spacing:.6e}, expected {expected_spacing_eV:.6e}, "
                f"rel_err={rel_err:.2e}"
            )

    def test_level_spacing_scalar(self):
        """scalars['level_spacing_eV'] should equal hbar*omega."""
        omega_thz = 7.0
        omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
        expected_eV = HBAR * omega_rad_s / EV

        res = solve_quantum_harmonic_oscillator(omega_thz=omega_thz, n_levels=3)
        got = res.scalars["level_spacing_eV"]
        rel_err = abs(got - expected_eV) / expected_eV
        assert rel_err < 1e-6

    def test_zero_point_energy_scalar(self):
        """scalars['zero_point_energy_eV'] == E_0."""
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=4)
        assert abs(res.scalars["zero_point_energy_eV"] - res.scalars["E_0_eV"]) < 1e-15

    def test_normalisation(self):
        """∫|ψ_n|²dx = 1 for all n to within 1e-5 (Hermite functions on finite grid)."""
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=5, mass_amu=1.0)
        x_nm = np.array(res.arrays["x_nm"])
        x_m = x_nm * 1e-9

        for n in range(5):
            prob_n = np.array(res.arrays[f"prob_{n}"])
            norm = float(np.trapezoid(prob_n, x_m))
            assert abs(norm - 1.0) < 1e-5, (
                f"psi_{n}: norm = {norm:.8f}, deviation = {abs(norm-1.0):.2e}"
            )

    def test_error_estimate_small(self):
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=5)
        assert res.error_estimate is not None
        assert res.error_estimate < 1e-4  # Hermite on finite grid; a little more generous

    def test_arrays_present(self):
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=3)
        assert "x_nm" in res.arrays
        assert "V_eV" in res.arrays
        assert "classical_turning_points_nm" in res.arrays
        for n in range(3):
            assert f"psi_{n}" in res.arrays
            assert f"prob_{n}" in res.arrays

    def test_plot_exists(self):
        res = solve_quantum_harmonic_oscillator(omega_thz=10.0, n_levels=3)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)

    def test_classical_turning_points(self):
        """x_tp = sqrt(2*E_n / (m*omega^2)). Check n=0 turning point to 1%."""
        omega_thz = 10.0
        omega_rad_s = omega_thz * 1e12 * 2.0 * math.pi
        mass_kg = 1.0 * AMU
        E0_J = 0.5 * HBAR * omega_rad_s
        x_tp_m = math.sqrt(2.0 * E0_J / (mass_kg * omega_rad_s ** 2))
        x_tp_nm_expected = x_tp_m * 1e9

        res = solve_quantum_harmonic_oscillator(omega_thz=omega_thz, n_levels=3)
        x_tp_nm_got = res.arrays["classical_turning_points_nm"][0]
        rel_err = abs(x_tp_nm_got - x_tp_nm_expected) / x_tp_nm_expected
        assert rel_err < 1e-6


# ===========================================================================
# Quantum Tunneling
# ===========================================================================

class TestQuantumTunneling:

    def test_returns_physics_result(self):
        res = solve_quantum_tunneling(V0_eV=5.0, barrier_width_nm=0.5)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "solve_quantum_tunneling"

    def test_transmission_zero_at_low_energy(self):
        """T(0.1 * V0) should be tiny (exponential suppression) — < 1e-3."""
        V0_eV = 5.0
        a_nm = 0.5
        # Evaluate at a single low energy
        E_low = np.array([0.1 * V0_eV])
        res = solve_quantum_tunneling(V0_eV=V0_eV, barrier_width_nm=a_nm,
                                      E_range_eV=E_low)
        T_low = res.arrays["T_quantum"][0]
        assert T_low < 1e-3, f"T at 0.1*V0 = {T_low:.2e}, expected < 1e-3"

    def test_classical_limit(self):
        """For E >> V0, T_quantum → 1. Assert |T(10*V0) - 1| < 0.01."""
        V0_eV = 1.0
        E_high = np.array([10.0 * V0_eV])
        res = solve_quantum_tunneling(V0_eV=V0_eV, barrier_width_nm=0.1,
                                      E_range_eV=E_high)
        T_high = res.arrays["T_quantum"][0]
        assert abs(T_high - 1.0) < 0.01, f"T at 10*V0 = {T_high:.4f}, expected ≈ 1"

    def test_resonance_above_barrier(self):
        """For E > V0, T = 1 when k'*a = n*pi (resonance). Assert max T > 0.999."""
        # Use wide barrier so resonances are clearly resolved
        V0_eV = 1.0
        a_nm = 2.0
        E_above = np.linspace(1.01 * V0_eV, 10.0 * V0_eV, 2000)
        res = solve_quantum_tunneling(V0_eV=V0_eV, barrier_width_nm=a_nm,
                                      E_range_eV=E_above)
        T_arr = np.array(res.arrays["T_quantum"])
        assert np.max(T_arr) > 0.999, (
            f"No resonance found above barrier: max T = {np.max(T_arr):.4f}"
        )

    def test_T_below_V0_less_than_1(self):
        """For all E < V0, T < 1 (quantum tunnelling, never perfect transmission)."""
        V0_eV = 3.0
        E_range = np.linspace(0.01, 0.99 * V0_eV, 100)
        res = solve_quantum_tunneling(V0_eV=V0_eV, barrier_width_nm=0.5,
                                      E_range_eV=E_range)
        T_arr = np.array(res.arrays["T_quantum"])
        assert np.all(T_arr < 1.0), "T should be < 1 for all E < V0"
        assert np.all(T_arr >= 0.0), "T should be non-negative"

    def test_T_increases_with_energy_below_barrier(self):
        """T should be monotonically increasing for E < V0 (wider barrier)."""
        V0_eV = 5.0
        E_range = np.linspace(0.1, 0.95 * V0_eV, 50)
        res = solve_quantum_tunneling(V0_eV=V0_eV, barrier_width_nm=0.5,
                                      E_range_eV=E_range)
        T_arr = np.array(res.arrays["T_quantum"])
        diffs = np.diff(T_arr)
        assert np.all(diffs >= -1e-12), (
            "T(E) should be monotonically increasing for E < V0"
        )

    def test_arrays_present(self):
        res = solve_quantum_tunneling(V0_eV=5.0)
        assert "E_eV" in res.arrays
        assert "T_quantum" in res.arrays
        assert "T_classical" in res.arrays

    def test_classical_step_function(self):
        """T_classical = 0 for E < V0, 1 for E > V0."""
        V0_eV = 3.0
        E_range = np.array([0.5 * V0_eV, 1.5 * V0_eV])
        res = solve_quantum_tunneling(V0_eV=V0_eV, E_range_eV=E_range)
        T_cl = res.arrays["T_classical"]
        assert T_cl[0] == 0.0  # below barrier
        assert T_cl[1] == 1.0  # above barrier

    def test_scalars_present(self):
        res = solve_quantum_tunneling(V0_eV=5.0)
        assert "T_at_V0_over_2" in res.scalars
        assert res.scalars["T_at_V0_over_2"] > 0.0

    def test_plot_exists(self):
        res = solve_quantum_tunneling(V0_eV=5.0)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path)


# ===========================================================================
# Wavepacket
# ===========================================================================

class TestSimulateWavepacket:

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expected_group_velocity(k0_invnm: float, mass_amu: float) -> float:
        """v_g = hbar * k0 / m  (SI)."""
        k0_m = k0_invnm * 1e9
        mass_kg = mass_amu * AMU
        return HBAR * k0_m / mass_kg

    # ------------------------------------------------------------------
    # Basic structure
    # ------------------------------------------------------------------

    def test_returns_physics_result(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=256, n_t=100)
        assert isinstance(res, PhysicsResult)
        assert res.function_name == "simulate_wavepacket"

    def test_arrays_present(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=128, n_t=60)
        assert "x_nm" in res.arrays
        assert "t_fs_snapshots" in res.arrays
        assert "norm_history" in res.arrays
        assert "prob_density_0" in res.arrays
        assert "prob_density_19" in res.arrays

    def test_scalars_present(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=128, n_t=60)
        assert "group_velocity_m_s" in res.scalars

    # ------------------------------------------------------------------
    # Free propagation — norm conservation
    # ------------------------------------------------------------------

    def test_free_packet_norm_conserved(self):
        """Free propagation: all saved norms > 0.98 (absorbers eat only edges)."""
        res = simulate_wavepacket(
            x_range_nm=30.0, k0_invnm=3.0, sigma_nm=1.5,
            V_type="free", t_max_fs=20.0, n_x=400, n_t=200,
            mass_amu=1.0,
        )
        norms = res.arrays["norm_history"]
        for i, n in enumerate(norms):
            assert n > 0.98, f"Snapshot {i}: norm = {n:.4f} < 0.98"

    # ------------------------------------------------------------------
    # Free propagation — group velocity
    # ------------------------------------------------------------------

    def test_free_packet_group_velocity(self):
        """Measured v_g should match hbar*k0/m within 25%.

        Using electron mass (≈5.486e-4 amu) so that v_g ≈ 5.8e5 m/s and the
        packet travels ~17 nm in 30 fs — clearly observable in a 40 nm grid.
        A proton (1 amu) at the same k0 moves only ~0.01 nm: unmeasurable.
        """
        k0_invnm = 5.0
        mass_amu = M_E / AMU          # electron mass in amu ≈ 5.486e-4
        expected_vg = self._expected_group_velocity(k0_invnm, mass_amu)

        res = simulate_wavepacket(
            x_range_nm=40.0, k0_invnm=k0_invnm, sigma_nm=1.0,
            V_type="free", t_max_fs=30.0, n_x=512, n_t=300,
            mass_amu=mass_amu,
        )
        measured_vg = abs(res.scalars["group_velocity_m_s"])
        rel_err = abs(measured_vg - expected_vg) / (expected_vg + 1e-300)
        assert rel_err < 0.25, (
            f"Group velocity: measured={measured_vg:.3e} m/s, "
            f"expected={expected_vg:.3e} m/s, rel_err={rel_err:.2%}"
        )

    # ------------------------------------------------------------------
    # Barrier tunnelling
    # ------------------------------------------------------------------

    def test_barrier_transmission(self):
        """With V0 = 0.5 * KE, transmission should be 0 < T < 1 (tunnelling)."""
        k0_invnm = 3.0
        k0_m = k0_invnm * 1e9
        mass_kg = 1.0 * AMU
        KE_eV = (HBAR * k0_m) ** 2 / (2.0 * mass_kg * EV)
        V0_eV = 0.5 * KE_eV   # barrier is half the kinetic energy

        res = simulate_wavepacket(
            x_range_nm=30.0, k0_invnm=k0_invnm, sigma_nm=1.0,
            V_type="barrier",
            V_params={"V0_eV": V0_eV, "width_nm": 1.0},
            t_max_fs=40.0, n_x=400, n_t=400,
            mass_amu=1.0,
        )
        T = res.scalars.get("transmission_coefficient", None)
        assert T is not None, "transmission_coefficient not in scalars for barrier run"
        assert 0.0 < T < 1.0, (
            f"Expected 0 < T < 1 for tunnelling scenario, got T = {T:.4f}"
        )

    # ------------------------------------------------------------------
    # Harmonic potential — norm stability
    # ------------------------------------------------------------------

    def test_harmonic_oscillator_stable(self):
        """Wavepacket in harmonic potential: norm > 0.9 throughout."""
        res = simulate_wavepacket(
            x_range_nm=15.0, k0_invnm=0.0, sigma_nm=0.5,
            V_type="harmonic",
            V_params={"omega_thz": 0.5},
            t_max_fs=30.0, n_x=300, n_t=300,
            mass_amu=1.0,
        )
        norms = res.arrays["norm_history"]
        for i, n in enumerate(norms):
            assert n > 0.9, (
                f"Harmonic wavepacket snapshot {i}: norm = {n:.4f} < 0.9"
            )

    # ------------------------------------------------------------------
    # Output files
    # ------------------------------------------------------------------

    def test_plot_exists(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=128, n_t=60)
        assert res.plot_path is not None
        assert os.path.exists(res.plot_path), f"Plot not found: {res.plot_path}"

    def test_animation_exists(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=128, n_t=60)
        assert res.animation_path is not None
        assert os.path.exists(res.animation_path), (
            f"Animation not found: {res.animation_path}"
        )

    # ------------------------------------------------------------------
    # V_eV array present for non-free runs
    # ------------------------------------------------------------------

    def test_V_eV_array_present_for_barrier(self):
        res = simulate_wavepacket(
            V_type="barrier", V_params={"V0_eV": 1.0, "width_nm": 1.0},
            t_max_fs=5.0, n_x=128, n_t=50,
        )
        assert "V_eV" in res.arrays

    def test_V_eV_not_present_for_free(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=5.0, n_x=128, n_t=50)
        assert "V_eV" not in res.arrays

    # ------------------------------------------------------------------
    # Snapshot count
    # ------------------------------------------------------------------

    def test_exactly_20_snapshots(self):
        res = simulate_wavepacket(V_type="free", t_max_fs=10.0, n_x=128, n_t=100)
        assert len(res.arrays["t_fs_snapshots"]) == 20
        assert len(res.arrays["norm_history"]) == 20
        for i in range(20):
            assert f"prob_density_{i}" in res.arrays


# ===========================================================================
# Tool registry integration
# ===========================================================================

class TestQuantumRegistry:

    def test_functions_registered(self):
        from physics_engine._registry import TOOL_REGISTRY
        expected = {
            "solve_infinite_square_well",
            "solve_quantum_harmonic_oscillator",
            "solve_quantum_tunneling",
            "simulate_wavepacket",
        }
        for name in expected:
            assert name in TOOL_REGISTRY, f"'{name}' not found in TOOL_REGISTRY"

    def test_registry_entries_complete(self):
        from physics_engine._registry import TOOL_REGISTRY
        required_fields = ("name", "description", "equation", "category",
                           "parameters", "returns", "callable")
        for name in (
            "solve_infinite_square_well",
            "solve_quantum_harmonic_oscillator",
            "solve_quantum_tunneling",
            "simulate_wavepacket",
        ):
            entry = TOOL_REGISTRY[name]
            for field in required_fields:
                assert field in entry, (
                    f"Field '{field}' missing from TOOL_REGISTRY['{name}']"
                )

    def test_callables_are_callable(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in (
            "solve_infinite_square_well",
            "solve_quantum_harmonic_oscillator",
            "solve_quantum_tunneling",
            "simulate_wavepacket",
        ):
            fn = TOOL_REGISTRY[name]["callable"]
            assert callable(fn), f"TOOL_REGISTRY['{name}']['callable'] is not callable"

    def test_category_correct(self):
        from physics_engine._registry import TOOL_REGISTRY
        for name in (
            "solve_infinite_square_well",
            "solve_quantum_harmonic_oscillator",
            "solve_quantum_tunneling",
            "simulate_wavepacket",
        ):
            assert TOOL_REGISTRY[name]["category"] == "simulations/quantum"
