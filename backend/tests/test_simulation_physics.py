"""Unit tests for all 12 physics simulation functions."""

import pytest
import numpy as np

from simulation.physics.classical import projectile_motion, harmonic_oscillator, double_pendulum
from simulation.physics.quantum import particle_in_box, quantum_harmonic_oscillator, quantum_tunneling
from simulation.physics.waves import wave_interference, standing_waves, doppler_effect
from simulation.physics.thermo import maxwell_boltzmann, heat_diffusion_1d, ideal_gas_pv


# ── Shared assertions ──────────────────────────────────────────────────────────

def _assert_series(result, expected_ids):
    """Check that result has the expected series IDs and correct x/y list format."""
    ids = {s["id"] for s in result["series"]}
    for eid in expected_ids:
        assert eid in ids, f"Missing series id '{eid}'"
    for s in result["series"]:
        assert isinstance(s["x"], list)
        assert isinstance(s["y"], list)
        assert len(s["x"]) == len(s["y"])
        assert len(s["x"]) > 0

def _assert_scalars(result, *keys):
    for k in keys:
        assert k in result["scalars"], f"Missing scalar '{k}'"


# ── Classical mechanics ────────────────────────────────────────────────────────

class TestProjectileMotion:
    def test_default_output_shape(self):
        r = projectile_motion()
        _assert_series(r, ["trajectory", "energy"])
        _assert_scalars(r, "max_height_m", "range_m", "time_of_flight_s", "initial_KE_J")

    def test_45_degree_symmetry(self):
        r = projectile_motion(v0=30, angle_deg=45, mass=1, drag=0, g=9.81)
        assert r["scalars"]["max_height_m"] == pytest.approx(22.94, rel=0.02)
        assert r["scalars"]["range_m"] == pytest.approx(91.74, rel=0.02)

    def test_zero_launch_angle_zero_height(self):
        r = projectile_motion(v0=10, angle_deg=0.1, mass=1, drag=0, g=9.81)
        assert r["scalars"]["max_height_m"] < 0.1

    def test_drag_reduces_range(self):
        no_drag   = projectile_motion(v0=30, angle_deg=45, drag=0.0)
        with_drag = projectile_motion(v0=30, angle_deg=45, drag=0.5)
        assert with_drag["scalars"]["range_m"] < no_drag["scalars"]["range_m"]

    def test_initial_KE(self):
        r = projectile_motion(v0=10, mass=2)
        assert r["scalars"]["initial_KE_J"] == pytest.approx(0.5 * 2 * 100, rel=0.01)


class TestHarmonicOscillator:
    def test_output_series_keys(self):
        r = harmonic_oscillator()
        _assert_series(r, ["displacement", "energy", "spectrum"])
        _assert_scalars(r, "natural_freq_rad_s", "damped_freq_rad_s", "quality_factor", "regime")

    def test_underdamped_regime(self):
        r = harmonic_oscillator(omega0=2.0, gamma=0.1)
        assert r["scalars"]["regime"] == "underdamped"

    def test_overdamped_regime(self):
        r = harmonic_oscillator(omega0=2.0, gamma=3.0)
        assert r["scalars"]["regime"] == "overdamped"

    def test_critical_damping_regime(self):
        r = harmonic_oscillator(omega0=2.0, gamma=2.0)
        assert r["scalars"]["regime"] == "critical"

    def test_damped_freq_less_than_natural(self):
        r = harmonic_oscillator(omega0=5.0, gamma=1.0)
        assert r["scalars"]["damped_freq_rad_s"] < r["scalars"]["natural_freq_rad_s"]

    def test_quality_factor_formula(self):
        r = harmonic_oscillator(omega0=10.0, gamma=0.5)
        assert r["scalars"]["quality_factor"] == pytest.approx(10.0, rel=0.01)


class TestDoublePendulum:
    def test_output_series_count(self):
        r = double_pendulum(t_max=5.0)
        _assert_series(r, ["bob1_trace", "bob2_trace", "theta1", "theta2"])

    def test_max_reach(self):
        r = double_pendulum(L1=1.0, L2=1.5)
        assert r["scalars"]["max_reach_m"] == pytest.approx(2.5)

    def test_bob2_height_within_reach(self):
        r = double_pendulum(L1=1.0, L2=1.0)
        assert abs(r["scalars"]["bob2_max_height_m"]) <= 2.0


# ── Quantum mechanics ──────────────────────────────────────────────────────────

class TestParticleInBox:
    def test_output_format(self):
        r = particle_in_box(n_levels=3)
        _assert_scalars(r, "ground_state_energy_eV", "energy_levels_eV", "E_ratio_n2_n1")
        assert len(r["scalars"]["energy_levels_eV"]) == 3

    def test_energy_scaling(self):
        r = particle_in_box(n_levels=4)
        E = r["scalars"]["energy_levels_eV"]
        # En ∝ n² → E2/E1 = 4, E3/E1 = 9
        assert E[1] / E[0] == pytest.approx(4.0, rel=1e-4)
        assert E[2] / E[0] == pytest.approx(9.0, rel=1e-4)

    def test_ground_state_positive(self):
        r = particle_in_box()
        assert r["scalars"]["ground_state_energy_eV"] > 0

    def test_heavier_mass_lower_energy(self):
        light = particle_in_box(mass_amu=1.0)
        heavy = particle_in_box(mass_amu=10.0)
        assert heavy["scalars"]["ground_state_energy_eV"] < light["scalars"]["ground_state_energy_eV"]


class TestQuantumHarmonicOscillator:
    def test_output_series_count(self):
        r = quantum_harmonic_oscillator(n_levels=3)
        # 2 series per level (psi + prob)
        n_series = len([s for s in r["series"] if s["id"].startswith("psi_") or s["id"].startswith("prob_")])
        assert n_series == 6

    def test_zero_point_energy_positive(self):
        r = quantum_harmonic_oscillator(n_levels=2)
        assert r["scalars"]["zero_point_energy_eV"] > 0

    def test_energy_levels_equally_spaced(self):
        r = quantum_harmonic_oscillator(n_levels=4)
        E = r["scalars"]["energy_levels_eV"]
        spacing = [E[i+1] - E[i] for i in range(len(E)-1)]
        for s in spacing:
            assert s == pytest.approx(spacing[0], rel=1e-5)

    def test_char_length_positive(self):
        r = quantum_harmonic_oscillator()
        assert r["scalars"]["char_length_nm"] > 0


class TestQuantumTunneling:
    def test_output_series(self):
        r = quantum_tunneling()
        _assert_series(r, ["transmission", "classical"])

    def test_transmission_range(self):
        r = quantum_tunneling(V0_eV=2.0, a_nm=0.5)
        T_vals = r["series"][0]["y"]
        assert all(0.0 <= t <= 1.0 for t in T_vals)

    def test_tunneling_below_barrier_nonzero(self):
        r = quantum_tunneling(V0_eV=2.0, a_nm=0.5, mass_amu=1.0)
        # At E=V0/2: quantum T > 0, classical T = 0
        assert r["scalars"]["T_at_half_V0"] > 0.0

    def test_classical_step_function(self):
        r = quantum_tunneling(V0_eV=2.0, E_max_eV=4.0)
        classical = r["series"][1]["y"]
        E_vals    = r["series"][1]["x"]
        for E, T in zip(E_vals, classical):
            if E < 2.0:
                assert T == pytest.approx(0.0)
            else:
                assert T == pytest.approx(1.0)

    def test_wide_barrier_suppresses_tunneling(self):
        thin = quantum_tunneling(V0_eV=2.0, a_nm=0.1)
        wide = quantum_tunneling(V0_eV=2.0, a_nm=2.0)
        assert wide["scalars"]["T_at_half_V0"] < thin["scalars"]["T_at_half_V0"]


# ── Wave physics ───────────────────────────────────────────────────────────────

class TestWaveInterference:
    def test_output_series(self):
        r = wave_interference()
        _assert_series(r, ["intensity", "envelope"])

    def test_fringe_spacing_formula(self):
        # fringe = L×λ/d
        r = wave_interference(wavelength_nm=500, slit_sep_um=10, screen_dist_m=1.0)
        expected_mm = 1.0 * 500e-9 / 10e-6 * 1e3   # = 50 mm
        assert r["scalars"]["fringe_spacing_mm"] == pytest.approx(expected_mm, rel=0.01)

    def test_single_slit_no_fringes(self):
        r = wave_interference(n_slits=1)
        assert r["scalars"]["n_visible_fringes"] == 0

    def test_intensity_peak_at_center(self):
        r = wave_interference(n_slits=2)
        y = r["series"][0]["y"]
        x = r["series"][0]["x"]
        center_idx = min(range(len(x)), key=lambda i: abs(x[i]))
        peak_idx   = y.index(max(y))
        assert abs(peak_idx - center_idx) <= 5  # within 5 samples of centre


class TestStandingWaves:
    def test_output_series_count(self):
        r = standing_waves(n_modes=4)
        mode_ids = [s["id"] for s in r["series"] if s["id"].startswith("mode_")]
        assert len(mode_ids) == 4

    def test_fundamental_frequency(self):
        L, tension, mu = 1.0, 10.0, 0.01
        r = standing_waves(L=L, tension=tension, mu=mu, n_modes=2)
        v  = (tension / mu) ** 0.5
        f1 = v / (2 * L)
        assert r["scalars"]["fundamental_freq_Hz"] == pytest.approx(f1, rel=1e-4)

    def test_harmonic_ratios(self):
        r = standing_waves(n_modes=3)
        freqs = r["scalars"]["harmonic_freqs_Hz"]
        assert freqs[1] / freqs[0] == pytest.approx(2.0, rel=1e-4)
        assert freqs[2] / freqs[0] == pytest.approx(3.0, rel=1e-4)

    def test_wave_speed(self):
        r = standing_waves(tension=16.0, mu=0.04)
        assert r["scalars"]["wave_speed_m_s"] == pytest.approx(20.0, rel=1e-4)


class TestDopplerEffect:
    def test_output_series(self):
        r = doppler_effect()
        _assert_series(r, ["frequency", "mach"])

    def test_approaching_source_raises_frequency(self):
        r = doppler_effect(f0=440, v_medium=343)
        assert r["scalars"]["f_at_approach_max_Hz"] > 440

    def test_receding_source_lowers_frequency(self):
        r = doppler_effect(f0=440, v_medium=343)
        assert r["scalars"]["f_at_recede_max_Hz"] < 440

    def test_no_sonic_boom_below_mach1(self):
        r = doppler_effect(f0=440, v_medium=343)
        assert not r["scalars"]["sonic_boom_occurs"]

    def test_relativistic_mode(self):
        r = doppler_effect(f0=440, v_medium=343, relativistic=True)
        assert r["scalars"]["f_at_approach_max_Hz"] > 440


# ── Thermodynamics ─────────────────────────────────────────────────────────────

class TestMaxwellBoltzmann:
    def test_output_series_single_temp(self):
        r = maxwell_boltzmann(T_K=300, mass_amu=4)
        _assert_series(r, ["f_T1"])
        _assert_scalars(r, "T1_most_probable_m_s", "T1_mean_speed_m_s", "T1_rms_speed_m_s")

    def test_two_temperature_comparison(self):
        r = maxwell_boltzmann(T_K=300, mass_amu=4, T2_K=600)
        ids = {s["id"] for s in r["series"]}
        assert "f_T1" in ids and "f_T2" in ids

    def test_speed_ordering(self):
        r = maxwell_boltzmann(T_K=300, mass_amu=4)
        sc = r["scalars"]
        vp = sc["T1_most_probable_m_s"]
        vm = sc["T1_mean_speed_m_s"]
        vr = sc["T1_rms_speed_m_s"]
        # v_p < v_mean < v_rms always holds
        assert vp < vm < vr

    def test_higher_temp_higher_speeds(self):
        r_lo = maxwell_boltzmann(T_K=300, mass_amu=4)
        r_hi = maxwell_boltzmann(T_K=1200, mass_amu=4)
        assert r_hi["scalars"]["T1_rms_speed_m_s"] > r_lo["scalars"]["T1_rms_speed_m_s"]

    def test_most_probable_speed_formula(self):
        # v_p = sqrt(2kT/m)
        import math
        KB, AMU = 1.380649e-23, 1.66053906660e-27
        T, mass = 500.0, 2.0
        expected = math.sqrt(2 * KB * T / (mass * AMU))
        r = maxwell_boltzmann(T_K=T, mass_amu=mass)
        assert r["scalars"]["T1_most_probable_m_s"] == pytest.approx(expected, rel=0.001)


class TestHeatDiffusion1D:
    def test_output_format(self):
        r = heat_diffusion_1d(t_final=100, n_snap=3)
        assert r["scalars"]["stability"] == "stable"
        assert r["scalars"]["courant_number"] < 0.5
        # t=0 + n_snap snapshots + steady_state
        assert len(r["series"]) >= 3

    def test_boundary_conditions_respected(self):
        r = heat_diffusion_1d(T_left=100, T_right=0, T_init=0)
        # Check the last time snapshot: boundaries should be correct
        last = r["series"][-2]  # -1 is steady state
        assert last["y"][0] == pytest.approx(100.0, abs=0.01)
        assert last["y"][-1] == pytest.approx(0.0, abs=0.01)

    def test_steady_state_is_linear(self):
        r = heat_diffusion_1d(T_left=100, T_right=0)
        ss = next(s for s in r["series"] if s["id"] == "steady_state")
        x, y = ss["x"], ss["y"]
        expected = [100.0 - 100.0 * xi / x[-1] for xi in x]
        for actual, exp in zip(y, expected):
            assert actual == pytest.approx(exp, abs=0.01)

    def test_diffusion_length(self):
        import math
        alpha, t_final = 1e-4, 400
        r = heat_diffusion_1d(alpha=alpha, t_final=t_final)
        assert r["scalars"]["diffusion_length_m"] == pytest.approx(math.sqrt(alpha * t_final), rel=1e-4)


class TestIdealGasPV:
    def test_output_series(self):
        r = ideal_gas_pv()
        _assert_series(r, ["isothermal", "adiabatic", "isobaric", "isochoric"])

    def test_initial_pressure(self):
        # P0 = nRT/V = 1×8.314×300/(22.4e-3)
        R = 8.314462618
        expected_kPa = 1.0 * R * 300.0 / (22.4e-3) / 1e3
        r = ideal_gas_pv(n_mol=1, T0_K=300, V0_L=22.4)
        assert r["scalars"]["initial_pressure_kPa"] == pytest.approx(expected_kPa, rel=0.01)

    def test_isothermal_pressure_decreases_with_volume(self):
        r = ideal_gas_pv()
        P = r["series"][0]["y"]  # isothermal
        assert P[0] > P[-1]

    def test_adiabatic_steeper_than_isothermal(self):
        r = ideal_gas_pv(gamma=1.4)
        P_iso = r["series"][0]["y"]
        P_ad  = r["series"][1]["y"]
        # Adiabatic drops faster — final pressure lower than isothermal
        assert P_ad[-1] < P_iso[-1]

    def test_work_done_isothermal_positive(self):
        r = ideal_gas_pv()
        assert r["scalars"]["work_done_iso_J"] > 0
