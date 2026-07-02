"""FastAPI integration tests for the simulation API endpoints."""

import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI

from api.simulation import router

# Isolated app — no lifespan, no external services
app = FastAPI()
app.include_router(router)
client = TestClient(app)


# ── GET /catalog ───────────────────────────────────────────────────────────────

class TestCatalogEndpoint:

    def test_returns_all_simulations(self):
        r = client.get("/catalog")
        assert r.status_code == 200
        data = r.json()
        assert "simulations" in data
        assert len(data["simulations"]) == 12

    def test_filter_classical(self):
        r = client.get("/catalog?category=classical")
        assert r.status_code == 200
        sims = r.json()["simulations"]
        assert len(sims) == 3
        assert all(s["category"] == "classical" for s in sims)

    def test_filter_quantum(self):
        r = client.get("/catalog?category=quantum")
        assert r.status_code == 200
        assert len(r.json()["simulations"]) == 3

    def test_filter_unknown_category_returns_empty(self):
        r = client.get("/catalog?category=nonexistent")
        assert r.status_code == 200
        assert r.json()["simulations"] == []

    def test_each_simulation_has_required_fields(self):
        r = client.get("/catalog")
        for sim in r.json()["simulations"]:
            for field in ("name", "display_name", "category", "description", "parameters"):
                assert field in sim, f"Missing field '{field}' in {sim.get('name')}"


# ── GET /catalog/{name} ────────────────────────────────────────────────────────

class TestCatalogDetail:

    def test_known_simulation(self):
        r = client.get("/catalog/projectile_motion")
        assert r.status_code == 200
        data = r.json()
        assert data["name"] == "projectile_motion"
        assert len(data["parameters"]) > 0

    def test_unknown_simulation_404(self):
        r = client.get("/catalog/does_not_exist")
        assert r.status_code == 404

    def test_parameters_have_correct_structure(self):
        r = client.get("/catalog/harmonic_oscillator")
        assert r.status_code == 200
        for p in r.json()["parameters"]:
            assert "name" in p
            assert "type" in p
            assert "default" in p


# ── POST /run/{name} ───────────────────────────────────────────────────────────

class TestRunEndpoint:

    def test_run_standing_waves_default(self):
        r = client.post("/run/standing_waves", json={"params": {}})
        assert r.status_code == 200
        data = r.json()
        assert "series" in data
        assert "scalars" in data
        assert "meta" in data

    def test_run_with_custom_params(self):
        r = client.post("/run/projectile_motion", json={
            "params": {"v0": 50.0, "angle_deg": 30.0, "mass": 2.0, "drag": 0.0, "g": 9.81}
        })
        assert r.status_code == 200
        assert r.json()["scalars"]["max_height_m"] > 0

    def test_run_unknown_simulation_404(self):
        r = client.post("/run/no_such_sim", json={"params": {}})
        assert r.status_code == 404

    def test_run_invalid_param_422(self):
        # v0 = -100 is below minimum
        r = client.post("/run/projectile_motion", json={
            "params": {"v0": -100.0}
        })
        assert r.status_code == 422

    def test_run_timeout_too_high_422(self):
        r = client.post("/run/standing_waves", json={"params": {}, "timeout": 999.0})
        assert r.status_code == 422

    def test_run_meta_fields(self):
        r = client.post("/run/wave_interference", json={"params": {}})
        assert r.status_code == 200
        meta = r.json()["meta"]
        assert meta["simulation"] == "wave_interference"
        assert meta["category"] == "waves"
        assert "params_used" in meta

    def test_run_maxwell_boltzmann(self):
        r = client.post("/run/maxwell_boltzmann", json={
            "params": {"T_K": 500.0, "mass_amu": 4.0, "T2_K": 0.0, "T3_K": 0.0}
        })
        assert r.status_code == 200
        scalars = r.json()["scalars"]
        assert "T1_most_probable_m_s" in scalars

    def test_run_quantum_tunneling(self):
        r = client.post("/run/quantum_tunneling", json={
            "params": {"V0_eV": 2.0, "a_nm": 0.5, "mass_amu": 1.0, "E_max_eV": 4.0}
        })
        assert r.status_code == 200
        T_vals = r.json()["series"][0]["y"]
        assert all(0.0 <= t <= 1.0 for t in T_vals)

    def test_run_all_12_simulations(self):
        """Smoke-test every simulation with default parameters."""
        r = client.get("/catalog")
        for sim in r.json()["simulations"]:
            name = sim["name"]
            resp = client.post(f"/run/{name}", json={"params": {}})
            assert resp.status_code == 200, (
                f"Simulation '{name}' failed with {resp.status_code}: {resp.text[:200]}"
            )
