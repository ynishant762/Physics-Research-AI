"""Tests for physics_engine.advanced.electromagnetics"""

import os
import math
import numpy as np
import pytest
from physics_engine.advanced.electromagnetics import simulate_fdtd_2d
from physics_engine._types import PhysicsResult


def test_returns_result():
    """Basic run returns a PhysicsResult."""
    result = simulate_fdtd_2d(grid_nx=32, grid_ny=32, n_steps=50)
    assert isinstance(result, PhysicsResult)


def test_field_shape():
    """Ez_final should have Nx*Ny elements."""
    Nx, Ny = 32, 32
    result = simulate_fdtd_2d(grid_nx=Nx, grid_ny=Ny, n_steps=50)
    assert len(result.arrays["Ez_final"]) == Nx * Ny, (
        f"Expected {Nx*Ny} elements, got {len(result.arrays['Ez_final'])}"
    )


def test_courant_em_valid():
    """Courant number should satisfy stability: <= 1/sqrt(2) + small tolerance."""
    result = simulate_fdtd_2d(grid_nx=32, grid_ny=32, n_steps=50)
    courant = result.scalars["courant_EM"]
    limit = 1.0 / math.sqrt(2.0)
    assert courant <= limit + 0.01, (
        f"Courant number {courant:.6f} exceeds stability limit {limit:.6f}"
    )


def test_wave_propagates():
    """After enough steps, Ez field should have non-zero values away from the source.

    We place the source at the centre and check that the field has spread to
    a cell more than 5 cells away from the source.
    """
    Nx, Ny = 50, 50
    result = simulate_fdtd_2d(
        grid_nx=Nx, grid_ny=Ny, n_steps=150,
        source_type="point", source_x=0.5, source_y=0.5,
    )
    Ez_final = np.array(result.arrays["Ez_final"]).reshape(Nx, Ny)
    src_i = Nx // 2
    src_j = Ny // 2
    max_abs = 0.0
    for i in range(Nx):
        for j in range(Ny):
            dist = math.sqrt((i - src_i) ** 2 + (j - src_j) ** 2)
            if dist > 5:
                max_abs = max(max_abs, abs(Ez_final[i, j]))
    assert max_abs > 0.0, (
        "Ez field did not spread beyond 5 cells from source — wave did not propagate."
    )


def test_plot_exists():
    """Plot file must be created on disk."""
    result = simulate_fdtd_2d(grid_nx=32, grid_ny=32, n_steps=50)
    assert result.plot_path is not None
    assert os.path.isfile(result.plot_path), f"Plot not found: {result.plot_path}"


def test_animation_exists():
    """Animation GIF must be created on disk."""
    result = simulate_fdtd_2d(grid_nx=32, grid_ny=32, n_steps=50)
    assert result.animation_path is not None
    assert os.path.isfile(result.animation_path), (
        f"Animation not found: {result.animation_path}"
    )
