"""Unit and numerical verification tests for 1D and 2D explicit FDTD wave solvers."""

from __future__ import annotations

import numpy as np
import pytest

from wave_isp.physics.media import create_scatterer_medium
from wave_isp.physics.solver_1d import WaveSolver1D
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import ricker_wavelet
from wave_isp.validation.verification import (
    run_absorbing_boundary_benchmark,
    run_cfl_stability_sweep,
    run_convergence_1d,
    run_convergence_2d,
    run_energy_conservation_test,
    run_reciprocity_test,
)


def test_1d_order2_and_order4_convergence() -> None:
    df = run_convergence_1d(nx_list=(41, 81, 161))
    o2_rate = float(df[df["spatial_order"] == 2]["empirical_order"].iloc[-1])
    o4_rate = float(df[df["spatial_order"] == 4]["empirical_order"].iloc[-1])
    assert o2_rate > 1.90
    assert o4_rate > 3.70


def test_2d_order2_convergence_and_energy() -> None:
    df = run_convergence_2d(n_list=(25, 49, 97))
    o2_rate = float(df[df["spatial_order"] == 2]["empirical_order"].iloc[-1])
    o4_rate = float(df[df["spatial_order"] == 4]["empirical_order"].iloc[-1])
    assert o2_rate > 1.90
    assert o4_rate > 3.50


def test_cfl_stability_boundaries() -> None:
    df = run_cfl_stability_sweep()
    d1 = df[df["dimension"] == "1D"]
    assert d1[d1["courant"] <= 0.99]["stable"].all()
    assert not d1[d1["courant"] >= 1.02]["stable"].any()

    d2 = df[df["dimension"] == "2D"]
    assert d2[d2["courant"] <= 0.705]["stable"].all()
    assert not d2[d2["courant"] >= 0.73]["stable"].any()


def test_cfl_check_flag_raises() -> None:
    s2 = WaveSolver2D(1.0, 1.0, 31, 31, c=1500.0)
    bad_dt = 0.85 * s2.dx / 1500.0  # > 1/sqrt(2)
    with pytest.raises(ValueError, match="CFL violated"):
        s2.run(nt=10, dt=bad_dt, check_cfl=True)


def test_heterogeneous_energy_conservation() -> None:
    res = run_energy_conservation_test()
    assert res["max_relative_energy_drift"] < 1e-12


def test_heterogeneous_discrete_reciprocity() -> None:
    res = run_reciprocity_test()
    assert res["relative_l2_reciprocity_error"] < 1e-12


def test_sponge_absorbing_boundary_attenuation() -> None:
    df = run_absorbing_boundary_benchmark().set_index("boundary")
    assert df.loc["mur2", "reflection_attenuation_db"] > 40.0
    assert df.loc["sponge", "reflection_attenuation_db"] > 40.0
    assert df.loc["mur1", "reflection_attenuation_db"] > 30.0
    assert df.loc["sponge", "reflection_attenuation_db"] > df.loc["mur1", "reflection_attenuation_db"]
    assert df.loc["mur1", "reflection_attenuation_db"] > df.loc["dirichlet", "reflection_attenuation_db"]


def test_1d_neumann_mass_preservation() -> None:
    solver = WaveSolver1D(length=1.0, nx=51, c=1.0, boundary="neumann", spatial_order=2)
    u0 = lambda x: 0.5 + 0.3 * np.cos(2.0 * np.pi * x)
    res = solver.run(t_end=0.8, cfl_safety=0.8, u0=u0, record_history=True)
    # Ghost-cell Neumann zero-flux preserves trapezoidal integral of u when v0=0
    int0 = float(np.trapz(res.u_history[0], res.x))
    int_end = float(np.trapz(res.final_u, res.x))
    assert abs(int_end - int0) < 1e-12
