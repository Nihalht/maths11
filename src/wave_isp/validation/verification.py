"""Rigorous numerical verification suite for the 1D and 2D explicit FDTD solvers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wave_isp.physics.media import create_scatterer_medium
from wave_isp.physics.solver_1d import WaveSolver1D
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import ricker_wavelet


def run_convergence_1d(
    nx_list: tuple[int, ...] = (41, 81, 161, 321, 641),
    c: float = 1.0,
    length: float = 1.0,
    mode: int = 3,
    t_target: float = 1.25,
) -> pd.DataFrame:
    """Measure 1D grid convergence against exact standing wave mode."""
    k = mode * np.pi / length
    omega = c * k
    rows: list[dict] = []

    for order in (2, 4):
        prev_l2 = None
        for nx in nx_list:
            solver = WaveSolver1D(
                length=length,
                nx=nx,
                c=c,
                boundary="dirichlet",
                spatial_order=order,
            )
            # For order=4, scale dt ~ dx^2 so spatial O(h^4) error is not masked by O(dt^2)
            if order == 2:
                dt = 0.5 * solver.dx / c
            else:
                dt = 0.4 * (solver.dx ** 2) * (nx_list[0] - 1) / c
                dt = min(dt, solver.max_dt(safety=0.75))

            nt = max(int(round(t_target / dt)), 2)
            t_actual = nt * dt
            u0 = lambda x: np.sin(k * x)
            v0 = lambda x: np.zeros_like(x)
            res = solver.run(t_end=t_actual, dt=dt, u0=u0, v0=v0, record_history=False)

            u_exact = np.sin(k * res.x) * np.cos(omega * res.t[-1])
            err = res.final_u - u_exact
            l2 = float(np.sqrt(np.mean(err ** 2)))
            linf = float(np.max(np.abs(err)))
            rate = float(np.log2(prev_l2 / l2)) if prev_l2 is not None and l2 > 0 else np.nan
            prev_l2 = l2
            rows.append(
                {
                    "dimension": "1D",
                    "spatial_order": order,
                    "nx": nx,
                    "dx": solver.dx,
                    "dt": dt,
                    "courant": res.courant,
                    "l2_error": l2,
                    "linf_error": linf,
                    "empirical_order": rate,
                }
            )
    return pd.DataFrame(rows)


def run_convergence_2d(
    n_list: tuple[int, ...] = (25, 49, 97, 193),
    c: float = 1.0,
    lx: float = 1.0,
    ly: float = 1.0,
    modes: tuple[int, int] = (2, 3),
    t_target: float = 0.6,
) -> pd.DataFrame:
    """Measure 2D spatial/temporal convergence against exact membrane eigenmode."""
    mx, my = modes
    kx = mx * np.pi / lx
    ky = my * np.pi / ly
    omega = c * np.hypot(kx, ky)
    rows: list[dict] = []

    for order in (2, 4):
        prev_l2 = None
        for n in n_list:
            solver = WaveSolver2D(
                lx=lx,
                ly=ly,
                nx=n,
                ny=n,
                c=c,
                boundary="dirichlet",
                spatial_order=order,
            )
            if order == 2:
                dt = 0.45 * solver.dx / c
            else:
                # Keep dt small enough to reveal O(h^4) spatial convergence on interior
                dt = min(0.35 * (solver.dx ** 2) * (n_list[0] - 1) / c, solver.max_dt(safety=0.7))

            nt = max(int(round(t_target / dt)) + 1, 3)
            u0 = lambda X, Y: np.sin(kx * X) * np.sin(ky * Y)
            res = solver.run(nt=nt, dt=dt, u0=u0, record_energy=True)
            t_final = res.t[-1]
            u_exact = np.sin(kx * solver.X) * np.sin(ky * solver.Y) * np.cos(omega * t_final)
            err = res.final_u - u_exact
            l2 = float(np.sqrt(np.mean(err ** 2)))
            linf = float(np.max(np.abs(err)))
            rate = float(np.log2(prev_l2 / l2)) if prev_l2 is not None and l2 > 0 else np.nan
            prev_l2 = l2
            e0 = res.energy[0]
            e_drift = float(np.max(np.abs(res.energy - e0)) / max(e0, 1e-15))
            rows.append(
                {
                    "dimension": "2D",
                    "spatial_order": order,
                    "nx": n,
                    "ny": n,
                    "dx": solver.dx,
                    "dt": dt,
                    "courant": res.courant,
                    "l2_error": l2,
                    "linf_error": linf,
                    "empirical_order": rate,
                    "max_rel_energy_drift": e_drift,
                }
            )
    return pd.DataFrame(rows)


def run_cfl_stability_sweep() -> pd.DataFrame:
    """Empirically verify exact CFL stability limits in 1D and 2D."""
    rows: list[dict] = []

    # 1D sweep around r = 1.0 (order 2)
    solver1d = WaveSolver1D(length=1.0, nx=101, c=1.0, boundary="dirichlet", spatial_order=2)
    u0_1d = lambda x: np.exp(-((x - 0.5) / 0.06) ** 2) * np.sin(np.pi * x)
    for r in (0.50, 0.80, 0.95, 0.99, 1.00, 1.005, 1.02, 1.05):
        dt = r * solver1d.dx / 1.0
        res = solver1d.run(t_end=2.0, dt=dt, u0=u0_1d, record_history=False, blowup_threshold=1e4)
        rows.append(
            {
                "dimension": "1D",
                "cfl_limit": solver1d.cfl_limit,
                "courant": r,
                "stable": not res.metadata["diverged"] and res.max_abs_u < 10.0,
                "max_abs_u": float(min(res.max_abs_u, 1e6)),
            }
        )

    # 2D sweep around r = 1/sqrt(2) ≈ 0.7071 (order 2)
    solver2d = WaveSolver2D(lx=1.0, ly=1.0, nx=65, ny=65, c=1.0, boundary="dirichlet", spatial_order=2)
    u0_2d = lambda X, Y: np.exp(-(((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (0.08 ** 2))) * (
        np.sin(np.pi * X) * np.sin(np.pi * Y)
    )
    for r in (0.40, 0.60, 0.68, 0.705, 0.715, 0.73, 0.76):
        dt = r * solver2d.dx / 1.0
        res = solver2d.run(t_end=1.5, dt=dt, u0=u0_2d, record_energy=False, blowup_threshold=1e4)
        rows.append(
            {
                "dimension": "2D",
                "cfl_limit": solver2d.cfl_limit,
                "courant": r,
                "stable": not res.metadata["diverged"] and res.max_abs_u < 10.0,
                "max_abs_u": float(min(res.max_abs_u, 1e6)),
            }
        )

    return pd.DataFrame(rows)


def run_energy_conservation_test() -> dict:
    """Test symplectic discrete energy conservation in an undamped heterogeneous 2D cavity."""
    nx, ny = 81, 81
    c = create_scatterer_medium(nx, ny, 1.0, 1.0, c0=1.0, seed=12, n_random=5)
    solver = WaveSolver2D(lx=1.0, ly=1.0, nx=nx, ny=ny, c=c, boundary="dirichlet", spatial_order=2)
    u0 = lambda X, Y: np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)
    res = solver.run(t_end=2.5, cfl_safety=0.75, u0=u0, record_energy=True)
    e0 = float(res.energy[0])
    rel_drift = float(np.max(np.abs(res.energy - e0)) / e0)
    return {
        "initial_energy": e0,
        "final_energy": float(res.energy[-1]),
        "max_relative_energy_drift": rel_drift,
        "nt": len(res.t),
        "t": res.t,
        "energy": res.energy,
    }


def run_absorbing_boundary_benchmark() -> pd.DataFrame:
    """Quantify boundary reflection attenuation across Dirichlet, Mur-1, and Sponge+Mur-1."""
    nx, ny = 121, 121
    lx, ly = 1.0, 1.0
    c0 = 1500.0
    f0 = 6000.0
    t_end = 1.2e-3  # Enough time for wave to hit all boundaries and bounce back if unabsorbed

    # Reference: large domain where reflections cannot return to probe within t_end
    pad = 80
    lx_ref = lx * (nx + 2 * pad - 1) / (nx - 1)
    ly_ref = ly * (ny + 2 * pad - 1) / (ny - 1)
    solver_ref = WaveSolver2D(
        lx=lx_ref,
        ly=ly_ref,
        nx=nx + 2 * pad,
        ny=ny + 2 * pad,
        c=c0,
        boundary="dirichlet",
        spatial_order=2,
    )
    dt = solver_ref.max_dt(safety=0.8)
    nt = int(np.floor(t_end / dt)) + 1
    offset_x = pad * solver_ref.dx
    offset_y = pad * solver_ref.dy
    probe_pos = (0.72, 0.65)
    src_pos = (0.50, 0.50)

    src_fn = lambda t: ricker_wavelet(t, f0=f0, t0=1.5 / f0)
    res_ref = solver_ref.run(
        nt=nt,
        dt=dt,
        point_sources=[(src_pos[0] + offset_x, src_pos[1] + offset_y, src_fn)],
        receivers=[(probe_pos[0] + offset_x, probe_pos[1] + offset_y)],
        record_energy=False,
    )
    ref_sig = res_ref.receiver_signals[0]
    ref_energy = float(np.sum(ref_sig ** 2))

    rows: list[dict] = []
    for bc in ("dirichlet", "mur1", "mur2", "sponge"):
        solver = WaveSolver2D(
            lx=lx,
            ly=ly,
            nx=nx,
            ny=ny,
            c=c0,
            boundary=bc,
            spatial_order=2,
            sponge_width=18,
            sponge_strength=0.002,
        )
        res = solver.run(
            nt=nt,
            dt=dt,
            point_sources=[(src_pos[0], src_pos[1], src_fn)],
            receivers=[probe_pos],
            record_energy=True,
        )
        sig = res.receiver_signals[0]
        err_sig = sig - ref_sig
        refl_energy = float(np.sum(err_sig ** 2))
        refl_ratio = refl_energy / max(ref_energy, 1e-18)
        attenuation_db = -10.0 * np.log10(max(refl_ratio, 1e-16))
        late_energy_ratio = float(res.energy[-1] / max(np.max(res.energy), 1e-18))
        rows.append(
            {
                "boundary": bc,
                "reflection_energy_ratio": refl_ratio,
                "reflection_attenuation_db": float(attenuation_db),
                "residual_domain_energy_ratio": late_energy_ratio,
                "signal": sig,
                "error_signal": err_sig,
                "t": res.t,
            }
        )
    return pd.DataFrame(rows)


def run_reciprocity_test() -> dict:
    """Verify exact Green's function spatial reciprocity u(B; A, t) == u(A; B, t) in heterogeneous medium."""
    nx, ny = 97, 97
    c = create_scatterer_medium(nx, ny, 1.0, 1.0, c0=1500.0, seed=99, n_random=10)
    solver = WaveSolver2D(lx=1.0, ly=1.0, nx=nx, ny=ny, c=c, boundary="dirichlet", spatial_order=2)
    pt_a = (0.28, 0.34)
    pt_b = (0.76, 0.68)
    dt = solver.max_dt(safety=0.8)
    nt = 300
    sig = lambda t: ricker_wavelet(t, f0=6000.0, t0=2.5e-4)

    res_ab = solver.run(nt=nt, dt=dt, point_sources=[(pt_a[0], pt_a[1], sig)], receivers=[pt_b], record_energy=False)
    res_ba = solver.run(nt=nt, dt=dt, point_sources=[(pt_b[0], pt_b[1], sig)], receivers=[pt_a], record_energy=False)

    g_ab = res_ab.receiver_signals[0]
    g_ba = res_ba.receiver_signals[0]
    rel_l2_diff = float(np.linalg.norm(g_ab - g_ba) / max(np.linalg.norm(g_ab), 1e-15))
    return {
        "point_a": pt_a,
        "point_b": pt_b,
        "relative_l2_reciprocity_error": rel_l2_diff,
        "max_abs_diff": float(np.max(np.abs(g_ab - g_ba))),
    }


def compute_numerical_dispersion_curves() -> pd.DataFrame:
    """Compute theoretical 2D discrete-to-exact phase speed ratio c_num/c0 vs PPW."""
    ppw = np.linspace(3.0, 30.0, 120)
    kh = 2.0 * np.pi / ppw  # dimensionless wavenumber k*h
    rows: list[dict] = []

    def _s_factor(xi: np.ndarray, order: int) -> np.ndarray:
        if order == 2:
            return 4.0 * (np.sin(0.5 * xi) ** 2)
        return (30.0 - 32.0 * np.cos(xi) + 2.0 * np.cos(2.0 * xi)) / 12.0

    for order in (2, 4):
        for r in (0.3, 0.5, 0.65):
            if order == 4 and r > 0.612:
                continue
            for angle_deg, theta in ((0.0, 0.0), (45.0, np.pi / 4.0)):
                kx_h = kh * np.cos(theta)
                ky_h = kh * np.sin(theta)
                spatial_factor = _s_factor(kx_h, order) + _s_factor(ky_h, order)
                arg = np.clip(0.25 * (r ** 2) * spatial_factor, 0.0, 1.0)
                omega_dt = 2.0 * np.arcsin(np.sqrt(arg))
                c_ratio = omega_dt / (r * kh)
                for p_val, cr_val in zip(ppw, c_ratio):
                    rows.append(
                        {
                            "spatial_order": order,
                            "courant": r,
                            "angle_deg": angle_deg,
                            "ppw": float(p_val),
                            "phase_speed_ratio": float(cr_val),
                        }
                    )
    return pd.DataFrame(rows)


def run_full_verification_suite() -> dict:
    """Run all numerical verification benchmarks and return structured outputs."""
    conv_1d = run_convergence_1d()
    conv_2d = run_convergence_2d()
    cfl_df = run_cfl_stability_sweep()
    energy_res = run_energy_conservation_test()
    abc_df = run_absorbing_boundary_benchmark()
    reciprocity = run_reciprocity_test()
    dispersion_df = compute_numerical_dispersion_curves()

    return {
        "convergence_1d": conv_1d,
        "convergence_2d": conv_2d,
        "cfl_stability": cfl_df,
        "energy_conservation": energy_res,
        "absorbing_boundaries": abc_df,
        "reciprocity": reciprocity,
        "dispersion": dispersion_df,
    }
