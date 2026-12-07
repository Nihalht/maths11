"""Explicit Finite Difference Time-Domain (FDTD) solver for the 1D wave equation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass
class SimulationResult1D:
    """Container for 1D wave simulation outputs and diagnostics."""

    x: np.ndarray
    t: np.ndarray
    u_history: np.ndarray | None
    receiver_signals: np.ndarray
    receiver_coords: np.ndarray
    energy: np.ndarray
    courant: float
    cfl_limit: float
    dx: float
    dt: float
    final_u: np.ndarray
    max_abs_u: float
    metadata: dict = field(default_factory=dict)


class WaveSolver1D:
    """Explicit leapfrog finite-difference solver for the 1D scalar wave equation.

    Solves:
        d^2 u / dt^2 + gamma(x) * du / dt = c(x)^2 * (d^2 u / dx^2 + s(x, t))

    Supports 2nd-order and 4th-order spatial stencils and Dirichlet, Neumann,
    Mur-1st-order absorbing, and sponge-layer boundary conditions.
    """

    def __init__(
        self,
        length: float,
        nx: int,
        c: float | np.ndarray = 1.0,
        gamma: float | np.ndarray = 0.0,
        boundary: str = "dirichlet",
        spatial_order: int = 2,
        sponge_width: int = 16,
        sponge_strength: float = 0.003,
    ) -> None:
        if nx < 5:
            raise ValueError("nx must be at least 5")
        if spatial_order not in (2, 4):
            raise ValueError("spatial_order must be 2 or 4")
        if boundary not in ("dirichlet", "neumann", "mur1", "sponge"):
            raise ValueError(f"Unsupported boundary condition: {boundary!r}")

        self.length = float(length)
        self.nx = int(nx)
        self.x = np.linspace(0.0, self.length, self.nx, dtype=np.float64)
        self.dx = self.length / (self.nx - 1)
        self.boundary = boundary
        self.spatial_order = spatial_order
        self.sponge_width = int(sponge_width)
        self.sponge_strength = float(sponge_strength)

        if np.ndim(c) == 0:
            self.c = np.full(self.nx, float(c), dtype=np.float64)
        else:
            c_arr = np.asarray(c, dtype=np.float64)
            if c_arr.shape != (self.nx,):
                raise ValueError(f"c must have shape ({self.nx},), got {c_arr.shape}")
            self.c = c_arr.copy()

        if np.ndim(gamma) == 0:
            self.gamma = np.full(self.nx, float(gamma), dtype=np.float64)
        else:
            g_arr = np.asarray(gamma, dtype=np.float64)
            if g_arr.shape != (self.nx,):
                raise ValueError(f"gamma must have shape ({self.nx},), got {g_arr.shape}")
            self.gamma = g_arr.copy()

    @property
    def cfl_limit(self) -> float:
        """Exact von Neumann CFL limit for c_max * dt / dx."""
        return 1.0 if self.spatial_order == 2 else float(np.sqrt(3.0) / 2.0)

    def max_dt(self, safety: float = 0.9) -> float:
        """Maximum stable time step scaled by ``safety``."""
        return float(safety * self.dx * self.cfl_limit / np.max(self.c))

    def courant_number(self, dt: float) -> float:
        """Compute maximum Courant number r = c_max * dt / dx."""
        return float(np.max(self.c) * dt / self.dx)

    def _sponge_profile(self, dt: float) -> np.ndarray:
        if self.boundary != "sponge" or self.sponge_width <= 0:
            return np.zeros(self.nx, dtype=np.float64)
        w = min(self.sponge_width, self.nx // 3)
        profile = np.zeros(self.nx, dtype=np.float64)
        if w <= 0:
            return profile
        idx = np.arange(w, dtype=np.float64)
        taper = ((w - idx) / w) ** 3
        alpha_max = self.sponge_strength / dt
        profile[:w] = alpha_max * taper
        profile[-w:] = alpha_max * taper[::-1]
        return profile

    def _laplacian(self, u: np.ndarray, out: np.ndarray) -> None:
        inv_dx2 = 1.0 / (self.dx * self.dx)
        out.fill(0.0)
        if self.spatial_order == 2 or self.nx < 7:
            out[1:-1] = inv_dx2 * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        else:
            out[2:-2] = (inv_dx2 / 12.0) * (
                -u[4:] + 16.0 * u[3:-1] - 30.0 * u[2:-2] + 16.0 * u[1:-3] - u[:-4]
            )
            # 2nd-order transition at indices 1 and nx-2
            out[1] = inv_dx2 * (u[2] - 2.0 * u[1] + u[0])
            out[-2] = inv_dx2 * (u[-1] - 2.0 * u[-2] + u[-3])

        if self.boundary == "neumann":
            # Ghost cell symmetry u[-1] = u[1], u[nx] = u[nx-2]
            out[0] = inv_dx2 * (2.0 * u[1] - 2.0 * u[0])
            out[-1] = inv_dx2 * (2.0 * u[-2] - 2.0 * u[-1])

    def coord_to_index(self, x_coord: float) -> int:
        return int(np.clip(round(x_coord / self.dx), 0, self.nx - 1))

    def run(
        self,
        t_end: float,
        dt: float | None = None,
        cfl_safety: float = 0.85,
        u0: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
        v0: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
        point_sources: Sequence[tuple[float, Callable[[np.ndarray], np.ndarray] | np.ndarray]] = (),
        distributed_source: Callable[[float, np.ndarray], np.ndarray] | None = None,
        receivers: Sequence[float] = (),
        record_history: bool = True,
        check_cfl: bool = False,
        blowup_threshold: float = 1e8,
    ) -> SimulationResult1D:
        """Execute explicit time marching from ``t=0`` to ``t_end``."""
        if dt is None:
            dt = self.max_dt(safety=cfl_safety)
        dt = float(dt)
        r_max = self.courant_number(dt)
        if check_cfl and r_max > self.cfl_limit + 1e-12:
            raise ValueError(f"CFL violated: r={r_max:.4f} > limit={self.cfl_limit:.4f}")

        nt = int(np.floor(t_end / dt)) + 1
        t = np.arange(nt, dtype=np.float64) * dt

        u_prev = np.zeros(self.nx, dtype=np.float64)
        if u0 is not None:
            u_prev[:] = u0(self.x) if callable(u0) else np.asarray(u0, dtype=np.float64)
        v_init = np.zeros(self.nx, dtype=np.float64)
        if v0 is not None:
            v_init[:] = v0(self.x) if callable(v0) else np.asarray(v0, dtype=np.float64)

        if self.boundary == "dirichlet":
            u_prev[0] = 0.0
            u_prev[-1] = 0.0

        # Precompute point source time-series
        src_indices: list[int] = []
        src_series: list[np.ndarray] = []
        for sx, sig in point_sources:
            src_indices.append(self.coord_to_index(sx))
            if callable(sig):
                src_series.append(np.asarray(sig(t), dtype=np.float64))
            else:
                arr = np.asarray(sig, dtype=np.float64)
                if len(arr) != nt:
                    raise ValueError(f"Point source series length {len(arr)} != nt {nt}")
                src_series.append(arr)

        rec_indices = [self.coord_to_index(rx) for rx in receivers]
        rec_coords = np.array([self.x[idx] for idx in rec_indices], dtype=np.float64)
        rec_signals = np.zeros((len(rec_indices), nt), dtype=np.float64)

        gamma_tot = self.gamma + self._sponge_profile(dt)
        damp_half = 0.5 * gamma_tot * dt
        inv_denom = 1.0 / (1.0 + damp_half)
        c_prev = (1.0 - damp_half) * inv_denom
        c_curr = 2.0 * inv_denom
        c2_dt2_inv = (self.c ** 2) * (dt ** 2) * inv_denom

        # Mur-1 boundary coefficients
        r_left = self.c[0] * dt / self.dx
        r_right = self.c[-1] * dt / self.dx
        mur_l = (r_left - 1.0) / (r_left + 1.0)
        mur_r = (r_right - 1.0) / (r_right + 1.0)

        lap = np.zeros(self.nx, dtype=np.float64)
        src_buf = np.zeros(self.nx, dtype=np.float64)

        # 2nd-order startup for u_curr = u(t=dt)
        self._laplacian(u_prev, lap)
        src_buf.fill(0.0)
        if distributed_source is not None:
            src_buf += distributed_source(0.0, self.x)
        for idx, series in zip(src_indices, src_series):
            src_buf[idx] += series[0]

        u_curr = (
            u_prev
            + dt * v_init
            + 0.5 * (dt ** 2) * ((self.c ** 2) * (lap + src_buf) - gamma_tot * v_init)
        )
        if self.boundary == "dirichlet":
            u_curr[0] = 0.0
            u_curr[-1] = 0.0
        elif self.boundary in ("mur1", "sponge"):
            u_curr[0] = u_prev[1] + mur_l * (u_curr[1] - u_prev[0])
            u_curr[-1] = u_prev[-2] + mur_r * (u_curr[-2] - u_prev[-1])

        u_next = np.zeros(self.nx, dtype=np.float64)
        u_hist = np.zeros((nt, self.nx), dtype=np.float64) if record_history else None
        energy = np.zeros(nt, dtype=np.float64)

        def _compute_energy(ua: np.ndarray, ub: np.ndarray) -> float:
            # Symplectic leapfrog energy on [0, L] using self-adjoint form 1/c^2 u_tt = u_xx
            vel = (ub - ua) / dt
            kin = 0.5 * self.dx * float(np.sum((vel ** 2) / (self.c ** 2)))
            grad_a = np.diff(ua) / self.dx
            grad_b = np.diff(ub) / self.dx
            pot = 0.5 * self.dx * float(np.sum(grad_a * grad_b))
            return (kin + pot) * float(np.mean(self.c) ** 2)

        if u_hist is not None:
            u_hist[0] = u_prev
            if nt > 1:
                u_hist[1] = u_curr
        for k, r_idx in enumerate(rec_indices):
            rec_signals[k, 0] = u_prev[r_idx]
            if nt > 1:
                rec_signals[k, 1] = u_curr[r_idx]
        if nt > 1:
            e0 = _compute_energy(u_prev, u_curr)
            energy[0] = e0
            energy[1] = e0

        max_abs = max(float(np.max(np.abs(u_prev))), float(np.max(np.abs(u_curr))))
        diverged = False

        for n in range(1, nt - 1):
            self._laplacian(u_curr, lap)
            src_buf.fill(0.0)
            if distributed_source is not None:
                src_buf += distributed_source(t[n], self.x)
            for idx, series in zip(src_indices, src_series):
                src_buf[idx] += series[n]

            u_next[:] = c_curr * u_curr - c_prev * u_prev + c2_dt2_inv * (lap + src_buf)

            if self.boundary == "dirichlet":
                u_next[0] = 0.0
                u_next[-1] = 0.0
            elif self.boundary in ("mur1", "sponge"):
                u_next[0] = u_curr[1] + mur_l * (u_next[1] - u_curr[0])
                u_next[-1] = u_curr[-2] + mur_r * (u_next[-2] - u_curr[-1])

            step_max = float(np.max(np.abs(u_next)))
            if not np.isfinite(step_max) or step_max > blowup_threshold:
                diverged = True
                max_abs = step_max
                if u_hist is not None:
                    u_hist[n + 1] = u_next
                break
            if step_max > max_abs:
                max_abs = step_max

            energy[n + 1] = _compute_energy(u_curr, u_next)
            if u_hist is not None:
                u_hist[n + 1] = u_next
            for k, r_idx in enumerate(rec_indices):
                rec_signals[k, n + 1] = u_next[r_idx]

            u_prev, u_curr, u_next = u_curr, u_next, u_prev

        return SimulationResult1D(
            x=self.x.copy(),
            t=t,
            u_history=u_hist,
            receiver_signals=rec_signals,
            receiver_coords=rec_coords,
            energy=energy,
            courant=r_max,
            cfl_limit=self.cfl_limit,
            dx=self.dx,
            dt=dt,
            final_u=u_curr.copy(),
            max_abs_u=max_abs,
            metadata={"diverged": diverged, "boundary": self.boundary, "spatial_order": self.spatial_order},
        )
