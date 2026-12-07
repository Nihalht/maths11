"""Explicit Finite Difference Time-Domain (FDTD) solver for the 2D wave equation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass
class SimulationResult2D:
    """Container for 2D FDTD simulation snapshots, sensor signals, and diagnostics."""

    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    snapshots: dict[int, np.ndarray]
    receiver_signals: np.ndarray
    receiver_coords: np.ndarray
    energy: np.ndarray
    max_field_map: np.ndarray
    rms_field_map: np.ndarray
    courant: float
    cfl_limit: float
    dx: float
    dy: float
    dt: float
    final_u: np.ndarray
    max_abs_u: float
    metadata: dict = field(default_factory=dict)


class WaveSolver2D:
    """Explicit leapfrog finite-difference solver for the 2D scalar wave equation.

    Grid convention:
        Field arrays have shape ``(ny, nx)`` matching ``np.meshgrid(x, y, indexing="xy")``
        so index ``[iy, ix]`` corresponds to physical coordinates ``(x[ix], y[iy])``.

    Governing equation:
        d^2 u / dt^2 + gamma(x,y) * du / dt = c(x,y)^2 * (nabla^2 u + s(x,y,t))
    """

    def __init__(
        self,
        lx: float,
        ly: float,
        nx: int,
        ny: int,
        c: float | np.ndarray = 1500.0,
        gamma: float | np.ndarray = 0.0,
        boundary: str = "sponge",
        spatial_order: int = 2,
        sponge_width: int = 16,
        sponge_strength: float = 0.002,
    ) -> None:
        if nx < 7 or ny < 7:
            raise ValueError("nx and ny must be at least 7")
        if spatial_order not in (2, 4):
            raise ValueError("spatial_order must be 2 or 4")
        if boundary not in ("dirichlet", "neumann", "mur1", "mur2", "sponge"):
            raise ValueError(f"Unsupported boundary condition: {boundary!r}")

        self.lx = float(lx)
        self.ly = float(ly)
        self.nx = int(nx)
        self.ny = int(ny)
        self.x = np.linspace(0.0, self.lx, self.nx, dtype=np.float64)
        self.y = np.linspace(0.0, self.ly, self.ny, dtype=np.float64)
        self.dx = self.lx / (self.nx - 1)
        self.dy = self.ly / (self.ny - 1)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="xy")

        self.boundary = boundary
        self.spatial_order = spatial_order
        self.sponge_width = int(sponge_width)
        self.sponge_strength = float(sponge_strength)

        if np.ndim(c) == 0:
            self.c = np.full((self.ny, self.nx), float(c), dtype=np.float64)
        else:
            c_arr = np.asarray(c, dtype=np.float64)
            if c_arr.shape != (self.ny, self.nx):
                raise ValueError(f"c must have shape ({self.ny}, {self.nx}), got {c_arr.shape}")
            self.c = c_arr.copy()

        if np.ndim(gamma) == 0:
            self.gamma = np.full((self.ny, self.nx), float(gamma), dtype=np.float64)
        else:
            g_arr = np.asarray(gamma, dtype=np.float64)
            if g_arr.shape != (self.ny, self.nx):
                raise ValueError(f"gamma must have shape ({self.ny}, {self.nx}), got {g_arr.shape}")
            self.gamma = g_arr.copy()

        self._inv_dx2 = 1.0 / (self.dx * self.dx)
        self._inv_dy2 = 1.0 / (self.dy * self.dy)

    @property
    def cfl_limit(self) -> float:
        """Exact von Neumann CFL limit for c_max * dt * sqrt(1/dx^2 + 1/dy^2) / sqrt(2)

        Specifically returns max allowed value of ``c_max * dt / min_eff_h`` where
        ``inv_h_eff = sqrt(0.5 * (1/dx^2 + 1/dy^2))``; for dx == dy == h this equals
        ``1/sqrt(2) ≈ 0.7071`` (order 2) or ``sqrt(3/8) ≈ 0.6124`` (order 4).
        """
        return float(1.0 / np.sqrt(2.0)) if self.spatial_order == 2 else float(np.sqrt(3.0 / 8.0))

    def max_dt(self, safety: float = 0.85) -> float:
        """Compute stable time step respecting 2D anisotropic CFL condition."""
        geom = np.sqrt(self._inv_dx2 + self._inv_dy2)
        c_max = float(np.max(self.c))
        # Total stability: c_max * dt * geom <= 1 (order 2) or sqrt(3/4) (order 4)
        bound = 1.0 if self.spatial_order == 2 else float(np.sqrt(3.0 / 4.0))
        return float(safety * bound / (c_max * geom))

    def courant_number(self, dt: float) -> float:
        """Isotropic-equivalent Courant number c_max * dt * sqrt(0.5*(1/dx^2 + 1/dy^2)).

        For dx == dy == h, this is ``c_max * dt / h``, directly comparable to
        ``self.cfl_limit`` (0.7071 for order 2, 0.6124 for order 4).
        """
        h_eff_inv = np.sqrt(0.5 * (self._inv_dx2 + self._inv_dy2))
        return float(np.max(self.c) * dt * h_eff_inv)

    def coord_to_index(self, x_coord: float, y_coord: float) -> tuple[int, int]:
        """Convert physical (x, y) coordinates to array indices (iy, ix)."""
        ix = int(np.clip(round(x_coord / self.dx), 0, self.nx - 1))
        iy = int(np.clip(round(y_coord / self.dy), 0, self.ny - 1))
        return iy, ix

    def _sponge_profile(self, dt: float) -> np.ndarray:
        if self.boundary != "sponge" or self.sponge_width <= 0:
            return np.zeros((self.ny, self.nx), dtype=np.float64)
        wx = min(self.sponge_width, self.nx // 3)
        wy = min(self.sponge_width, self.ny // 3)
        dx_dist = np.zeros(self.nx, dtype=np.float64)
        dy_dist = np.zeros(self.ny, dtype=np.float64)
        if wx > 0:
            d = (wx - np.arange(wx, dtype=np.float64)) / wx
            dx_dist[:wx] = d
            dx_dist[-wx:] = d[::-1]
        if wy > 0:
            d = (wy - np.arange(wy, dtype=np.float64)) / wy
            dy_dist[:wy] = d
            dy_dist[-wy:] = d[::-1]
        dist_2d = np.maximum(dx_dist[None, :], dy_dist[:, None])
        return (self.sponge_strength / dt) * (dist_2d ** 3)

    def _laplacian(self, u: np.ndarray, out: np.ndarray) -> None:
        ix2 = self._inv_dx2
        iy2 = self._inv_dy2
        out.fill(0.0)
        if self.spatial_order == 2 or self.nx < 9 or self.ny < 9:
            out[1:-1, 1:-1] = ix2 * (
                u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]
            ) + iy2 * (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1])
        else:
            out[2:-2, 2:-2] = (ix2 / 12.0) * (
                -u[2:-2, 4:]
                + 16.0 * u[2:-2, 3:-1]
                - 30.0 * u[2:-2, 2:-2]
                + 16.0 * u[2:-2, 1:-3]
                - u[2:-2, :-4]
            ) + (iy2 / 12.0) * (
                -u[4:, 2:-2]
                + 16.0 * u[3:-1, 2:-2]
                - 30.0 * u[2:-2, 2:-2]
                + 16.0 * u[1:-3, 2:-2]
                - u[:-4, 2:-2]
            )
            # 2nd-order ring at iy=1, ny-2 and ix=1, nx-2
            for iy in (1, self.ny - 2):
                out[iy, 1:-1] = ix2 * (u[iy, 2:] - 2.0 * u[iy, 1:-1] + u[iy, :-2]) + iy2 * (
                    u[iy + 1, 1:-1] - 2.0 * u[iy, 1:-1] + u[iy - 1, 1:-1]
                )
            for ix in (1, self.nx - 2):
                out[2:-2, ix] = ix2 * (u[2:-2, ix + 1] - 2.0 * u[2:-2, ix] + u[2:-2, ix - 1]) + iy2 * (
                    u[3:-1, ix] - 2.0 * u[2:-2, ix] + u[1:-3, ix]
                )

        if self.boundary == "neumann":
            # Ghost-cell reflection on edges & corners
            out[0, 1:-1] = ix2 * (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2]) + iy2 * (
                2.0 * u[1, 1:-1] - 2.0 * u[0, 1:-1]
            )
            out[-1, 1:-1] = ix2 * (u[-1, 2:] - 2.0 * u[-1, 1:-1] + u[-1, :-2]) + iy2 * (
                2.0 * u[-2, 1:-1] - 2.0 * u[-1, 1:-1]
            )
            out[1:-1, 0] = ix2 * (2.0 * u[1:-1, 1] - 2.0 * u[1:-1, 0]) + iy2 * (
                u[2:, 0] - 2.0 * u[1:-1, 0] + u[:-2, 0]
            )
            out[1:-1, -1] = ix2 * (2.0 * u[1:-1, -2] - 2.0 * u[1:-1, -1]) + iy2 * (
                u[2:, -1] - 2.0 * u[1:-1, -1] + u[:-2, -1]
            )
            out[0, 0] = ix2 * (2.0 * u[0, 1] - 2.0 * u[0, 0]) + iy2 * (2.0 * u[1, 0] - 2.0 * u[0, 0])
            out[0, -1] = ix2 * (2.0 * u[0, -2] - 2.0 * u[0, -1]) + iy2 * (2.0 * u[1, -1] - 2.0 * u[0, -1])
            out[-1, 0] = ix2 * (2.0 * u[-1, 1] - 2.0 * u[-1, 0]) + iy2 * (2.0 * u[-2, 0] - 2.0 * u[-1, 0])
            out[-1, -1] = ix2 * (2.0 * u[-1, -2] - 2.0 * u[-1, -1]) + iy2 * (2.0 * u[-2, -1] - 2.0 * u[-1, -1])

    def _apply_mur1(
        self,
        u_next: np.ndarray,
        u_curr: np.ndarray,
        mur_l: np.ndarray,
        mur_r: np.ndarray,
        mur_b: np.ndarray,
        mur_t: np.ndarray,
        mur_corners: tuple[float, float, float, float],
    ) -> None:
        u_next[1:-1, 0] = u_curr[1:-1, 1] + mur_l * (u_next[1:-1, 1] - u_curr[1:-1, 0])
        u_next[1:-1, -1] = u_curr[1:-1, -2] + mur_r * (u_next[1:-1, -2] - u_curr[1:-1, -1])
        u_next[0, 1:-1] = u_curr[1, 1:-1] + mur_b * (u_next[1, 1:-1] - u_curr[0, 1:-1])
        u_next[-1, 1:-1] = u_curr[-2, 1:-1] + mur_t * (u_next[-2, 1:-1] - u_curr[-1, 1:-1])
        mc00, mc01, mc10, mc11 = mur_corners
        u_next[0, 0] = u_curr[1, 1] + mc00 * (u_next[1, 1] - u_curr[0, 0])
        u_next[0, -1] = u_curr[1, -2] + mc01 * (u_next[1, -2] - u_curr[0, -1])
        u_next[-1, 0] = u_curr[-2, 1] + mc10 * (u_next[-2, 1] - u_curr[-1, 0])
        u_next[-1, -1] = u_curr[-2, -2] + mc11 * (u_next[-2, -2] - u_curr[-1, -1])

    def _apply_mur2(
        self,
        u_next: np.ndarray,
        u_curr: np.ndarray,
        u_prev: np.ndarray,
        mur2_params: dict,
        mur_corners: tuple[float, float, float, float],
    ) -> None:
        c1_l, c2_l, c3_l = mur2_params["l"]
        c1_r, c2_r, c3_r = mur2_params["r"]
        c1_b, c2_b, c3_b = mur2_params["b"]
        c1_t, c2_t, c3_t = mur2_params["t"]

        u_next[1:-1, 0] = (
            -u_prev[1:-1, 1]
            + c1_l * (u_next[1:-1, 1] + u_prev[1:-1, 0])
            + c2_l * (u_curr[1:-1, 0] + u_curr[1:-1, 1])
            + c3_l
            * (
                (u_curr[2:, 0] - 2.0 * u_curr[1:-1, 0] + u_curr[:-2, 0])
                + (u_curr[2:, 1] - 2.0 * u_curr[1:-1, 1] + u_curr[:-2, 1])
            )
        )
        u_next[1:-1, -1] = (
            -u_prev[1:-1, -2]
            + c1_r * (u_next[1:-1, -2] + u_prev[1:-1, -1])
            + c2_r * (u_curr[1:-1, -1] + u_curr[1:-1, -2])
            + c3_r
            * (
                (u_curr[2:, -1] - 2.0 * u_curr[1:-1, -1] + u_curr[:-2, -1])
                + (u_curr[2:, -2] - 2.0 * u_curr[1:-1, -2] + u_curr[:-2, -2])
            )
        )
        u_next[0, 1:-1] = (
            -u_prev[1, 1:-1]
            + c1_b * (u_next[1, 1:-1] + u_prev[0, 1:-1])
            + c2_b * (u_curr[0, 1:-1] + u_curr[1, 1:-1])
            + c3_b
            * (
                (u_curr[0, 2:] - 2.0 * u_curr[0, 1:-1] + u_curr[0, :-2])
                + (u_curr[1, 2:] - 2.0 * u_curr[1, 1:-1] + u_curr[1, :-2])
            )
        )
        u_next[-1, 1:-1] = (
            -u_prev[-2, 1:-1]
            + c1_t * (u_next[-2, 1:-1] + u_prev[-1, 1:-1])
            + c2_t * (u_curr[-1, 1:-1] + u_curr[-2, 1:-1])
            + c3_t
            * (
                (u_curr[-1, 2:] - 2.0 * u_curr[-1, 1:-1] + u_curr[-1, :-2])
                + (u_curr[-2, 2:] - 2.0 * u_curr[-2, 1:-1] + u_curr[-2, :-2])
            )
        )
        mc00, mc01, mc10, mc11 = mur_corners
        u_next[0, 0] = u_curr[1, 1] + mc00 * (u_next[1, 1] - u_curr[0, 0])
        u_next[0, -1] = u_curr[1, -2] + mc01 * (u_next[1, -2] - u_curr[0, -1])
        u_next[-1, 0] = u_curr[-2, 1] + mc10 * (u_next[-2, 1] - u_curr[-1, 0])
        u_next[-1, -1] = u_curr[-2, -2] + mc11 * (u_next[-2, -2] - u_curr[-1, -1])

    def run(
        self,
        t_end: float | None = None,
        nt: int | None = None,
        dt: float | None = None,
        cfl_safety: float = 0.85,
        u0: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        v0: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        point_sources: Sequence[tuple[float, float, Callable[[np.ndarray], np.ndarray] | np.ndarray]] = (),
        distributed_source: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None = None,
        receivers: Sequence[tuple[float, float]] = (),
        snapshot_steps: Sequence[int] | None = None,
        record_energy: bool = True,
        check_cfl: bool = False,
        blowup_threshold: float = 1e8,
    ) -> SimulationResult2D:
        """Execute explicit 2D FDTD wave propagation simulation."""
        if dt is None:
            dt = self.max_dt(safety=cfl_safety)
        dt = float(dt)

        r_max = self.courant_number(dt)
        if check_cfl and r_max > self.cfl_limit + 1e-12:
            raise ValueError(f"CFL violated: r={r_max:.4f} > limit={self.cfl_limit:.4f}")

        if nt is None:
            if t_end is None:
                raise ValueError("Provide either t_end or nt")
            nt = int(np.floor(t_end / dt)) + 1
        nt = int(nt)
        t = np.arange(nt, dtype=np.float64) * dt

        u_prev = np.zeros((self.ny, self.nx), dtype=np.float64)
        if u0 is not None:
            u_prev[:] = u0(self.X, self.Y) if callable(u0) else np.asarray(u0, dtype=np.float64)
        v_init = np.zeros((self.ny, self.nx), dtype=np.float64)
        if v0 is not None:
            v_init[:] = v0(self.X, self.Y) if callable(v0) else np.asarray(v0, dtype=np.float64)

        if self.boundary == "dirichlet":
            u_prev[0, :] = 0.0
            u_prev[-1, :] = 0.0
            u_prev[:, 0] = 0.0
            u_prev[:, -1] = 0.0

        src_indices: list[tuple[int, int]] = []
        src_series: list[np.ndarray] = []
        for sx, sy, sig in point_sources:
            src_indices.append(self.coord_to_index(sx, sy))
            if callable(sig):
                src_series.append(np.asarray(sig(t), dtype=np.float64))
            else:
                arr = np.asarray(sig, dtype=np.float64)
                if len(arr) != nt:
                    raise ValueError(f"Source series length {len(arr)} != nt {nt}")
                src_series.append(arr)

        rec_indices = [self.coord_to_index(rx, ry) for rx, ry in receivers]
        rec_coords = (
            np.array([[self.x[ix], self.y[iy]] for iy, ix in rec_indices], dtype=np.float64)
            if rec_indices
            else np.zeros((0, 2), dtype=np.float64)
        )
        rec_signals = np.zeros((len(rec_indices), nt), dtype=np.float64)

        gamma_tot = self.gamma + self._sponge_profile(dt)
        damp_half = 0.5 * gamma_tot * dt
        inv_denom = 1.0 / (1.0 + damp_half)
        c_prev = (1.0 - damp_half) * inv_denom
        c_curr = 2.0 * inv_denom
        c2_dt2_inv = (self.c ** 2) * (dt ** 2) * inv_denom

        # Precompute Mur-1 and Mur-2 coefficients along edges & diagonal corners
        rx_l = self.c[1:-1, 0] * dt / self.dx
        rx_r = self.c[1:-1, -1] * dt / self.dx
        ry_b = self.c[0, 1:-1] * dt / self.dy
        ry_t = self.c[-1, 1:-1] * dt / self.dy
        mur_l = (rx_l - 1.0) / (rx_l + 1.0)
        mur_r = (rx_r - 1.0) / (rx_r + 1.0)
        mur_b = (ry_b - 1.0) / (ry_b + 1.0)
        mur_t = (ry_t - 1.0) / (ry_t + 1.0)

        h_diag = float(np.hypot(self.dx, self.dy))
        mur_corners = tuple(
            float((c_pt * dt / h_diag - 1.0) / (c_pt * dt / h_diag + 1.0))
            for c_pt in (self.c[0, 0], self.c[0, -1], self.c[-1, 0], self.c[-1, -1])
        )
        mur2_params = {
            "l": (mur_l, 2.0 / (rx_l + 1.0), ((self.c[1:-1, 0] * dt) ** 2 * self._inv_dy2) / (2.0 * (rx_l + 1.0))),
            "r": (mur_r, 2.0 / (rx_r + 1.0), ((self.c[1:-1, -1] * dt) ** 2 * self._inv_dy2) / (2.0 * (rx_r + 1.0))),
            "b": (mur_b, 2.0 / (ry_b + 1.0), ((self.c[0, 1:-1] * dt) ** 2 * self._inv_dx2) / (2.0 * (ry_b + 1.0))),
            "t": (mur_t, 2.0 / (ry_t + 1.0), ((self.c[-1, 1:-1] * dt) ** 2 * self._inv_dx2) / (2.0 * (ry_t + 1.0))),
        }

        lap = np.zeros((self.ny, self.nx), dtype=np.float64)
        src_buf = np.zeros((self.ny, self.nx), dtype=np.float64)
        c2_mean = float(np.mean(self.c) ** 2)
        inv_c2 = 1.0 / (self.c ** 2)
        cell_area = self.dx * self.dy

        def _apply_sources(step_idx: int, target: np.ndarray) -> None:
            target.fill(0.0)
            if distributed_source is not None:
                target += distributed_source(t[step_idx], self.X, self.Y)
            for (iy, ix), series in zip(src_indices, src_series):
                target[iy, ix] += series[step_idx]

        # 2nd-order Taylor startup for step n=1
        self._laplacian(u_prev, lap)
        _apply_sources(0, src_buf)
        u_curr = (
            u_prev
            + dt * v_init
            + 0.5 * (dt ** 2) * ((self.c ** 2) * (lap + src_buf) - gamma_tot * v_init)
        )
        if self.boundary == "dirichlet":
            u_curr[0, :] = 0.0
            u_curr[-1, :] = 0.0
            u_curr[:, 0] = 0.0
            u_curr[:, -1] = 0.0
        elif self.boundary in ("mur1", "mur2", "sponge"):
            self._apply_mur1(u_curr, u_prev, mur_l, mur_r, mur_b, mur_t, mur_corners)

        u_next = np.zeros((self.ny, self.nx), dtype=np.float64)
        snap_set = set(snapshot_steps) if snapshot_steps is not None else set()
        snapshots: dict[int, np.ndarray] = {}
        if 0 in snap_set:
            snapshots[0] = u_prev.copy()
        if 1 in snap_set and nt > 1:
            snapshots[1] = u_curr.copy()

        for k, (iy, ix) in enumerate(rec_indices):
            rec_signals[k, 0] = u_prev[iy, ix]
            if nt > 1:
                rec_signals[k, 1] = u_curr[iy, ix]

        energy = np.zeros(nt, dtype=np.float64)

        def _compute_energy(ua: np.ndarray, ub: np.ndarray) -> float:
            vel = (ub - ua) / dt
            kin = 0.5 * cell_area * float(np.sum((vel ** 2) * inv_c2))
            gx_a = (ua[:, 1:] - ua[:, :-1]) / self.dx
            gx_b = (ub[:, 1:] - ub[:, :-1]) / self.dx
            gy_a = (ua[1:, :] - ua[:-1, :]) / self.dy
            gy_b = (ub[1:, :] - ub[:-1, :]) / self.dy
            pot = 0.5 * cell_area * float(np.sum(gx_a * gx_b) + np.sum(gy_a * gy_b))
            return (kin + pot) * c2_mean

        if record_energy and nt > 1:
            e0 = _compute_energy(u_prev, u_curr)
            energy[0] = e0
            energy[1] = e0

        max_field_map = np.maximum(np.abs(u_prev), np.abs(u_curr))
        sq_accum = u_prev ** 2 + u_curr ** 2
        max_abs = float(np.max(max_field_map))
        diverged = False

        for n in range(1, nt - 1):
            self._laplacian(u_curr, lap)
            if distributed_source is not None:
                _apply_sources(n, src_buf)
                u_next[:] = c_curr * u_curr - c_prev * u_prev + c2_dt2_inv * (lap + src_buf)
            else:
                u_next[:] = c_curr * u_curr - c_prev * u_prev + c2_dt2_inv * lap
                for (iy, ix), series in zip(src_indices, src_series):
                    u_next[iy, ix] += c2_dt2_inv[iy, ix] * series[n]

            if self.boundary == "dirichlet":
                u_next[0, :] = 0.0
                u_next[-1, :] = 0.0
                u_next[:, 0] = 0.0
                u_next[:, -1] = 0.0
            elif self.boundary == "mur1":
                self._apply_mur1(u_next, u_curr, mur_l, mur_r, mur_b, mur_t, mur_corners)
            elif self.boundary in ("mur2", "sponge"):
                self._apply_mur2(u_next, u_curr, u_prev, mur2_params, mur_corners)

            step_max = float(np.max(np.abs(u_next)))
            if not np.isfinite(step_max) or step_max > blowup_threshold:
                diverged = True
                max_abs = step_max
                if (n + 1) in snap_set:
                    snapshots[n + 1] = u_next.copy()
                break
            if step_max > max_abs:
                max_abs = step_max

            np.maximum(max_field_map, np.abs(u_next), out=max_field_map)
            sq_accum += u_next * u_next

            if (n + 1) in snap_set:
                snapshots[n + 1] = u_next.copy()
            if record_energy:
                energy[n + 1] = _compute_energy(u_curr, u_next)
            for k, (iy, ix) in enumerate(rec_indices):
                rec_signals[k, n + 1] = u_next[iy, ix]

            u_prev, u_curr, u_next = u_curr, u_next, u_prev

        rms_field_map = np.sqrt(sq_accum / max(nt, 1))
        return SimulationResult2D(
            x=self.x.copy(),
            y=self.y.copy(),
            t=t,
            snapshots=snapshots,
            receiver_signals=rec_signals,
            receiver_coords=rec_coords,
            energy=energy,
            max_field_map=max_field_map,
            rms_field_map=rms_field_map,
            courant=r_max,
            cfl_limit=self.cfl_limit,
            dx=self.dx,
            dy=self.dy,
            dt=dt,
            final_u=u_curr.copy(),
            max_abs_u=max_abs,
            metadata={"diverged": diverged, "boundary": self.boundary, "spatial_order": self.spatial_order},
        )
