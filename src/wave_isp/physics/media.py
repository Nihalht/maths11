"""Heterogeneous velocity-field builders for 2D FDTD wave simulations."""

from __future__ import annotations

import numpy as np


def _grid_coords(nx: int, ny: int, lx: float, ly: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, lx, nx)
    y = np.linspace(0.0, ly, ny)
    return np.meshgrid(x, y, indexing="xy")


def create_homogeneous_medium(nx: int, ny: int, c0: float = 1500.0) -> np.ndarray:
    """Uniform wave speed array of shape ``(ny, nx)``."""
    return np.full((ny, nx), float(c0), dtype=np.float64)


def create_layered_medium(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    c_top: float = 1500.0,
    c_bottom: float = 2400.0,
    interface_y: float | None = None,
    smooth_width: float = 0.0,
) -> np.ndarray:
    """Two-layer velocity profile split along ``y = interface_y``."""
    _, Y = _grid_coords(nx, ny, lx, ly)
    if interface_y is None:
        interface_y = 0.5 * ly
    if smooth_width <= 0.0:
        return np.where(Y >= interface_y, c_top, c_bottom).astype(np.float64)
    alpha = 0.5 * (1.0 + np.tanh((Y - interface_y) / smooth_width))
    return (c_bottom + (c_top - c_bottom) * alpha).astype(np.float64)


def create_lens_medium(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    c0: float = 1500.0,
    c_lens: float = 950.0,
    center: tuple[float, float] | None = None,
    radius: float | None = None,
    smooth_width: float = 0.02,
) -> np.ndarray:
    """Acoustic converging/diverging circular refractive lens in homogeneous background."""
    X, Y = _grid_coords(nx, ny, lx, ly)
    if center is None:
        center = (0.5 * lx, 0.5 * ly)
    if radius is None:
        radius = 0.16 * min(lx, ly)
    r = np.hypot(X - center[0], Y - center[1])
    if smooth_width <= 0.0:
        return np.where(r <= radius, c_lens, c0).astype(np.float64)
    profile = 0.5 * (1.0 - np.tanh((r - radius) / smooth_width))
    return (c0 + (c_lens - c0) * profile).astype(np.float64)


def create_scatterer_medium(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    c0: float = 1500.0,
    scatterers: list[tuple[float, float, float, float]] | None = None,
    seed: int = 42,
    n_random: int = 8,
) -> np.ndarray:
    """Medium containing circular scatterers ``(cx, cy, radius, c_val)``."""
    X, Y = _grid_coords(nx, ny, lx, ly)
    c = np.full((ny, nx), float(c0), dtype=np.float64)
    if scatterers is None:
        rng = np.random.default_rng(seed)
        scatterers = []
        for _ in range(n_random):
            cx = rng.uniform(0.25 * lx, 0.75 * lx)
            cy = rng.uniform(0.25 * ly, 0.75 * ly)
            rad = rng.uniform(0.03 * min(lx, ly), 0.07 * min(lx, ly))
            c_val = c0 * rng.choice([0.55, 1.65])
            scatterers.append((cx, cy, rad, float(c_val)))
    for cx, cy, rad, c_val in scatterers:
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= rad ** 2
        c[mask] = c_val
    return c


def create_reservoir_medium(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    c0: float = 1.0,
    n_scatterers: int = 18,
    seed: int = 7,
) -> np.ndarray:
    """Asymmetric wave-reservoir medium with multi-scale resonant scatterers.

    Designed to maximize rich multipath wave interference, delay diversity, and
    nonlinear spatial mixing while keeping the source/probe margins uncluttered.
    """
    X, Y = _grid_coords(nx, ny, lx, ly)
    rng = np.random.default_rng(seed)
    c = np.full((ny, nx), float(c0), dtype=np.float64)

    # Smooth background gradient breaks translational symmetry
    c += 0.12 * c0 * np.sin(2.0 * np.pi * X / lx) * np.cos(np.pi * Y / ly)

    for _ in range(n_scatterers):
        cx = rng.uniform(0.26 * lx, 0.80 * lx)
        cy = rng.uniform(0.18 * ly, 0.82 * ly)
        rad = rng.uniform(0.025 * min(lx, ly), 0.065 * min(lx, ly))
        c_val = c0 * rng.uniform(0.45, 1.55)
        dist = np.hypot(X - cx, Y - cy)
        w = np.exp(-((dist / rad) ** 4))
        c = c * (1.0 - w) + c_val * w

    return np.clip(c, 0.35 * c0, 1.75 * c0)


def create_defect_medium(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    defect_type: str,
    cx: float | None = None,
    cy: float | None = None,
    radius: float | None = None,
    c0: float = 1500.0,
    dx_sep: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Build test specimen velocity field for ultrasonic/seismic NDT defect classification.

    Defect classes:
    - ``no_defect``: clean homogeneous specimen
    - ``circular_void``: low-velocity air/fluid-filled circular cavity (c = 0.35 * c0)
    - ``high_speed_inclusion``: stiff inclusion (c = 1.65 * c0)
    - ``horizontal_crack``: thin elliptical delamination/crack (c = 0.30 * c0)
    - ``dual_scatterers``: pair of closely spaced voids
    """
    X, Y = _grid_coords(nx, ny, lx, ly)
    c = np.full((ny, nx), float(c0), dtype=np.float64)
    if cx is None:
        cx = 0.5 * lx
    if cy is None:
        cy = 0.5 * ly
    if radius is None:
        radius = 0.07 * min(lx, ly)
    if dx_sep is None:
        dx_sep = 1.8 * radius

    if defect_type == "no_defect":
        pass
    elif defect_type == "circular_void":
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2
        c[mask] = 0.35 * c0
    elif defect_type == "high_speed_inclusion":
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2
        c[mask] = 1.65 * c0
    elif defect_type == "horizontal_crack":
        rx = 1.6 * radius
        ry = 0.32 * radius
        mask = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1.0
        c[mask] = 0.30 * c0
    elif defect_type == "dual_scatterers":
        r_sub = 0.72 * radius
        m1 = (X - (cx - 0.55 * dx_sep)) ** 2 + (Y - cy) ** 2 <= r_sub ** 2
        m2 = (X - (cx + 0.55 * dx_sep)) ** 2 + (Y - cy) ** 2 <= r_sub ** 2
        c[m1 | m2] = 0.35 * c0
    else:
        raise ValueError(f"Unknown defect_type: {defect_type!r}")

    meta = {
        "defect_type": defect_type,
        "cx": float(cx),
        "cy": float(cy),
        "radius": float(radius),
    }
    return c, meta
