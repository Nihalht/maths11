"""Source excitation waveforms for explicit FDTD wave simulations."""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal


def ricker_wavelet(
    t: np.ndarray | float,
    f0: float,
    t0: float | None = None,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Zero-phase Ricker (Mexican hat) wavelet with peak frequency ``f0`` (Hz)."""
    t_arr = np.asarray(t, dtype=np.float64)
    if t0 is None:
        t0 = 1.25 / f0
    tau = t_arr - t0
    arg = (np.pi * f0 * tau) ** 2
    return amplitude * (1.0 - 2.0 * arg) * np.exp(-arg)


def gaussian_pulse(
    t: np.ndarray | float,
    t0: float,
    sigma: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Smooth Gaussian temporal pulse centered at ``t0`` with width ``sigma``."""
    t_arr = np.asarray(t, dtype=np.float64)
    return amplitude * np.exp(-0.5 * ((t_arr - t0) / sigma) ** 2)


def gaussian_derivative(
    t: np.ndarray | float,
    t0: float,
    sigma: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """First derivative of a Gaussian pulse (zero-DC broadband wavelet)."""
    t_arr = np.asarray(t, dtype=np.float64)
    tau = (t_arr - t0) / sigma
    # Normalized so peak magnitude equals `amplitude`
    norm = np.exp(0.5)
    return -amplitude * norm * tau * np.exp(-0.5 * tau ** 2)


def gabor_tone_burst(
    t: np.ndarray | float,
    f0: float,
    t0: float,
    sigma: float,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Gaussian-windowed narrowband tone burst at center frequency ``f0``."""
    t_arr = np.asarray(t, dtype=np.float64)
    env = np.exp(-0.5 * ((t_arr - t0) / sigma) ** 2)
    return amplitude * env * np.cos(2.0 * np.pi * f0 * (t_arr - t0) + phase)


def linear_chirp(
    t: np.ndarray | float,
    f0: float,
    f1: float,
    duration: float,
    t0: float = 0.0,
    amplitude: float = 1.0,
    window: bool = True,
) -> np.ndarray:
    """Linearly swept frequency chirp active on ``[t0, t0 + duration]``."""
    t_arr = np.asarray(t, dtype=np.float64)
    tau = t_arr - t0
    active = (tau >= 0.0) & (tau <= duration)
    out = np.zeros_like(t_arr, dtype=np.float64)
    if not np.any(active):
        return out
    tau_a = tau[active]
    rate = (f1 - f0) / duration
    phase = 2.0 * np.pi * (f0 * tau_a + 0.5 * rate * tau_a ** 2)
    vals = np.sin(phase)
    if window:
        # Smooth Tukey-like Hann taper on edges (15% each side)
        win = sp_signal.windows.tukey(len(tau_a), alpha=0.3) if len(tau_a) > 2 else 1.0
        if len(tau_a) > 2:
            # Interpolate analytic Tukey envelope on continuous tau_a/duration
            u = tau_a / duration
            win = np.ones_like(u)
            edge = 0.15
            left = u < edge
            right = u > (1.0 - edge)
            win[left] = 0.5 * (1.0 - np.cos(np.pi * u[left] / edge))
            win[right] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - u[right]) / edge))
        vals = vals * win
    out[active] = amplitude * vals
    return out


def continuous_sine(
    t: np.ndarray | float,
    f0: float,
    amplitude: float = 1.0,
    phase: float = 0.0,
    ramp_time: float = 0.0,
) -> np.ndarray:
    """Continuous harmonic source with optional smooth cosine turn-on ramp."""
    t_arr = np.asarray(t, dtype=np.float64)
    vals = amplitude * np.sin(2.0 * np.pi * f0 * t_arr + phase)
    if ramp_time > 0.0:
        ramp = np.where(
            t_arr < ramp_time,
            0.5 * (1.0 - np.cos(np.pi * np.clip(t_arr, 0.0, ramp_time) / ramp_time)),
            1.0,
        )
        vals = vals * ramp
    return vals


def waveform_signal(
    t: np.ndarray,
    kind: str,
    f0: float,
    amplitude: float = 1.0,
    duration: float | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """Generate labeled waveforms for wave-based intelligent signal classification."""
    t_arr = np.asarray(t, dtype=np.float64)
    if duration is None:
        duration = float(t_arr[-1] - t_arr[0]) if len(t_arr) > 1 else 1.0
    t_rel = t_arr - t_arr[0]
    u = np.clip(t_rel / max(duration, 1e-12), 0.0, 1.0)
    # Smooth window to avoid step discontinuities at t=0
    env = np.where(u < 0.1, 0.5 * (1.0 - np.cos(np.pi * u / 0.1)), 1.0)
    env *= np.where(u > 0.9, 0.5 * (1.0 - np.cos(np.pi * (1.0 - u) / 0.1)), 1.0)

    if kind == "sine":
        raw = np.sin(2.0 * np.pi * f0 * t_rel + phase)
    elif kind == "square":
        # Smooth bandlimited-like tanh square wave to avoid extreme Gibbs high-freq noise
        raw = np.tanh(3.5 * np.sin(2.0 * np.pi * f0 * t_rel + phase))
    elif kind == "sawtooth":
        raw = sp_signal.sawtooth(2.0 * np.pi * f0 * t_rel + phase)
    elif kind == "triangle":
        raw = sp_signal.sawtooth(2.0 * np.pi * f0 * t_rel + phase, width=0.5)
    elif kind == "chirp_up":
        return linear_chirp(t_arr, f0=0.6 * f0, f1=1.6 * f0, duration=duration, t0=t_arr[0], amplitude=amplitude)
    elif kind == "chirp_down":
        return linear_chirp(t_arr, f0=1.6 * f0, f1=0.6 * f0, duration=duration, t0=t_arr[0], amplitude=amplitude)
    elif kind == "am_modulated":
        carrier = np.sin(2.0 * np.pi * 1.4 * f0 * t_rel + phase)
        mod = 0.5 * (1.0 + np.cos(2.0 * np.pi * 0.35 * f0 * t_rel))
        raw = carrier * mod
    elif kind == "multi_tone":
        raw = 0.6 * np.sin(2.0 * np.pi * f0 * t_rel + phase) + 0.4 * np.sin(
            2.0 * np.pi * 1.5 * f0 * t_rel + 0.5 * phase
        )
    else:
        raise ValueError(f"Unknown waveform kind: {kind!r}")

    return amplitude * env * raw
