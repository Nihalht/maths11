"""Array signal processing primitives: AWGN injection, GCC-PHAT TDOA, Hilbert & spectral features."""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal


def add_awgn(
    signals: np.ndarray,
    snr_db: float | None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add calibrated Additive White Gaussian Noise at target ``snr_db``."""
    arr = np.asarray(signals, dtype=np.float64)
    if snr_db is None or not np.isfinite(snr_db):
        return arr.copy()
    if rng is None:
        rng = np.random.default_rng(0)
    sig_power = float(np.mean(arr ** 2))
    if sig_power <= 1e-30:
        return arr.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=arr.shape)
    return arr + noise


def compute_hilbert_envelope(signals: np.ndarray, axis: int = -1) -> np.ndarray:
    """Analytic signal amplitude envelope via Hilbert transform."""
    analytic = sp_signal.hilbert(signals, axis=axis)
    return np.abs(analytic)


def matched_filter(sig: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalized time-reversed matched filter output for pulse detection."""
    corr = sp_signal.correlate(sig, template, mode="same")
    denom = float(np.linalg.norm(template)) + 1e-15
    return corr / denom


def gcc_phat_tdoa(
    sig_i: np.ndarray,
    sig_j: np.ndarray,
    dt: float,
    max_tau: float | None = None,
    interp: int = 4,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Generalized Cross-Correlation with Phase Transform (GCC-PHAT).

    Returns:
        tau_est: estimated time delay (t_i - t_j in seconds, positive when sig_i lags sig_j)
        peak_val: normalized correlation peak in [0, 1]
        lags: lag axis (seconds)
        cc: correlation profile across ``lags``
    """
    n = sig_i.shape[0] + sig_j.shape[0]
    n_fft = 1 << (n - 1).bit_length()
    fft_i = np.fft.rfft(sig_i, n=n_fft)
    fft_j = np.fft.rfft(sig_j, n=n_fft)
    cross = fft_i * np.conj(fft_j)
    mag = np.abs(cross)
    # Softened PHAT weighting prevents noise amplification in near-zero spectral bins
    eps = 0.05 * float(np.max(mag)) + 1e-18
    phat = cross / (mag + eps)

    n_out = interp * n_fft
    cc_full = np.fft.irfft(phat, n=n_out)
    max_shift = n_out // 2
    if max_tau is not None:
        max_shift = min(max_shift, int(np.ceil(max_tau * interp / dt)))
    cc = np.concatenate((cc_full[-max_shift:], cc_full[: max_shift + 1]))
    lags = np.arange(-max_shift, max_shift + 1, dtype=np.float64) * (dt / interp)

    idx = int(np.argmax(cc))
    tau_est = float(lags[idx])
    peak_val = float(cc[idx] / max(float(np.max(np.abs(cc_full))), 1e-15))
    return tau_est, peak_val, lags, cc


def extract_multichannel_features(
    signals: np.ndarray,
    dt: float,
    n_fft_bins: int = 20,
    n_time_bins: int = 10,
    max_tau: float | None = None,
) -> np.ndarray:
    """Extract physics-informed spatiotemporal, spectral, and TDOA array features.

    Args:
        signals: array of shape ``(n_channels, nt)``
        dt: sampling interval in seconds
    """
    n_ch, nt = signals.shape
    t = np.arange(nt, dtype=np.float64) * dt
    t_span = max(t[-1], dt)

    env = compute_hilbert_envelope(signals, axis=1)
    rms = np.sqrt(np.mean(signals ** 2, axis=1))
    peak = np.max(env, axis=1)
    env_sum = np.sum(env, axis=1) + 1e-15
    t_centroid = (env @ t) / env_sum / t_span
    t_peak = np.argmax(env, axis=1) * dt / t_span

    # Windowed temporal envelope energies (captures arrival dispersion & coda)
    edges = np.linspace(0, nt, n_time_bins + 1, dtype=int)
    time_bins = np.zeros((n_ch, n_time_bins), dtype=np.float64)
    for b in range(n_time_bins):
        seg = env[:, edges[b] : edges[b + 1]]
        time_bins[:, b] = np.sqrt(np.mean(seg ** 2, axis=1)) if seg.shape[1] > 0 else 0.0
    time_bins /= np.max(time_bins) + 1e-15

    # Log-magnitude FFT summary per channel
    spec = np.abs(np.fft.rfft(signals, axis=1))
    spec_len = spec.shape[1]
    useful_hi = max(n_fft_bins, min(spec_len, spec_len // 3))
    spec_sub = spec[:, :useful_hi]
    f_edges = np.linspace(0, useful_hi, n_fft_bins + 1, dtype=int)
    fft_feats = np.zeros((n_ch, n_fft_bins), dtype=np.float64)
    for b in range(n_fft_bins):
        seg = spec_sub[:, f_edges[b] : max(f_edges[b + 1], f_edges[b] + 1)]
        fft_feats[:, b] = np.log1p(np.mean(seg, axis=1))
    fft_feats /= np.max(fft_feats) + 1e-15

    # Pairwise GCC-PHAT TDOA delays against reference channels (anchors 0, mid, last)
    anchors = sorted({0, n_ch // 3, (2 * n_ch) // 3, n_ch - 1})
    tdoa_feats: list[float] = []
    for a in anchors:
        for ch in range(n_ch):
            if ch == a:
                continue
            tau, pk, _, _ = gcc_phat_tdoa(signals[ch], signals[a], dt=dt, max_tau=max_tau, interp=2)
            tdoa_feats.append(tau / t_span)
            tdoa_feats.append(pk)

    global_rms = np.max(rms) + 1e-15
    feats = np.concatenate(
        [
            rms / global_rms,
            peak / (np.max(peak) + 1e-15),
            t_centroid,
            t_peak,
            time_bins.ravel(),
            fft_feats.ravel(),
            np.asarray(tdoa_feats, dtype=np.float64),
        ]
    )
    return feats.astype(np.float64)
