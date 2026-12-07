"""Experiment 1: Phased-Array Source Localization, SRP-PHAT Beamforming, Time-Reversal Mirror, and ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wave_isp.physics.media import create_homogeneous_medium, create_scatterer_medium
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import gabor_tone_burst, linear_chirp, ricker_wavelet
from wave_isp.signal_processing.features import (
    add_awgn,
    extract_multichannel_features,
    gcc_phat_tdoa,
)


def make_l_shaped_array(
    lx: float = 1.0,
    ly: float = 1.0,
    n_top: int = 8,
    n_left: int = 8,
) -> list[tuple[float, float]]:
    """16-element L-shaped receiver array placed inside the sponge boundary margin."""
    top_xs = np.linspace(0.24 * lx, 0.80 * lx, n_top)
    top = [(float(x), 0.82 * ly) for x in top_xs]
    left_ys = np.linspace(0.22 * ly, 0.74 * ly, n_left)
    left = [(0.18 * lx, float(y)) for y in left_ys]
    return top + left


def srp_phat_localize(
    signals: np.ndarray,
    sensor_coords: np.ndarray,
    dt: float,
    c0: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    roi_bounds: tuple[float, float, float, float] = (0.26, 0.76, 0.24, 0.72),
) -> tuple[tuple[float, float], np.ndarray]:
    """Steered Response Power - Phase Transform (SRP-PHAT) acoustic localization.

    Assumes homogeneous speed ``c0`` and unknown emission start time ``t0``.
    """
    n_ch = signals.shape[0]
    max_tau = float(np.hypot(x_grid[-1] - x_grid[0], y_grid[-1] - y_grid[0]) / c0)

    # Precompute pairwise GCC-PHAT curves
    pair_lags = None
    pair_ccs: list[tuple[int, int, np.ndarray]] = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            _, _, lags, cc = gcc_phat_tdoa(signals[i], signals[j], dt=dt, max_tau=max_tau, interp=2)
            pair_lags = lags
            pair_ccs.append((i, j, cc))

    X, Y = np.meshgrid(x_grid, y_grid, indexing="xy")
    x_min, x_max, y_min, y_max = roi_bounds
    mask_roi = (X >= x_min) & (X <= x_max) & (Y >= y_min) & (Y <= y_max)
    pts_x = X[mask_roi]
    pts_y = Y[mask_roi]
    # Distance from each ROI grid point to each sensor: (n_ch, n_pts)
    dists = np.hypot(
        pts_x[None, :] - sensor_coords[:, 0:1],
        pts_y[None, :] - sensor_coords[:, 1:2],
    )
    taus = dists / c0  # travel time

    srp_vals = np.zeros(pts_x.shape[0], dtype=np.float64)
    lag0 = pair_lags[0]
    dlag = pair_lags[1] - pair_lags[0]
    n_lags = len(pair_lags)
    for i, j, cc in pair_ccs:
        dtau = taus[i] - taus[j]
        f_idx = (dtau - lag0) / dlag
        idx_lo = np.clip(np.floor(f_idx).astype(int), 0, n_lags - 2)
        frac = np.clip(f_idx - idx_lo, 0.0, 1.0)
        val = (1.0 - frac) * cc[idx_lo] + frac * cc[idx_lo + 1]
        srp_vals += val

    srp_map = np.full(X.shape, -np.inf, dtype=np.float64)
    srp_map[mask_roi] = srp_vals
    best_flat = int(np.argmax(srp_vals))
    est = (float(pts_x[best_flat]), float(pts_y[best_flat]))
    # Normalize map on ROI for plotting
    valid_min = float(np.min(srp_vals))
    valid_max = float(np.max(srp_vals))
    srp_norm = np.zeros_like(srp_map)
    if valid_max > valid_min:
        srp_norm[mask_roi] = (srp_vals - valid_min) / (valid_max - valid_min)
    return est, srp_norm


def time_reversal_fdtd_localize(
    signals: np.ndarray,
    sensor_coords: Sequence[tuple[float, float]],
    solver: WaveSolver2D,
    dt: float,
    roi_bounds: tuple[float, float, float, float] = (0.26, 0.76, 0.24, 0.72),
    sensor_exclusion_radius: float = 0.075,
) -> tuple[tuple[float, float], np.ndarray, dict[int, np.ndarray]]:
    """Refocus recorded sensor waves back to the source via explicit FDTD Time-Reversal Mirror."""
    nt = signals.shape[1]
    rev_sources = [(float(sx), float(sy), signals[k, ::-1].copy()) for k, (sx, sy) in enumerate(sensor_coords)]

    snap_steps = [
        int(0.25 * nt),
        int(0.50 * nt),
        int(0.75 * nt),
        nt - 2,
    ]
    res = solver.run(
        nt=nt,
        dt=dt,
        point_sources=rev_sources,
        snapshot_steps=snap_steps,
        record_energy=False,
    )

    x_min, x_max, y_min, y_max = roi_bounds
    roi_mask = (
        (solver.X >= x_min)
        & (solver.X <= x_max)
        & (solver.Y >= y_min)
        & (solver.Y <= y_max)
    )
    for sx, sy in sensor_coords:
        roi_mask &= (solver.X - sx) ** 2 + (solver.Y - sy) ** 2 >= sensor_exclusion_radius ** 2

    trm_energy = res.max_field_map ** 2
    # Illumination compensation (reverse-time migration preconditioner):
    # divides out 2-sided L-array geometric 1/r amplitude bias near sensors
    illum = np.zeros_like(trm_energy)
    for sx, sy in sensor_coords:
        illum += 1.0 / (np.hypot(solver.X - sx, solver.Y - sy) + 0.08)
    trm_compensated = trm_energy / (illum ** 2)

    masked = np.where(roi_mask, trm_compensated, -1.0)
    iy_best, ix_best = np.unravel_index(int(np.argmax(masked)), masked.shape)
    est = (float(solver.x[ix_best]), float(solver.y[iy_best]))
    norm_map = np.where(roi_mask, trm_compensated / max(float(np.max(masked)), 1e-18), 0.0)
    return est, norm_map, res.snapshots


def run_localization_and_trm_experiment(seed: int = 42) -> dict:
    """Benchmark SRP-PHAT vs FDTD Time-Reversal Mirror vs ML Array Localization."""
    rng = np.random.default_rng(seed)
    lx, ly = 1.0, 1.0
    nx, ny = 101, 101
    c0 = 1500.0
    sensors = make_l_shaped_array(lx, ly, n_top=8, n_left=8)
    sensor_arr = np.asarray(sensors, dtype=np.float64)

    # 1. Build both homogeneous and heterogeneous multi-scatterer media
    c_hom = create_homogeneous_medium(nx, ny, c0=c0)
    scatterers = [
        (0.46, 0.56, 0.075, 2550.0),
        (0.62, 0.48, 0.065, 780.0),
        (0.38, 0.40, 0.055, 2400.0),
        (0.55, 0.66, 0.050, 820.0),
        (0.50, 0.34, 0.060, 2350.0),
    ]
    c_het = create_scatterer_medium(nx, ny, lx, ly, c0=c0, scatterers=scatterers)

    solver_hom = WaveSolver2D(lx, ly, nx, ny, c=c_hom, boundary="sponge", spatial_order=2, sponge_width=14)
    solver_het = WaveSolver2D(lx, ly, nx, ny, c=c_het, boundary="sponge", spatial_order=2, sponge_width=14)

    # Use same dt governed by max speed in heterogeneous medium
    dt = solver_het.max_dt(safety=0.80)
    t_end = 1.15e-3
    nt = int(np.floor(t_end / dt)) + 1

    # Showcase case: source hidden behind scatterers
    showcase_src = (0.56, 0.38)
    f0 = 5500.0
    t0 = 2.0e-4
    showcase_sig = lambda t: ricker_wavelet(t, f0=f0, t0=t0, amplitude=1.0)
    fwd_snaps = [int(0.22 * nt), int(0.42 * nt), int(0.65 * nt)]

    res_fwd_hom = solver_hom.run(
        nt=nt, dt=dt, point_sources=[(showcase_src[0], showcase_src[1], showcase_sig)],
        receivers=sensors, snapshot_steps=fwd_snaps, record_energy=False,
    )
    res_fwd_het = solver_het.run(
        nt=nt, dt=dt, point_sources=[(showcase_src[0], showcase_src[1], showcase_sig)],
        receivers=sensors, snapshot_steps=fwd_snaps, record_energy=False,
    )

    # Add 10 dB sensor noise to showcase signals
    sig_hom_noisy = add_awgn(res_fwd_hom.receiver_signals, snr_db=10.0, rng=rng)
    sig_het_noisy = add_awgn(res_fwd_het.receiver_signals, snr_db=10.0, rng=rng)

    srp_hom_est, srp_hom_map = srp_phat_localize(sig_hom_noisy, sensor_arr, dt, c0, solver_hom.x, solver_hom.y)
    srp_het_est, srp_het_map = srp_phat_localize(sig_het_noisy, sensor_arr, dt, c0, solver_het.x, solver_het.y)

    trm_hom_est, trm_hom_map, _ = time_reversal_fdtd_localize(sig_hom_noisy, sensors, solver_hom, dt)
    trm_het_est, trm_het_map, trm_het_snaps = time_reversal_fdtd_localize(sig_het_noisy, sensors, solver_het, dt)

    # 2. Systematic Benchmark across 24 test sources in both homogeneous & heterogeneous media (SNR=10 dB)
    eval_rows: list[dict] = []
    n_eval = 20
    eval_points = [
        (float(rng.uniform(0.30, 0.72)), float(rng.uniform(0.28, 0.68)))
        for _ in range(n_eval)
    ]
    for medium_name, solver_m in (("Homogeneous", solver_hom), ("Heterogeneous", solver_het)):
        for idx, (sx, sy) in enumerate(eval_points):
            f_rand = float(rng.uniform(4500.0, 6800.0))
            t0_rand = float(rng.uniform(1.5e-4, 2.8e-4))
            sig_fn = lambda t, f=f_rand, t_s=t0_rand: ricker_wavelet(t, f0=f, t0=t_s)
            fwd = solver_m.run(nt=nt, dt=dt, point_sources=[(sx, sy, sig_fn)], receivers=sensors, record_energy=False)
            for snr in (None, 10.0, 3.0):
                noisy = add_awgn(fwd.receiver_signals, snr_db=snr, rng=rng)
                est_srp, _ = srp_phat_localize(noisy, sensor_arr, dt, c0, solver_m.x, solver_m.y)
                est_trm, _, _ = time_reversal_fdtd_localize(noisy, sensors, solver_m, dt)
                err_srp = float(np.hypot(est_srp[0] - sx, est_srp[1] - sy)) * 1000.0  # mm
                err_trm = float(np.hypot(est_trm[0] - sx, est_trm[1] - sy)) * 1000.0  # mm
                eval_rows.append(
                    {
                        "medium": medium_name,
                        "sample_id": idx,
                        "snr_db": "Clean" if snr is None else f"{int(snr)} dB",
                        "true_x": sx,
                        "true_y": sy,
                        "srp_error_mm": err_srp,
                        "trm_error_mm": err_trm,
                    }
                )

    benchmark_df = pd.DataFrame(eval_rows)

    # 3. ML Intelligent Array Localization & Source Signature Classification in Heterogeneous Medium
    # Fast slightly coarser grid (81x81) for generating 180 diverse multi-waveform training/test examples
    nx_ml, ny_ml = 81, 81
    c_het_ml = create_scatterer_medium(nx_ml, ny_ml, lx, ly, c0=c0, scatterers=scatterers)
    solver_ml = WaveSolver2D(lx, ly, nx_ml, ny_ml, c=c_het_ml, boundary="sponge", spatial_order=2, sponge_width=12)
    dt_ml = solver_ml.max_dt(safety=0.80)
    nt_ml = int(np.floor(1.10e-3 / dt_ml)) + 1

    wave_classes = ["ricker", "gabor", "chirp"]
    n_samples_ml = 180
    X_feats: list[np.ndarray] = []
    y_coords: list[list[float]] = []
    y_cls: list[int] = []
    snr_list: list[float] = []
    max_tau_ml = float(np.hypot(lx, ly) / c0)

    for i in range(n_samples_ml):
        sx = float(rng.uniform(0.28, 0.74))
        sy = float(rng.uniform(0.26, 0.70))
        cls_id = i % len(wave_classes)
        kind = wave_classes[cls_id]
        f_c = float(rng.uniform(4500.0, 7000.0))
        t_start = float(rng.uniform(1.4e-4, 2.8e-4))
        if kind == "ricker":
            s_fn = lambda t, f=f_c, ts=t_start: ricker_wavelet(t, f0=f, t0=ts)
        elif kind == "gabor":
            s_fn = lambda t, f=f_c, ts=t_start: gabor_tone_burst(t, f0=f, t0=ts + 8e-5, sigma=7e-5)
        else:
            s_fn = lambda t, f=f_c, ts=t_start: linear_chirp(t, f0=0.6 * f, f1=1.4 * f, duration=2.5e-4, t0=ts)

        res_i = solver_ml.run(nt=nt_ml, dt=dt_ml, point_sources=[(sx, sy, s_fn)], receivers=sensors, record_energy=False)
        snr_db = float(rng.choice([25.0, 15.0, 10.0, 5.0]))
        sig_noisy = add_awgn(res_i.receiver_signals, snr_db=snr_db, rng=rng)
        feat = extract_multichannel_features(sig_noisy, dt=dt_ml, n_fft_bins=10, n_time_bins=6, max_tau=max_tau_ml)
        X_feats.append(feat)
        y_coords.append([sx, sy])
        y_cls.append(cls_id)
        snr_list.append(snr_db)

    X_arr = np.vstack(X_feats)
    Y_coord = np.asarray(y_coords, dtype=np.float64)
    Y_cls = np.asarray(y_cls, dtype=int)
    snr_arr = np.asarray(snr_list, dtype=np.float64)

    idx_all = np.arange(n_samples_ml)
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.25, random_state=seed, stratify=Y_cls)

    reg_rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
    reg_rf.fit(X_arr[tr_idx], Y_coord[tr_idx])
    pred_rf = reg_rf.predict(X_arr[te_idx])
    err_rf_mm = np.hypot(pred_rf[:, 0] - Y_coord[te_idx, 0], pred_rf[:, 1] - Y_coord[te_idx, 1]) * 1000.0

    reg_mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=2.5, max_iter=1000, random_state=seed, early_stopping=False),
    )
    reg_mlp.fit(X_arr[tr_idx], Y_coord[tr_idx])
    pred_mlp = reg_mlp.predict(X_arr[te_idx])
    err_mlp_mm = np.hypot(pred_mlp[:, 0] - Y_coord[te_idx, 0], pred_mlp[:, 1] - Y_coord[te_idx, 1]) * 1000.0

    clf_rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    clf_rf.fit(X_arr[tr_idx], Y_cls[tr_idx])
    pred_cls = clf_rf.predict(X_arr[te_idx])
    cls_acc = float(accuracy_score(Y_cls[te_idx], pred_cls))

    ml_summary = {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "rf_mean_error_mm": float(np.mean(err_rf_mm)),
        "rf_median_error_mm": float(np.median(err_rf_mm)),
        "mlp_mean_error_mm": float(np.mean(err_mlp_mm)),
        "mlp_median_error_mm": float(np.median(err_mlp_mm)),
        "waveform_classification_accuracy": cls_acc,
        "y_true_test": Y_coord[te_idx],
        "y_pred_rf_test": pred_rf,
        "y_pred_mlp_test": pred_mlp,
        "err_rf_mm": err_rf_mm,
        "err_mlp_mm": err_mlp_mm,
        "snr_test": snr_arr[te_idx],
        "cls_true_test": Y_cls[te_idx],
        "cls_pred_test": pred_cls,
        "wave_classes": wave_classes,
    }

    return {
        "showcase": {
            "true_source": showcase_src,
            "sensors": sensor_arr,
            "x": solver_het.x,
            "y": solver_het.y,
            "t": res_fwd_het.t,
            "c_het": c_het,
            "fwd_het_snapshots": res_fwd_het.snapshots,
            "fwd_het_signals": sig_het_noisy,
            "srp_hom_est": srp_hom_est,
            "srp_hom_map": srp_hom_map,
            "srp_het_est": srp_het_est,
            "srp_het_map": srp_het_map,
            "trm_hom_est": trm_hom_est,
            "trm_hom_map": trm_hom_map,
            "trm_het_est": trm_het_est,
            "trm_het_map": trm_het_map,
            "trm_het_snapshots": trm_het_snaps,
            "srp_hom_err_mm": float(np.hypot(srp_hom_est[0] - showcase_src[0], srp_hom_est[1] - showcase_src[1]) * 1000.0),
            "srp_het_err_mm": float(np.hypot(srp_het_est[0] - showcase_src[0], srp_het_est[1] - showcase_src[1]) * 1000.0),
            "trm_hom_err_mm": float(np.hypot(trm_hom_est[0] - showcase_src[0], trm_hom_est[1] - showcase_src[1]) * 1000.0),
            "trm_het_err_mm": float(np.hypot(trm_het_est[0] - showcase_src[0], trm_het_est[1] - showcase_src[1]) * 1000.0),
        },
        "benchmark_df": benchmark_df,
        "ml_summary": ml_summary,
    }
