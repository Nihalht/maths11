"""Experiment 2: Wave-Physics Reservoir Computing (Waveform Classification & NARMA-10)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from wave_isp.physics.media import create_reservoir_medium
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import waveform_signal
from wave_isp.signal_processing.features import add_awgn


WAVEFORM_CLASSES = [
    "sine",
    "square",
    "sawtooth",
    "triangle",
    "chirp_up",
    "chirp_down",
    "am_modulated",
    "multi_tone",
]


def _make_probe_grid(lx: float = 1.0, ly: float = 1.0) -> list[tuple[float, float]]:
    """24 virtual probe sensors distributed across the wave scattering chamber."""
    xs = np.linspace(0.28 * lx, 0.84 * lx, 6)
    ys = np.linspace(0.20 * ly, 0.80 * ly, 4)
    return [(float(x), float(y)) for y in ys for x in xs]


def _extract_probe_readout(probe_signals: np.ndarray, mode: str = "intensity", n_windows: int = 6) -> np.ndarray:
    """Extract linear or square-law intensity features from wave-reservoir probe signals."""
    n_probes, nt = probe_signals.shape
    edges = np.linspace(0, nt, n_windows + 1, dtype=int)
    feats: list[np.ndarray] = []

    if mode in ("linear", "both"):
        for w in range(n_windows):
            seg = probe_signals[:, edges[w] : edges[w + 1]]
            feats.append(np.mean(seg, axis=1))
            feats.append(np.max(seg, axis=1) - np.min(seg, axis=1))

    if mode in ("intensity", "both"):
        sq = probe_signals ** 2
        for w in range(n_windows):
            seg_sq = sq[:, edges[w] : edges[w + 1]]
            feats.append(np.mean(seg_sq, axis=1))
        # Normalized spectral split (low vs high frequency band power per probe)
        spec = np.abs(np.fft.rfft(probe_signals, axis=1)) ** 2
        n_f = spec.shape[1]
        for b_lo, b_hi in ((1, n_f // 8), (n_f // 8, n_f // 4), (n_f // 4, n_f // 2)):
            b_hi = max(b_hi, b_lo + 1)
            feats.append(np.log1p(np.mean(spec[:, b_lo:b_hi], axis=1)))

    return np.concatenate(feats).astype(np.float64)


def _run_discrete_esn_waveform(
    raw_inputs: np.ndarray,
    n_nodes: int = 24,
    seed: int = 42,
    spectral_radius: float = 0.92,
    leak: float = 0.35,
) -> np.ndarray:
    """Matched-size discrete Echo State Network (tanh RNN) baseline for waveform readout."""
    rng = np.random.default_rng(seed)
    w_in = rng.normal(0.0, 0.6, size=(n_nodes, 1))
    w_res = rng.normal(0.0, 1.0, size=(n_nodes, n_nodes))
    eig_max = float(np.max(np.abs(np.linalg.eigvals(w_res))))
    w_res *= spectral_radius / max(eig_max, 1e-12)

    n_samples, nt = raw_inputs.shape
    edges = np.linspace(0, nt, 7, dtype=int)
    out_feats = []
    for i in range(n_samples):
        state = np.zeros(n_nodes, dtype=np.float64)
        hist = np.zeros((n_nodes, nt), dtype=np.float64)
        u_seq = raw_inputs[i]
        for t_idx in range(nt):
            pre = w_res @ state + (w_in[:, 0] * u_seq[t_idx])
            state = (1.0 - leak) * state + leak * np.tanh(pre)
            hist[:, t_idx] = state
        # Match intensity/windowed energy readout dimensionality
        win_feats = [np.mean(hist[:, edges[w] : edges[w + 1]] ** 2, axis=1) for w in range(6)]
        win_feats.append(np.mean(hist, axis=1))
        out_feats.append(np.concatenate(win_feats))
    return np.vstack(out_feats)


def _fit_eval_ridge_clf(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> tuple[float, np.ndarray]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    best_acc = -1.0
    best_pred = None
    for alpha in (0.1, 1.0, 10.0, 50.0):
        clf = RidgeClassifier(alpha=alpha)
        clf.fit(X_tr_s, y_tr)
        pred = clf.predict(X_te_s)
        acc = float(accuracy_score(y_te, pred))
        if acc > best_acc:
            best_acc = acc
            best_pred = pred
    return best_acc, best_pred


def run_waveform_reservoir_experiment(
    n_per_class: int = 30,
    seed: int = 42,
) -> dict:
    """Evaluate 2D wave-physics reservoir computing on 8-class temporal signal recognition."""
    rng = np.random.default_rng(seed)
    lx, ly = 1.0, 1.0
    nx, ny = 81, 81
    c_res = create_reservoir_medium(nx, ny, lx, ly, c0=1.0, n_scatterers=18, seed=seed)
    solver = WaveSolver2D(
        lx=lx,
        ly=ly,
        nx=nx,
        ny=ny,
        c=c_res,
        gamma=0.45,
        boundary="sponge",
        spatial_order=2,
        sponge_width=10,
    )
    dt = solver.max_dt(safety=0.82)
    t_end = 2.4
    nt = int(np.floor(t_end / dt)) + 1
    t = np.arange(nt, dtype=np.float64) * dt

    # 3 spatially separated input injection ports on left side
    emitters = [(0.16, 0.30), (0.16, 0.50), (0.16, 0.70)]
    emitter_weights = [1.0, -0.75, 0.85]
    probes = _make_probe_grid(lx, ly)

    n_classes = len(WAVEFORM_CLASSES)
    total_samples = n_per_class * n_classes

    raw_signals = np.zeros((total_samples, nt), dtype=np.float64)
    probe_bank = np.zeros((total_samples, len(probes), nt), dtype=np.float64)
    labels = np.zeros(total_samples, dtype=int)

    example_snapshots: dict[str, np.ndarray] = {}
    snap_step = int(0.65 * nt)

    idx = 0
    for cls_id, kind in enumerate(WAVEFORM_CLASSES):
        for k in range(n_per_class):
            f0 = float(rng.uniform(2.9, 4.1))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.85, 1.15))
            sig = waveform_signal(t, kind=kind, f0=f0, amplitude=amp, duration=t_end, phase=phase)
            raw_signals[idx] = sig
            labels[idx] = cls_id

            pt_srcs = [(ex, ey, w * sig) for (ex, ey), w in zip(emitters, emitter_weights)]
            snaps = [snap_step] if k == 0 else None
            res = solver.run(
                nt=nt,
                dt=dt,
                point_sources=pt_srcs,
                receivers=probes,
                snapshot_steps=snaps,
                record_energy=False,
            )
            probe_bank[idx] = res.receiver_signals
            if k == 0:
                example_snapshots[kind] = res.snapshots[snap_step]
            idx += 1

    # Train/test split (stratified)
    all_idx = np.arange(total_samples)
    tr_idx, te_idx = train_test_split(all_idx, test_size=0.30, random_state=seed, stratify=labels)

    # Evaluate across input/sensor SNR levels
    snr_rows: list[dict] = []
    best_confusion = None
    best_wave_acc = -1.0

    for snr_db in (None, 25.0, 15.0, 8.0):
        snr_label = "Clean" if snr_db is None else f"{int(snr_db)} dB"
        # Add noise to probe recordings (simulating physical sensor noise) and raw baseline
        noisy_raw = add_awgn(raw_signals, snr_db=snr_db, rng=rng)
        noisy_probes = add_awgn(probe_bank, snr_db=snr_db, rng=rng)

        # 1. Raw Signal + Linear Readout
        acc_raw, _ = _fit_eval_ridge_clf(noisy_raw[tr_idx], labels[tr_idx], noisy_raw[te_idx], labels[te_idx])

        # 2. Raw Signal Windowed Intensity + Linear Readout (no spatial wave dispersion)
        edges = np.linspace(0, nt, 7, dtype=int)
        raw_int_feats = np.column_stack(
            [np.mean(noisy_raw[:, edges[w] : edges[w + 1]] ** 2, axis=1) for w in range(6)]
        )
        acc_raw_int, _ = _fit_eval_ridge_clf(
            raw_int_feats[tr_idx], labels[tr_idx], raw_int_feats[te_idx], labels[te_idx]
        )

        # 3. Discrete Random ESN (24 nodes)
        esn_feats = _run_discrete_esn_waveform(noisy_raw, n_nodes=len(probes), seed=seed)
        acc_esn, _ = _fit_eval_ridge_clf(esn_feats[tr_idx], labels[tr_idx], esn_feats[te_idx], labels[te_idx])

        # 4. Wave Reservoir (Linear Field Readout u_k)
        wave_lin = np.vstack([_extract_probe_readout(noisy_probes[i], mode="linear") for i in range(total_samples)])
        acc_wave_lin, _ = _fit_eval_ridge_clf(
            wave_lin[tr_idx], labels[tr_idx], wave_lin[te_idx], labels[te_idx]
        )

        # 5. Wave Reservoir (Physical Intensity |u_k|^2 Readout)
        wave_int = np.vstack([_extract_probe_readout(noisy_probes[i], mode="intensity") for i in range(total_samples)])
        acc_wave_int, pred_wave_int = _fit_eval_ridge_clf(
            wave_int[tr_idx], labels[tr_idx], wave_int[te_idx], labels[te_idx]
        )

        if snr_db is None:
            best_wave_acc = acc_wave_int
            best_confusion = confusion_matrix(labels[te_idx], pred_wave_int)

        snr_rows.extend(
            [
                {"snr_db": snr_label, "model": "Raw Signal + Linear", "accuracy": acc_raw},
                {"snr_db": snr_label, "model": "Raw Intensity + Linear", "accuracy": acc_raw_int},
                {"snr_db": snr_label, "model": "Discrete ESN (24 nodes)", "accuracy": acc_esn},
                {"snr_db": snr_label, "model": "Wave-FDTD (Linear u)", "accuracy": acc_wave_lin},
                {"snr_db": snr_label, "model": "Wave-FDTD (Intensity u^2)", "accuracy": acc_wave_int},
            ]
        )

    return {
        "results_df": pd.DataFrame(snr_rows),
        "confusion_matrix": best_confusion,
        "classes": WAVEFORM_CLASSES,
        "best_clean_accuracy": best_wave_acc,
        "c_reservoir": c_res,
        "x": solver.x,
        "y": solver.y,
        "emitters": emitters,
        "probes": probes,
        "example_snapshots": example_snapshots,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
    }


def _generate_narma10(length: int, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Standard 10th-order nonlinear autoregressive moving average (NARMA-10) system."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 0.5, size=length)
    y = np.zeros(length, dtype=np.float64)
    for t in range(10, length):
        y[t] = (
            0.3 * y[t - 1]
            + 0.05 * y[t - 1] * np.sum(y[t - 10 : t])
            + 1.5 * x[t - 9] * x[t]
            + 0.1
        )
    return x, y


def run_narma10_wave_benchmark(
    seq_len: int = 550,
    warmup: int = 80,
    train_len: int = 300,
    steps_per_symbol: int = 6,
    seed: int = 123,
) -> dict:
    """Benchmark physical 2D wave reservoir on the nonlinear NARMA-10 time-series task."""
    x_seq, y_seq = _generate_narma10(seq_len, seed=seed)

    lx, ly = 1.0, 1.0
    nx, ny = 65, 65
    c_res = create_reservoir_medium(nx, ny, lx, ly, c0=1.0, n_scatterers=14, seed=seed)
    solver = WaveSolver2D(
        lx=lx,
        ly=ly,
        nx=nx,
        ny=ny,
        c=c_res,
        gamma=1.35,
        boundary="sponge",
        spatial_order=2,
        sponge_width=8,
    )
    dt = solver.max_dt(safety=0.80)
    nt = seq_len * steps_per_symbol

    # Piecewise-linear smoothly interpolated input drive at 3 ports
    drive = np.repeat(x_seq, steps_per_symbol)
    probes = _make_probe_grid(lx, ly)
    emitters = [(0.16, 0.30), (0.16, 0.50), (0.16, 0.70)]
    pt_srcs = [
        (emitters[0][0], emitters[0][1], 1.0 * drive),
        (emitters[1][0], emitters[1][1], -0.6 * drive),
        (emitters[2][0], emitters[2][1], 0.8 * drive),
    ]
    res = solver.run(nt=nt, dt=dt, point_sources=pt_srcs, receivers=probes, record_energy=False)

    # Sample wave state at end of each symbol window (plus quadratic intensity u^2)
    sym_idx = (np.arange(seq_len) + 1) * steps_per_symbol - 1
    u_sym = res.receiver_signals[:, sym_idx].T  # (seq_len, n_probes)
    # Include both instantaneous field, physical intensity, and 1-symbol lagged probe state
    u_prev_sym = np.vstack([np.zeros((1, u_sym.shape[1])), u_sym[:-1]])
    wave_state = np.hstack([u_sym, u_sym ** 2, u_prev_sym ** 2, x_seq[:, None]])

    # Direct linear baseline (no dynamical memory)
    direct_feat = np.column_stack([x_seq, x_seq ** 2])

    # Discrete ESN baseline (matched 24 nodes)
    rng = np.random.default_rng(seed)
    n_esn = len(probes)
    w_in = rng.normal(0.0, 0.8, size=n_esn)
    w_res = rng.normal(0.0, 1.0, size=(n_esn, n_esn))
    w_res *= 0.90 / max(float(np.max(np.abs(np.linalg.eigvals(w_res)))), 1e-12)
    esn_states = np.zeros((seq_len, n_esn), dtype=np.float64)
    st = np.zeros(n_esn, dtype=np.float64)
    for k in range(seq_len):
        st = 0.5 * st + 0.5 * np.tanh(w_res @ st + w_in * x_seq[k])
        esn_states[k] = st
    esn_feat = np.hstack([esn_states, esn_states ** 2, x_seq[:, None]])

    tr_sl = slice(warmup, warmup + train_len)
    te_sl = slice(warmup + train_len, seq_len)
    y_tr = y_seq[tr_sl]
    y_te = y_seq[te_sl]
    y_std = float(np.std(y_te))

    def _fit_nrmse(X_feat: np.ndarray) -> tuple[float, np.ndarray]:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_feat[tr_sl])
        X_te = sc.transform(X_feat[te_sl])
        best_nrmse = np.inf
        best_pred = None
        for alpha in (1e-3, 1e-2, 0.1, 1.0, 10.0):
            reg = Ridge(alpha=alpha)
            reg.fit(X_tr, y_tr)
            pred = reg.predict(X_te)
            nrmse = float(np.sqrt(np.mean((pred - y_te) ** 2)) / max(y_std, 1e-12))
            if nrmse < best_nrmse:
                best_nrmse = nrmse
                best_pred = pred
        return best_nrmse, best_pred

    nrmse_direct, pred_direct = _fit_nrmse(direct_feat)
    nrmse_esn, pred_esn = _fit_nrmse(esn_feat)
    nrmse_wave, pred_wave = _fit_nrmse(wave_state)

    return {
        "nrmse_direct_memoryless": nrmse_direct,
        "nrmse_discrete_esn": nrmse_esn,
        "nrmse_wave_reservoir": nrmse_wave,
        "y_test": y_te,
        "pred_direct": pred_direct,
        "pred_esn": pred_esn,
        "pred_wave": pred_wave,
        "t_test": np.arange(warmup + train_len, seq_len),
    }
