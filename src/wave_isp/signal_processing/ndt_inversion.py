"""Experiment 3: Active Ultrasonic/Seismic NDT Defect Classification & Localization via FDTD + 1D-CNN."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from wave_isp.physics.media import create_defect_medium
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import ricker_wavelet
from wave_isp.signal_processing.features import add_awgn, extract_multichannel_features


DEFECT_CLASSES = [
    "no_defect",
    "circular_void",
    "high_speed_inclusion",
    "horizontal_crack",
    "dual_scatterers",
]


class MultiSensorWaveCNN(nn.Module):
    """Multi-task 1D-CNN operating directly on multi-channel ultrasonic sensor time-series."""

    def __init__(self, in_channels: int, n_classes: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(6),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(96 * 6, 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, n_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(96 * 6, 96),
            nn.GELU(),
            nn.Linear(96, 3),  # cx, cy, radius
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        return self.cls_head(h), self.reg_head(h)


def run_ndt_defect_experiment(
    n_per_class: int = 55,
    snr_db: float = 15.0,
    seed: int = 42,
) -> dict:
    """Simulate active ultrasonic NDT array scans and evaluate ML/DL defect inversion."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    lx, ly = 1.0, 1.0
    nx, ny = 89, 89
    c0 = 1500.0
    # Max wave speed occurs in high_speed_inclusion (1.65 * c0)
    c_max_global = 1.65 * c0

    emitter = (0.50, 0.83)
    sensor_xs = np.linspace(0.20, 0.80, 12)
    sensors = [(float(sx), 0.83) for sx in sensor_xs]

    # Reference dt using global max speed so all classes share an identical time grid
    solver_ref = WaveSolver2D(lx, ly, nx, ny, c=c0, boundary="sponge", spatial_order=2, sponge_width=13)
    dt = float(0.80 / (c_max_global * np.hypot(1.0 / solver_ref.dx, 1.0 / solver_ref.dy)))
    t_end = 1.10e-3
    nt = int(np.floor(t_end / dt)) + 1
    f0 = 5500.0
    src_fn = lambda t: ricker_wavelet(t, f0=f0, t0=2.0e-4)

    # Baseline clean incident field (no_defect)
    res_base = solver_ref.run(
        nt=nt, dt=dt, point_sources=[(emitter[0], emitter[1], src_fn)],
        receivers=sensors, record_energy=False,
    )
    base_sig = res_base.receiver_signals  # (12, nt)

    # Downsample time axis by stride 2 for compact CNN waveforms
    stride = 2
    nt_ds = len(range(0, nt, stride))
    n_total = n_per_class * len(DEFECT_CLASSES)
    scattered_bank = np.zeros((n_total, len(sensors), nt_ds), dtype=np.float32)
    physics_feats: list[np.ndarray] = []
    y_cls = np.zeros(n_total, dtype=int)
    y_loc = np.zeros((n_total, 3), dtype=np.float32)  # cx, cy, radius

    example_cases: dict[str, dict] = {}
    snap_step = int(0.45 * nt)
    max_tau = float(np.hypot(lx, ly) / c0)

    idx = 0
    for cls_id, dtype in enumerate(DEFECT_CLASSES):
        for k in range(n_per_class):
            if dtype == "no_defect":
                cx, cy, rad = 0.50, 0.45, 0.0
                c_field, _ = create_defect_medium(nx, ny, lx, ly, defect_type=dtype, c0=c0)
                sig_total = base_sig
                snap = None
                if k == 0:
                    r0 = solver_ref.run(
                        nt=nt, dt=dt, point_sources=[(emitter[0], emitter[1], src_fn)],
                        receivers=sensors, snapshot_steps=[snap_step], record_energy=False,
                    )
                    snap = r0.snapshots[snap_step]
            else:
                cx = float(rng.uniform(0.28, 0.72))
                cy = float(rng.uniform(0.26, 0.64))
                rad = float(rng.uniform(0.050, 0.088))
                c_field, _ = create_defect_medium(
                    nx, ny, lx, ly, defect_type=dtype, cx=cx, cy=cy, radius=rad, c0=c0
                )
                solver_d = WaveSolver2D(
                    lx, ly, nx, ny, c=c_field, boundary="sponge", spatial_order=2, sponge_width=13
                )
                snaps = [snap_step] if k == 0 else None
                res_d = solver_d.run(
                    nt=nt, dt=dt, point_sources=[(emitter[0], emitter[1], src_fn)],
                    receivers=sensors, snapshot_steps=snaps, record_energy=False,
                )
                sig_total = res_d.receiver_signals
                snap = res_d.snapshots[snap_step] if k == 0 else None

            # Differential scattered signal + calibrated realistic transducer noise
            # Reference noise floor based on incident peak amplitude so no_defect isn't amplified
            scattered = sig_total - base_sig
            inc_rms = float(np.sqrt(np.mean(base_sig ** 2)))
            noise_std = inc_rms / (10.0 ** (snr_db / 20.0)) * 0.35
            scattered_noisy = scattered + rng.normal(0.0, noise_std, size=scattered.shape)

            scattered_bank[idx] = scattered_noisy[:, ::stride].astype(np.float32)
            physics_feats.append(
                extract_multichannel_features(
                    scattered_noisy, dt=dt, n_fft_bins=16, n_time_bins=8, max_tau=max_tau
                )
            )
            # Append unnormalized energy log-scale feature to distinguish no_defect vs scatterer!
            scat_rms = float(np.sqrt(np.mean(scattered_noisy ** 2)))
            physics_feats[-1] = np.append(physics_feats[-1], np.log1p(scat_rms / (noise_std + 1e-12)))

            y_cls[idx] = cls_id
            y_loc[idx] = [cx, cy, rad]

            if k == 0:
                example_cases[dtype] = {
                    "c_field": c_field,
                    "snapshot": snap,
                    "scattered_bscan": scattered_noisy,
                    "cx": cx,
                    "cy": cy,
                    "radius": rad,
                }
            idx += 1

    X_phys = np.vstack(physics_feats)
    all_idx = np.arange(n_total)
    tr_idx, te_idx = train_test_split(all_idx, test_size=0.25, random_state=seed, stratify=y_cls)

    # Model A: Physics-Informed Feature RandomForest Classifier + Defect Localization Regressor
    rf_clf = RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1)
    rf_clf.fit(X_phys[tr_idx], y_cls[tr_idx])
    rf_pred_cls = rf_clf.predict(X_phys[te_idx])
    rf_acc = float(accuracy_score(y_cls[te_idx], rf_pred_cls))
    rf_f1 = float(f1_score(y_cls[te_idx], rf_pred_cls, average="macro"))

    # Train RF localization only on defective samples (cls > 0)
    def_tr = tr_idx[y_cls[tr_idx] > 0]
    def_te = te_idx[y_cls[te_idx] > 0]
    rf_reg = RandomForestRegressor(n_estimators=250, random_state=seed, n_jobs=-1)
    rf_reg.fit(X_phys[def_tr], y_loc[def_tr])
    rf_pred_loc = rf_reg.predict(X_phys[def_te])
    rf_loc_err_mm = np.hypot(rf_pred_loc[:, 0] - y_loc[def_te, 0], rf_pred_loc[:, 1] - y_loc[def_te, 1]) * 1000.0

    # Model B: End-to-End PyTorch Multi-Task 1D-CNN
    # Normalize waveforms globally by training standard deviation
    wf_scale = float(np.std(scattered_bank[tr_idx])) + 1e-8
    X_cnn_tr = torch.from_numpy(scattered_bank[tr_idx] / wf_scale)
    X_cnn_te = torch.from_numpy(scattered_bank[te_idx] / wf_scale)
    y_cls_tr = torch.from_numpy(y_cls[tr_idx]).long()
    y_loc_tr = torch.from_numpy(y_loc[tr_idx]).float()

    loader = DataLoader(TensorDataset(X_cnn_tr, y_cls_tr, y_loc_tr), batch_size=24, shuffle=True)
    model = MultiSensorWaveCNN(in_channels=len(sensors), n_classes=len(DEFECT_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55)
    ce_loss = nn.CrossEntropyLoss()

    train_losses: list[float] = []
    model.train()
    for _epoch in range(55):
        ep_loss = 0.0
        for bx, by_c, by_l in loader:
            opt.zero_grad()
            logits, loc_pred = model(bx)
            loss_c = ce_loss(logits, by_c)
            # Only supervise localization loss on actual defects (cls > 0)
            def_mask = by_c > 0
            if def_mask.any():
                loss_l = nn.functional.mse_loss(loc_pred[def_mask], by_l[def_mask])
            else:
                loss_l = 0.0 * loss_c
            loss = loss_c + 25.0 * loss_l
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        scheduler.step()
        train_losses.append(ep_loss / len(tr_idx))

    model.eval()
    with torch.no_grad():
        te_logits, te_loc_pred = model(X_cnn_te)
        cnn_pred_cls = te_logits.argmax(dim=1).numpy()
        cnn_pred_loc_all = te_loc_pred.numpy()

    cnn_acc = float(accuracy_score(y_cls[te_idx], cnn_pred_cls))
    cnn_f1 = float(f1_score(y_cls[te_idx], cnn_pred_cls, average="macro"))
    def_te_mask = y_cls[te_idx] > 0
    cnn_pred_loc_def = cnn_pred_loc_all[def_te_mask]
    cnn_true_loc_def = y_loc[te_idx][def_te_mask]
    cnn_loc_err_mm = np.hypot(
        cnn_pred_loc_def[:, 0] - cnn_true_loc_def[:, 0],
        cnn_pred_loc_def[:, 1] - cnn_true_loc_def[:, 1],
    ) * 1000.0
    cnn_rad_mae_mm = float(np.mean(np.abs(cnn_pred_loc_def[:, 2] - cnn_true_loc_def[:, 2])) * 1000.0)

    cm_cnn = confusion_matrix(y_cls[te_idx], cnn_pred_cls)
    cm_rf = confusion_matrix(y_cls[te_idx], rf_pred_cls)
    report_dict = classification_report(
        y_cls[te_idx], cnn_pred_cls, target_names=DEFECT_CLASSES, output_dict=True, zero_division=0
    )

    summary_df = pd.DataFrame(
        [
            {
                "model": "Physics Features + RandomForest",
                "classification_accuracy": rf_acc,
                "macro_f1": rf_f1,
                "mean_loc_error_mm": float(np.mean(rf_loc_err_mm)),
                "median_loc_error_mm": float(np.median(rf_loc_err_mm)),
            },
            {
                "model": "End-to-End 1D-CNN (PyTorch)",
                "classification_accuracy": cnn_acc,
                "macro_f1": cnn_f1,
                "mean_loc_error_mm": float(np.mean(cnn_loc_err_mm)),
                "median_loc_error_mm": float(np.median(cnn_loc_err_mm)),
            },
        ]
    )

    return {
        "summary_df": summary_df,
        "classification_report_df": pd.DataFrame(report_dict).T,
        "confusion_matrix_cnn": cm_cnn,
        "confusion_matrix_rf": cm_rf,
        "classes": DEFECT_CLASSES,
        "cnn_true_loc_def": cnn_true_loc_def,
        "cnn_pred_loc_def": cnn_pred_loc_def,
        "cnn_loc_err_mm": cnn_loc_err_mm,
        "cnn_rad_mae_mm": cnn_rad_mae_mm,
        "rf_loc_err_mm": rf_loc_err_mm,
        "train_losses": train_losses,
        "example_cases": example_cases,
        "x": solver_ref.x,
        "y": solver_ref.y,
        "t": res_base.t,
        "sensors": np.asarray(sensors),
        "emitter": emitter,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
    }
