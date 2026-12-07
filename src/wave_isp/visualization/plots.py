"""Publication-grade Matplotlib visualizations for all wave simulations and ISP benchmarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_isp.physics.media import create_layered_medium, create_lens_medium
from wave_isp.physics.solver_1d import WaveSolver1D
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import ricker_wavelet


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_verification_suite(verif: dict, out_path: str | Path) -> Path:
    """Create 2x2 summary figure for convergence, CFL stability, ABC attenuation, and dispersion."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=180)
    conv1d: pd.DataFrame = verif["convergence_1d"]
    conv2d: pd.DataFrame = verif["convergence_2d"]
    cfl_df: pd.DataFrame = verif["cfl_stability"]
    abc_df: pd.DataFrame = verif["absorbing_boundaries"]
    disp_df: pd.DataFrame = verif["dispersion"]

    # (a) Grid convergence
    ax = axes[0, 0]
    for df, dim, ls in ((conv1d, "1D", "-"), (conv2d, "2D", "--")):
        for order, mk, col in ((2, "o", "#1f77b4"), (4, "s", "#d62728")):
            sub = df[df["spatial_order"] == order]
            ax.loglog(sub["dx"], sub["l2_error"], marker=mk, linestyle=ls, color=col, linewidth=1.8,
                      label=f"{dim} Order-{order}")
    # Reference O(h^2) and O(h^4) slopes
    dx_ref = conv1d[conv1d["spatial_order"] == 2]["dx"].to_numpy()
    ax.loglog(dx_ref, 0.25 * (dx_ref / dx_ref[0]) ** 2 * conv1d[conv1d["spatial_order"] == 2]["l2_error"].iloc[0],
              "k:", alpha=0.6, label=r"Ref $O(h^2)$")
    ax.loglog(dx_ref, 0.25 * (dx_ref / dx_ref[0]) ** 4 * conv1d[conv1d["spatial_order"] == 4]["l2_error"].iloc[0],
              "k-.", alpha=0.6, label=r"Ref $O(h^4)$")
    ax.set_xlabel("Grid spacing h")
    ax.set_ylabel(r"$L_2$ Error vs Analytical")
    ax.set_title("(a) Spatial & Temporal Convergence Verification")
    ax.invert_xaxis()
    ax.legend(ncol=2)

    # (b) CFL Stability Sweep
    ax = axes[0, 1]
    for dim, col, mk, lim in (
        ("1D", "#1f77b4", "o", 1.0),
        ("2D", "#ff7f0e", "s", 1.0 / np.sqrt(2.0)),
    ):
        sub = cfl_df[cfl_df["dimension"] == dim]
        ax.semilogy(sub["courant"], np.clip(sub["max_abs_u"], 1e-6, 1e5), marker=mk, color=col, linewidth=2,
                    label=f"{dim} Max |u|")
        ax.axvline(lim, color=col, linestyle="--", alpha=0.75, label=f"{dim} CFL Limit ({lim:.3f})")
    ax.set_xlabel("Courant Number r = c * dt / h")
    ax.set_ylabel("Peak Amplitude Max |u| (log scale)")
    ax.set_title("(b) Empirical Verification of von Neumann CFL Limits")
    ax.legend()

    # (c) Absorbing Boundary Comparison + Energy Drift inset note
    ax = axes[1, 0]
    for _, row in abc_df.iterrows():
        t_ms = row["t"] * 1000.0
        ax.plot(t_ms, row["error_signal"], linewidth=1.2, alpha=0.9,
                label=f"{row['boundary']} ({row['reflection_attenuation_db']:.1f} dB atten.)")
    e_drift = verif["energy_conservation"]["max_relative_energy_drift"]
    recip = verif["reciprocity"]["relative_l2_reciprocity_error"]
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Spurious Boundary Reflection Error")
    ax.set_title("(c) Absorbing Boundary Error vs Reference Infinite Domain")
    ax.legend(loc="upper left")
    ax.text(
        0.98, 0.04,
        f"Closed Energy Drift: {e_drift:.2e}\nReciprocity Rel Err: {recip:.2e}",
        transform=ax.transAxes, ha="right", va="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"),
        fontsize=8.5,
    )

    # (d) Numerical Dispersion Curves
    ax = axes[1, 1]
    for order, col in ((2, "#1f77b4"), (4, "#d62728")):
        for ang, ls in ((0.0, "-"), (45.0, "--")):
            sub = disp_df[(disp_df["spatial_order"] == order) & (disp_df["courant"] == 0.5) & (disp_df["angle_deg"] == ang)]
            ax.plot(sub["ppw"], sub["phase_speed_ratio"], color=col, linestyle=ls, linewidth=1.8,
                    label=f"Order-{order} (r=0.5, {int(ang)}°)")
    ax.axhline(1.0, color="k", linestyle=":", alpha=0.7)
    ax.set_xlabel("Points Per Wavelength (PPW)")
    ax.set_ylabel(r"Phase Speed Ratio $c_{num} / c_0$")
    ax.set_title("(d) Numerical Dispersion & Anisotropy (2nd vs 4th Order)")
    ax.set_ylim(0.86, 1.02)
    ax.legend()

    fig.suptitle("Explicit FDTD Wave Solver: Numerical Verification & Stability Analysis", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_wave_physics_showcase(out_path: str | Path) -> Path:
    """Create visual showcase of 1D spacetime propagation and 2D heterogeneous refraction/reflection."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1D interface propagation (c_left=1.0 -> c_right=1.8)
    nx1d = 241
    c1d = np.where(np.linspace(0, 1.0, nx1d) < 0.55, 1.0, 1.8)
    s1d = WaveSolver1D(length=1.0, nx=nx1d, c=c1d, boundary="sponge", spatial_order=2)
    res1d = s1d.run(
        t_end=0.9,
        cfl_safety=0.85,
        point_sources=[(0.25, lambda t: ricker_wavelet(t, f0=10.0, t0=0.14))],
        record_history=True,
    )

    # 2D refractive acoustic lens + layered bottom
    nx, ny = 141, 141
    c_lens = create_lens_medium(nx, ny, 1.0, 1.0, c0=1500.0, c_lens=850.0, center=(0.50, 0.52), radius=0.14)
    c_layer = create_layered_medium(nx, ny, 1.0, 1.0, c_top=1500.0, c_bottom=2350.0, interface_y=0.28, smooth_width=0.01)
    c2d = np.where(c_lens < 1490.0, c_lens, c_layer)
    s2d = WaveSolver2D(lx=1.0, ly=1.0, nx=nx, ny=ny, c=c2d, boundary="sponge", spatial_order=2, sponge_width=16)
    dt = s2d.max_dt(safety=0.82)
    nt = int(np.floor(8.5e-4 / dt)) + 1
    snaps = [int(0.22 * nt), int(0.45 * nt), int(0.75 * nt)]
    res2d = s2d.run(
        nt=nt,
        dt=dt,
        point_sources=[(0.50, 0.78, lambda t: ricker_wavelet(t, f0=6500.0, t0=1.7e-4))],
        snapshot_steps=snaps,
        record_energy=False,
    )

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), dpi=180)
    # 1D x-t diagram spanning top-left
    ax = axes[0, 0]
    vmax1 = float(np.percentile(np.abs(res1d.u_history), 99.5)) + 1e-12
    ax.imshow(
        res1d.u_history,
        extent=[0, 1.0, res1d.t[0], res1d.t[-1]],
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax1,
        vmax=vmax1,
    )
    ax.axvline(0.55, color="k", linestyle="--", linewidth=1.2, label="Interface (c=1.0 -> 1.8)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Time (s)")
    ax.set_title("1D FDTD: Transmission & Reflection at Interface")
    ax.legend(loc="upper left")

    # 2D velocity field
    ax = axes[0, 1]
    im_c = ax.imshow(c2d, extent=[0, 1, 0, 1], origin="lower", cmap="viridis")
    ax.plot(0.50, 0.78, "r*", markersize=10, label="Ricker Source")
    plt.colorbar(im_c, ax=ax, label="Wave Speed c (m/s)")
    ax.set_title("2D Heterogeneous Medium (Lens + Layer)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right")

    # 2D RMS Wavefield
    ax = axes[0, 2]
    im_r = ax.imshow(res2d.rms_field_map * 1e6, extent=[0, 1, 0, 1], origin="lower", cmap="inferno")
    plt.colorbar(im_r, ax=ax, label=r"RMS Amplitude ($\times 10^{-6}$)")
    ax.set_title("Time-Integrated RMS Wave Energy")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # Bottom row: 3 time snapshots
    vmax2 = max(float(np.percentile(np.abs(v), 99.5)) for v in res2d.snapshots.values()) + 1e-12
    for ax_i, st in zip(axes[1], snaps):
        im = ax_i.imshow(
            res2d.snapshots[st],
            extent=[0, 1, 0, 1],
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax2,
            vmax=vmax2,
        )
        # Overlay lens & layer contours
        ax_i.contour(s2d.X, s2d.Y, c2d, levels=[1200.0, 1900.0], colors=["k"], linewidths=0.8, linestyles="--", alpha=0.6)
        ax_i.set_title(f"Snapshot t = {res2d.t[st]*1000:.2f} ms")
        ax_i.set_xlabel("x (m)")
        ax_i.set_ylabel("y (m)")
    plt.colorbar(im, ax=axes[1, 2], label="Wave Field u(x,y)")

    fig.suptitle("Explicit Finite Difference Wave Propagation in Heterogeneous Media", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_localization_and_trm(loc_res: dict, out_path: str | Path) -> Path:
    """Visualize Experiment 1: SRP-PHAT vs Time-Reversal Mirror vs ML Localization."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sc = loc_res["showcase"]
    bdf: pd.DataFrame = loc_res["benchmark_df"]
    ml = loc_res["ml_summary"]
    sensors = sc["sensors"]
    sx_t, sy_t = sc["true_source"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.0), dpi=180)

    # (0,0) Heterogeneous medium + array + true source
    ax = axes[0, 0]
    im_c = ax.imshow(sc["c_het"], extent=[0, 1, 0, 1], origin="lower", cmap="viridis")
    ax.scatter(sensors[:, 0], sensors[:, 1], c="white", edgecolor="k", s=36, label="16-Sensor L-Array")
    ax.plot(sx_t, sy_t, "r*", markersize=13, label=f"True Source ({sx_t:.2f}, {sy_t:.2f})")
    plt.colorbar(im_c, ax=ax, label="c(x,y) m/s")
    ax.set_title("(a) Scattering Medium & Array")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=8)

    # (0,1) Noisy sensor waveforms (10 dB SNR)
    ax = axes[0, 1]
    t_ms = sc["t"] * 1000.0
    sigs = sc["fwd_het_signals"]
    scale = float(np.max(np.abs(sigs))) + 1e-12
    for ch in range(sigs.shape[0]):
        ax.plot(t_ms, sigs[ch] / scale * 0.45 + ch, color="#1f77b4", linewidth=0.8)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Sensor Channel Index")
    ax.set_title("(b) Recorded Array Waveforms (10 dB SNR)")

    # (0,2) SRP-PHAT map in heterogeneous medium (fails/biased due to multipath)
    ax = axes[0, 2]
    ax.imshow(sc["srp_het_map"], extent=[0, 1, 0, 1], origin="lower", cmap="magma")
    ax.contour(sc["x"], sc["y"], sc["c_het"], levels=[1200.0, 1900.0], colors=["cyan"], linewidths=0.7, alpha=0.55)
    ax.plot(sx_t, sy_t, "g*", markersize=12, label="True Source")
    ax.plot(sc["srp_het_est"][0], sc["srp_het_est"][1], "co", markersize=8, markeredgecolor="k",
            label=f"SRP-PHAT ({sc['srp_het_err_mm']:.1f} mm err)")
    ax.set_title("(c) Homogeneous SRP-PHAT Map (Heterog. Medium)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=8)

    # (1,0) Explicit FDTD Time-Reversal Mirror refocusing map
    ax = axes[1, 0]
    ax.imshow(sc["trm_het_map"], extent=[0, 1, 0, 1], origin="lower", cmap="hot")
    ax.contour(sc["x"], sc["y"], sc["c_het"], levels=[1200.0, 1900.0], colors=["cyan"], linewidths=0.7, alpha=0.55)
    ax.plot(sx_t, sy_t, "g*", markersize=12, label="True Source")
    ax.plot(sc["trm_het_est"][0], sc["trm_het_est"][1], "wo", markersize=8, markeredgecolor="k",
            label=f"FDTD-TRM ({sc['trm_het_err_mm']:.1f} mm err)")
    ax.set_title("(d) Explicit FDTD Time-Reversal Mirror Refocus")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=8)

    # (1,1) Benchmark bar chart across media & SNR
    ax = axes[1, 1]
    grouped = bdf.groupby(["medium", "snr_db"], sort=False)[["srp_error_mm", "trm_error_mm"]].mean().reset_index()
    labels_x = [f"{r['medium'][:3]}\n{r['snr_db']}" for _, r in grouped.iterrows()]
    x_pos = np.arange(len(labels_x))
    w = 0.36
    ax.bar(x_pos - w / 2, grouped["srp_error_mm"], width=w, color="#ff7f0e", label="SRP-PHAT (Homog. Assumed)")
    ax.bar(x_pos + w / 2, grouped["trm_error_mm"], width=w, color="#1f77b4", label="FDTD Time-Reversal Mirror")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_x, fontsize=8)
    ax.set_ylabel("Mean Localization Error (mm)")
    ax.set_title("(e) Localization Benchmark (20 Sources x 3 SNRs)")
    ax.legend()

    # (1,2) ML Multi-Sensor Regression Error Vector & Accuracy Summary
    ax = axes[1, 2]
    yt = ml["y_true_test"]
    yp = ml["y_pred_rf_test"]
    ax.scatter(yt[:, 0], yt[:, 1], c="#2ca02c", s=38, label="True Source")
    ax.scatter(yp[:, 0], yp[:, 1], c="#d62728", marker="x", s=38, label="ML RF Predicted")
    for k in range(len(yt)):
        ax.plot([yt[k, 0], yp[k, 0]], [yt[k, 1], yp[k, 1]], "k-", alpha=0.3, linewidth=0.8)
    ax.set_xlim(0.22, 0.80)
    ax.set_ylim(0.20, 0.76)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(f) ML Array Localization & Waveform Classifier")
    ax.text(
        0.03, 0.97,
        f"RF Mean Err: {ml['rf_mean_error_mm']:.1f} mm\nMLP Mean Err: {ml['mlp_mean_error_mm']:.1f} mm\nWaveform Clf Acc: {ml['waveform_classification_accuracy']*100:.1f}%",
        transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="gray"),
        fontsize=8.2,
    )
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Experiment 1: Phased-Array Beamforming, Time-Reversal FDTD & ML Localization", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_reservoir_results(res_wf: dict, res_narma: dict, out_path: str | Path) -> Path:
    """Visualize Experiment 2: Wave-Physics Reservoir Computing (Waveform Classification + NARMA-10)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    df_wf: pd.DataFrame = res_wf["results_df"]

    # (a) Wave reservoir medium & example wave interference snapshot
    ax = axes[0, 0]
    snap = res_wf["example_snapshots"]["chirp_up"]
    vmax = float(np.percentile(np.abs(snap), 99.5)) + 1e-12
    ax.imshow(snap, extent=[0, 1, 0, 1], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.contour(res_wf["x"], res_wf["y"], res_wf["c_reservoir"], levels=4, colors="k", linewidths=0.6, alpha=0.4)
    em = np.asarray(res_wf["emitters"])
    pr = np.asarray(res_wf["probes"])
    ax.scatter(em[:, 0], em[:, 1], c="lime", marker="^", s=70, edgecolor="k", label="3 Input Emitters")
    ax.scatter(pr[:, 0], pr[:, 1], c="gold", marker="o", s=28, edgecolor="k", label="24 Readout Probes")
    ax.set_title("(a) 2D Wave-Physics Reservoir Interference State (chirp_up)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=8)

    # (b) Classification accuracy vs SNR across models
    ax = axes[0, 1]
    snr_order = ["Clean", "25 dB", "15 dB", "8 dB"]
    for model_name, col, mk in (
        ("Raw Signal + Linear", "#7f7f7f", "v"),
        ("Raw Intensity + Linear", "#8c564b", "^"),
        ("Discrete ESN (24 nodes)", "#ff7f0e", "s"),
        ("Wave-FDTD (Linear u)", "#2ca02c", "d"),
        ("Wave-FDTD (Intensity u^2)", "#1f77b4", "o"),
    ):
        sub = df_wf[df_wf["model"] == model_name].set_index("snr_db").reindex(snr_order)
        ax.plot(snr_order, sub["accuracy"] * 100.0, marker=mk, color=col, linewidth=2.0, label=model_name)
    ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
    ax.set_ylabel("Test Classification Accuracy (%)")
    ax.set_title("(b) 8-Class Phase-Invariant Waveform Classification")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=8)

    # (c) Confusion Matrix for Wave-FDTD Intensity Readout (Clean)
    ax = axes[1, 0]
    cm = res_wf["confusion_matrix"]
    classes = res_wf["classes"]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"(c) Wave Reservoir Confusion Matrix (Acc = {res_wf['best_clean_accuracy']*100:.1f}%)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (d) NARMA-10 Nonlinear Dynamical Prediction
    ax = axes[1, 1]
    t_test = res_narma["t_test"][:80]
    ax.plot(t_test, res_narma["y_test"][:80], "k-", linewidth=2.0, label="True NARMA-10")
    ax.plot(t_test, res_narma["pred_direct"][:80], "--", color="#7f7f7f", linewidth=1.3,
            label=f"Memoryless Direct (NRMSE={res_narma['nrmse_direct_memoryless']:.3f})")
    ax.plot(t_test, res_narma["pred_esn"][:80], ":", color="#ff7f0e", linewidth=1.6,
            label=f"Discrete ESN (NRMSE={res_narma['nrmse_discrete_esn']:.3f})")
    ax.plot(t_test, res_narma["pred_wave"][:80], "-", color="#1f77b4", linewidth=1.6,
            label=f"Wave-FDTD Reservoir (NRMSE={res_narma['nrmse_wave_reservoir']:.3f})")
    ax.set_xlabel("Discrete Symbol Step k")
    ax.set_ylabel("NARMA-10 Output y[k]")
    ax.set_title("(d) Nonlinear 10-Step Memory Benchmark (NARMA-10)")
    ax.legend(fontsize=8)

    fig.suptitle("Experiment 2: Physical Wave-Equation Reservoir Computing", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ndt_results(ndt_res: dict, out_path: str | Path) -> Path:
    """Visualize Experiment 3: Active Ultrasonic NDT Defect Classification & Localization."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    classes = ndt_res["classes"]
    examples = ndt_res["example_cases"]
    sensors = ndt_res["sensors"]
    emitter = ndt_res["emitter"]
    t_ms = ndt_res["t"] * 1000.0

    fig = plt.figure(figsize=(15, 10.5), dpi=180)
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.15], hspace=0.38, wspace=0.32)

    # Row 1: Scattered snapshots overlaid on defect geometries
    for col_i, dtype in enumerate(classes):
        ax = fig.add_subplot(gs[0, col_i])
        case = examples[dtype]
        snap = case["snapshot"]
        vmax = float(np.percentile(np.abs(snap), 99.5)) + 1e-12
        ax.imshow(snap, extent=[0, 1, 0, 1], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.contour(ndt_res["x"], ndt_res["y"], case["c_field"], levels=[1100.0, 1900.0], colors=["lime"], linewidths=1.2)
        ax.scatter(sensors[:, 0], sensors[:, 1], c="white", edgecolor="k", s=16)
        ax.plot(emitter[0], emitter[1], "y*", markersize=8)
        ax.set_title(dtype.replace("_", " ").title(), fontsize=9.5)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        if col_i == 0:
            ax.set_ylabel("y (m)")

    # Row 2: Scattered B-scan sensor waveforms (15 dB SNR)
    bscan_max = max(float(np.max(np.abs(examples[d]["scattered_bscan"]))) for d in classes if d != "no_defect") + 1e-12
    for col_i, dtype in enumerate(classes):
        ax = fig.add_subplot(gs[1, col_i])
        bscan = examples[dtype]["scattered_bscan"]
        ax.imshow(
            bscan,
            extent=[t_ms[0], t_ms[-1], 0.5, 12.5],
            origin="lower",
            aspect="auto",
            cmap="seismic",
            vmin=-0.65 * bscan_max,
            vmax=0.65 * bscan_max,
        )
        ax.set_xlabel("Time (ms)", fontsize=8.5)
        if col_i == 0:
            ax.set_ylabel("Sensor Ch #")
        ax.set_title("Scattered B-Scan", fontsize=9)

    # Row 3: Left (cols 0:2) Training loss, Middle (cols 2:3.5 -> 2) Confusion Matrix, Right (cols 3.5:5) Localization
    ax_loss = fig.add_subplot(gs[2, 0:2])
    ax_loss.plot(np.arange(1, len(ndt_res["train_losses"]) + 1), ndt_res["train_losses"], "b-", linewidth=2)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Multi-Task Loss (CE + 25*MSE)")
    ax_loss.set_title("End-to-End 1D-CNN Training Convergence")

    ax_cm = fig.add_subplot(gs[2, 2:4])
    cm = ndt_res["confusion_matrix_cnn"]
    im = ax_cm.imshow(cm, cmap="Blues")
    short_cls = [c.replace("_", "\n") for c in classes]
    ax_cm.set_xticks(np.arange(len(classes)))
    ax_cm.set_yticks(np.arange(len(classes)))
    ax_cm.set_xticklabels(short_cls, fontsize=7.5)
    ax_cm.set_yticklabels(short_cls, fontsize=7.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8.5)
    cnn_acc = float(ndt_res["summary_df"].loc[1, "classification_accuracy"])
    ax_cm.set_title(f"1D-CNN Confusion Matrix (Test Acc = {cnn_acc*100:.1f}%)")

    ax_loc = fig.add_subplot(gs[2, 4])
    yt = ndt_res["cnn_true_loc_def"]
    yp = ndt_res["cnn_pred_loc_def"]
    ax_loc.scatter(yt[:, 0], yt[:, 1], c="#2ca02c", s=26, label="True")
    ax_loc.scatter(yp[:, 0], yp[:, 1], c="#d62728", marker="x", s=26, label="1D-CNN")
    for k in range(len(yt)):
        ax_loc.plot([yt[k, 0], yp[k, 0]], [yt[k, 1], yp[k, 1]], "k-", alpha=0.25, linewidth=0.7)
    ax_loc.set_xlim(0.22, 0.78)
    ax_loc.set_ylim(0.20, 0.70)
    ax_loc.set_xlabel("cx (m)")
    ax_loc.set_ylabel("cy (m)")
    cnn_err = float(ndt_res["summary_df"].loc[1, "mean_loc_error_mm"])
    ax_loc.set_title(f"Defect Loc (Mean {cnn_err:.1f} mm)")
    ax_loc.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Experiment 3: Active Ultrasonic NDT Defect Inversion via Explicit FDTD + 1D-CNN (15 dB SNR)", fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
