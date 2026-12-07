"""Master runner for FDTD verification, wave-ISP experiments, metrics, and figures."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Allow running directly without `pip install -e .`
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from wave_isp.signal_processing.beamforming import run_localization_and_trm_experiment
from wave_isp.signal_processing.ndt_inversion import run_ndt_defect_experiment
from wave_isp.signal_processing.reservoir import (
    run_narma10_wave_benchmark,
    run_waveform_reservoir_experiment,
)
from wave_isp.validation.verification import run_full_verification_suite
from wave_isp.visualization.plots import (
    plot_localization_and_trm,
    plot_ndt_results,
    plot_reservoir_results,
    plot_verification_suite,
    plot_wave_physics_showcase,
)


def _df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    """Dependency-free Markdown table formatter for pandas DataFrames."""
    d = df.reset_index() if include_index else df.copy()
    cols = [str(c) for c in d.columns]
    rows = []
    for _, row in d.iterrows():
        formatted = []
        for val in row:
            if isinstance(val, float):
                formatted.append(f"{val:.4g}")
            else:
                formatted.append(str(val))
        rows.append(formatted)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([header, sep] + body)


def main() -> None:
    t_start = time.perf_counter()
    out_dir = ROOT / "outputs"
    metrics_dir = out_dir / "metrics"
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    for d in (metrics_dir, figures_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/5] Running numerical verification & convergence suite...")
    verif = run_full_verification_suite()
    verif["convergence_1d"].to_csv(metrics_dir / "verification_convergence_1d.csv", index=False)
    verif["convergence_2d"].to_csv(metrics_dir / "verification_convergence_2d.csv", index=False)
    verif["cfl_stability"].to_csv(metrics_dir / "verification_cfl_stability.csv", index=False)
    abc_summary = verif["absorbing_boundaries"][
        ["boundary", "reflection_energy_ratio", "reflection_attenuation_db", "residual_domain_energy_ratio"]
    ]
    abc_summary.to_csv(metrics_dir / "verification_absorbing_boundaries.csv", index=False)
    verif["dispersion"].to_csv(metrics_dir / "verification_dispersion_curves.csv", index=False)

    print("[2/5] Plotting numerical verification and wave physics showcase...")
    plot_verification_suite(verif, figures_dir / "fig1_verification_convergence_cfl.png")
    plot_wave_physics_showcase(figures_dir / "fig2_wave_physics_showcase.png")

    print("[3/5] Running Experiment 1: Phased-Array SRP-PHAT vs FDTD Time-Reversal Mirror & ML...")
    loc_res = run_localization_and_trm_experiment(seed=42)
    loc_res["benchmark_df"].to_csv(metrics_dir / "exp1_localization_benchmark.csv", index=False)
    loc_grouped = (
        loc_res["benchmark_df"]
        .groupby(["medium", "snr_db"], sort=False)[["srp_error_mm", "trm_error_mm"]]
        .agg(["mean", "median"])
        .reset_index()
    )
    loc_grouped.columns = ["_".join([c for c in col if c]).strip("_") for col in loc_grouped.columns]
    loc_grouped.to_csv(metrics_dir / "exp1_localization_summary.csv", index=False)
    plot_localization_and_trm(loc_res, figures_dir / "fig3_localization_trm_vs_srp.png")

    print("[4/5] Running Experiment 2: Physical Wave-Reservoir Computing (Waveforms + NARMA-10)...")
    res_wf = run_waveform_reservoir_experiment(n_per_class=30, seed=42)
    res_narma = run_narma10_wave_benchmark(seq_len=550, warmup=80, train_len=300, steps_per_symbol=6, seed=123)
    res_wf["results_df"].to_csv(metrics_dir / "exp2_waveform_reservoir_results.csv", index=False)
    pd.DataFrame(
        [
            {"model": "Memoryless Direct (x, x^2)", "nrmse": res_narma["nrmse_direct_memoryless"]},
            {"model": "Discrete ESN (24 nodes)", "nrmse": res_narma["nrmse_discrete_esn"]},
            {"model": "Wave-FDTD Reservoir (24 probes)", "nrmse": res_narma["nrmse_wave_reservoir"]},
        ]
    ).to_csv(metrics_dir / "exp2_narma10_results.csv", index=False)
    plot_reservoir_results(res_wf, res_narma, figures_dir / "fig4_wave_reservoir_computing.png")

    print("[5/5] Running Experiment 3: Active Ultrasonic NDT Defect Inversion (FDTD + 1D-CNN)...")
    ndt_res = run_ndt_defect_experiment(n_per_class=55, snr_db=15.0, seed=42)
    ndt_res["summary_df"].to_csv(metrics_dir / "exp3_ndt_model_comparison.csv", index=False)
    ndt_res["classification_report_df"].to_csv(metrics_dir / "exp3_ndt_cnn_classification_report.csv")
    plot_ndt_results(ndt_res, figures_dir / "fig5_ndt_defect_inversion.png")

    elapsed = time.perf_counter() - t_start

    # Save master JSON summary
    summary = {
        "runtime_seconds": round(elapsed, 2),
        "verification": {
            "energy_conservation_max_rel_drift": verif["energy_conservation"]["max_relative_energy_drift"],
            "reciprocity_rel_l2_error": verif["reciprocity"]["relative_l2_reciprocity_error"],
            "absorbing_boundaries": abc_summary.to_dict(orient="records"),
            "convergence_1d_order2_final_rate": float(
                verif["convergence_1d"][verif["convergence_1d"]["spatial_order"] == 2]["empirical_order"].iloc[-1]
            ),
            "convergence_1d_order4_final_rate": float(
                verif["convergence_1d"][verif["convergence_1d"]["spatial_order"] == 4]["empirical_order"].iloc[-1]
            ),
            "convergence_2d_order2_final_rate": float(
                verif["convergence_2d"][verif["convergence_2d"]["spatial_order"] == 2]["empirical_order"].iloc[-1]
            ),
            "convergence_2d_order4_final_rate": float(
                verif["convergence_2d"][verif["convergence_2d"]["spatial_order"] == 4]["empirical_order"].iloc[-1]
            ),
        },
        "experiment_1_localization_trm": {
            "showcase_srp_hom_err_mm": loc_res["showcase"]["srp_hom_err_mm"],
            "showcase_trm_hom_err_mm": loc_res["showcase"]["trm_hom_err_mm"],
            "showcase_srp_het_err_mm": loc_res["showcase"]["srp_het_err_mm"],
            "showcase_trm_het_err_mm": loc_res["showcase"]["trm_het_err_mm"],
            "benchmark_summary": loc_grouped.to_dict(orient="records"),
            "ml_rf_mean_error_mm": loc_res["ml_summary"]["rf_mean_error_mm"],
            "ml_rf_median_error_mm": loc_res["ml_summary"]["rf_median_error_mm"],
            "ml_mlp_mean_error_mm": loc_res["ml_summary"]["mlp_mean_error_mm"],
            "ml_waveform_classification_accuracy": loc_res["ml_summary"]["waveform_classification_accuracy"],
        },
        "experiment_2_wave_reservoir": {
            "waveform_results": res_wf["results_df"].to_dict(orient="records"),
            "narma10_nrmse_direct": res_narma["nrmse_direct_memoryless"],
            "narma10_nrmse_esn": res_narma["nrmse_discrete_esn"],
            "narma10_nrmse_wave": res_narma["nrmse_wave_reservoir"],
        },
        "experiment_3_ndt_inversion": {
            "model_comparison": ndt_res["summary_df"].to_dict(orient="records"),
            "cnn_radius_mae_mm": ndt_res["cnn_rad_mae_mm"],
            "n_train": ndt_res["n_train"],
            "n_test": ndt_res["n_test"],
        },
    }
    with open(metrics_dir / "all_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write concise human-readable markdown report
    md_lines = [
        "# Explicit Finite Difference Simulation of Wave Propagation for Intelligent Signal Processing",
        "",
        f"**Total pipeline runtime:** {elapsed:.2f} s",
        "",
        "## 1. Numerical Verification & Stability",
        f"- **1D Convergence Order (Order-2 / Order-4):** {summary['verification']['convergence_1d_order2_final_rate']:.3f} / {summary['verification']['convergence_1d_order4_final_rate']:.3f}",
        f"- **2D Convergence Order (Order-2 / Order-4):** {summary['verification']['convergence_2d_order2_final_rate']:.3f} / {summary['verification']['convergence_2d_order4_final_rate']:.3f}",
        f"- **Heterogeneous Closed-Cavity Symplectic Energy Drift:** {summary['verification']['energy_conservation_max_rel_drift']:.3e}",
        f"- **Heterogeneous Discrete Green's Reciprocity Error:** {summary['verification']['reciprocity_rel_l2_error']:.3e}",
        "",
        "### Absorbing Boundary Reflection Attenuation",
        _df_to_markdown(abc_summary),
        "",
        "## 2. Experiment 1: Phased-Array Beamforming, Time-Reversal Mirror & ML",
        f"- **Showcase Heterogeneous Source (10 dB SNR):** SRP-PHAT error = {loc_res['showcase']['srp_het_err_mm']:.2f} mm vs FDTD Time-Reversal error = {loc_res['showcase']['trm_het_err_mm']:.2f} mm",
        f"- **ML Heterog. Array Localization (n_test={loc_res['ml_summary']['n_test']}):** RF Mean Error = {loc_res['ml_summary']['rf_mean_error_mm']:.2f} mm, MLP Mean Error = {loc_res['ml_summary']['mlp_mean_error_mm']:.2f} mm, Source Waveform Accuracy = {loc_res['ml_summary']['waveform_classification_accuracy']*100:.1f}%",
        "",
        _df_to_markdown(loc_grouped),
        "",
        "## 3. Experiment 2: Physical Wave-Reservoir Computing",
        _df_to_markdown(res_wf["results_df"]),
        "",
        "### NARMA-10 Nonlinear Benchmark (NRMSE, lower is better)",
        f"- Memoryless Direct (x, x^2): {res_narma['nrmse_direct_memoryless']:.4f}",
        f"- Discrete ESN (24 nodes): {res_narma['nrmse_discrete_esn']:.4f}",
        f"- Wave-FDTD Reservoir (24 probes): {res_narma['nrmse_wave_reservoir']:.4f}",
        "",
        "## 4. Experiment 3: Active Ultrasonic NDT Defect Inversion (15 dB SNR)",
        _df_to_markdown(ndt_res["summary_df"]),
        f"- **1D-CNN Defect Radius MAE:** {ndt_res['cnn_rad_mae_mm']:.2f} mm",
        "",
        "### 1D-CNN Per-Class Classification Report",
        _df_to_markdown(ndt_res["classification_report_df"], include_index=True),
    ]
    (reports_dir / "summary_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Done in {elapsed:.2f}s! All outputs saved under {out_dir}")


if __name__ == "__main__":
    main()
