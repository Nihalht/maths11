# Explicit Finite Difference Simulation of Wave Propagation for Intelligent Signal Processing

A complete scientific computing and intelligent signal processing suite built around explicit Finite-Difference Time-Domain (FDTD) leapfrog simulation of the 1D and 2D scalar/acoustic wave equations in heterogeneous media.

## Governing PDE & Numerical Scheme

We solve the damped heterogeneous scalar wave equation in self-adjoint form:
$$\frac{\partial^2 u}{\partial t^2} + \gamma(\mathbf{x}) \frac{\partial u}{\partial t} = c^2(\mathbf{x}) \left( \nabla^2 u + s(\mathbf{x}, t) \right)$$

- **Time Integration:** Explicit 2nd-order central-difference leapfrog scheme with 2nd-order Taylor startup step.
- **Spatial Discretization:** Configurable 2nd-order ($O(h^2)$) and 4th-order ($O(h^4)$) finite-difference Laplacian stencils.
- **Boundary Conditions:** Dirichlet ($u=0$), 2nd-order ghost-cell Neumann ($\partial_n u=0$), 1st-order Mur ABC, **2nd-order Mur ABC with diagonal corner radiation**, and tapered **sponge + Mur-2** absorbing layers.
- **Stability (von Neumann CFL):**
  - 1D Order-2: $r = c_{\max}\Delta t / h \le 1.000$ | Order-4: $r \le \sqrt{3}/2 \approx 0.866$
  - 2D Order-2: $r \le 1/\sqrt{2} \approx 0.707$ | Order-4: $r \le \sqrt{3/8} \approx 0.612$

## Project Structure

```text
├── pyproject.toml
├── requirements.txt
├── scripts/
│   └── run_all.py                    # Runs full verification, 3 ISP experiments, saves CSV/JSON/PNG/MD
├── src/wave_isp/
│   ├── physics/
│   │   ├── solver_1d.py              # Explicit 1D FDTD solver (2nd/4th order, Mur-1, sponge, energy)
│   │   ├── solver_2d.py              # Explicit 2D FDTD solver (2nd/4th order, Mur-1/2, sponge, reciprocity)
│   │   ├── sources.py                # Ricker, Gaussian, Gabor tone burst, chirp, multi-tone waveforms
│   │   └── media.py                  # Layered, acoustic lens, scatterer, reservoir, and NDT defect media
│   ├── validation/
│   │   └── verification.py           # Convergence rates, CFL sweep, symplectic energy, ABC attenuation, dispersion
│   ├── signal_processing/
│   │   ├── features.py               # AWGN, Hilbert envelope, matched filter, GCC-PHAT TDOA, array features
│   │   ├── beamforming.py            # Exp 1: SRP-PHAT vs FDTD Time-Reversal Mirror vs ML localization
│   │   ├── reservoir.py              # Exp 2: Physical wave-equation reservoir computing & NARMA-10
│   │   └── ndt_inversion.py          # Exp 3: Active ultrasonic NDT defect classification & localization (1D-CNN)
│   └── visualization/
│       └── plots.py                  # Publication-grade figures
├── tests/
│   ├── test_solvers.py               # Solver physics, convergence, CFL, conservation, reciprocity, ABC tests
│   └── test_isp.py                   # GCC-PHAT, beamforming, TRM, and reservoir tests
└── outputs/
    ├── figures/                      # High-DPI PNG figures (fig1..fig5)
    ├── metrics/                      # CSV tables + all_results_summary.json
    └── reports/summary_report.md     # Auto-generated quantitative summary report
```

## Quick Start

```bash
# Run automated unit and numerical verification tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v

# Run full verification + all 3 intelligent signal processing experiments
python3 scripts/run_all.py
```

## Key Modules & Experiments

1. **Numerical Verification (`src/wave_isp/validation/verification.py`):**
   - 1D/2D grid convergence against exact analytical standing-wave eigenmodes ($O(h^2)$ and $O(h^4)$).
   - Empirical verification of von Neumann CFL boundaries in 1D and 2D.
   - Symplectic discrete energy conservation & heterogeneous Green's function reciprocity ($< 10^{-14}$).
   - Absorbing boundary reflection benchmark (Dirichlet vs Mur-1 vs Mur-2 vs Sponge+Mur-2).
   - 2D numerical dispersion & anisotropy curves.
2. **Experiment 1 — Array Localization & Time-Reversal Mirror (`beamforming.py`):**
   - Compares homogeneous **SRP-PHAT** beamforming against illumination-compensated **Explicit FDTD Time-Reversal Mirror** and **ML multi-sensor regressors (RandomForest & MLP)** in homogeneous and multi-scatterer media across Clean, 10 dB, and 3 dB SNR.
3. **Experiment 2 — Wave-Physics Reservoir Computing (`reservoir.py`):**
   - Uses a heterogeneous 2D wave chamber as a physical dynamical reservoir for phase-invariant 8-class waveform classification across Clean, 25 dB, 15 dB, and 8 dB SNR, plus nonlinear 10-step memory modeling (**NARMA-10**).
4. **Experiment 3 — Active Ultrasonic NDT Defect Inversion (`ndt_inversion.py`):**
   - Simulates active pulse-echo array inspections across 5 defect classes (`no_defect`, `circular_void`, `high_speed_inclusion`, `horizontal_crack`, `dual_scatterers`) at 15 dB SNR and compares a physics-feature RandomForest against a multi-task PyTorch **1D-CNN**.
