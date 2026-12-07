# Explicit Finite Difference Simulation of Wave Propagation for Intelligent Signal Processing

**Total pipeline runtime:** 72.41 s

## 1. Numerical Verification & Stability
- **1D Convergence Order (Order-2 / Order-4):** 1.999 / 3.995
- **2D Convergence Order (Order-2 / Order-4):** 1.991 / 3.948
- **Heterogeneous Closed-Cavity Symplectic Energy Drift:** 1.249e-15
- **Heterogeneous Discrete Green's Reciprocity Error:** 1.574e-15

### Absorbing Boundary Reflection Attenuation
| boundary | reflection_energy_ratio | reflection_attenuation_db | residual_domain_energy_ratio |
| --- | --- | --- | --- |
| dirichlet | 1.051 | -0.2174 | 0.9574 |
| mur1 | 0.0002649 | 35.77 | 0.0004251 |
| mur2 | 1.689e-05 | 47.72 | 7.682e-06 |
| sponge | 2.617e-05 | 45.82 | 1.056e-05 |

## 2. Experiment 1: Phased-Array Beamforming, Time-Reversal Mirror & ML
- **Showcase Heterogeneous Source (10 dB SNR):** SRP-PHAT error = 114.02 mm vs FDTD Time-Reversal error = 10.00 mm
- **ML Heterog. Array Localization (n_test=45):** RF Mean Error = 35.14 mm, MLP Mean Error = 38.90 mm, Source Waveform Accuracy = 68.9%

| medium | snr_db | srp_error_mm_mean | srp_error_mm_median | trm_error_mm_mean | trm_error_mm_median |
| --- | --- | --- | --- | --- | --- |
| Homogeneous | Clean | 3.988 | 4.189 | 21.58 | 14.4 |
| Homogeneous | 10 dB | 4.754 | 4.293 | 25.58 | 16.13 |
| Homogeneous | 3 dB | 7.725 | 5.225 | 27.15 | 10.75 |
| Heterogeneous | Clean | 64.91 | 52.89 | 33.18 | 16.26 |
| Heterogeneous | 10 dB | 66 | 62.38 | 31.82 | 17.65 |
| Heterogeneous | 3 dB | 80.45 | 52.61 | 29.91 | 13.06 |

## 3. Experiment 2: Physical Wave-Reservoir Computing
| snr_db | model | accuracy |
| --- | --- | --- |
| Clean | Raw Signal + Linear | 0.4306 |
| Clean | Raw Intensity + Linear | 0.4722 |
| Clean | Discrete ESN (24 nodes) | 1 |
| Clean | Wave-FDTD (Linear u) | 0.9722 |
| Clean | Wave-FDTD (Intensity u^2) | 0.9583 |
| 25 dB | Raw Signal + Linear | 0.4167 |
| 25 dB | Raw Intensity + Linear | 0.4722 |
| 25 dB | Discrete ESN (24 nodes) | 1 |
| 25 dB | Wave-FDTD (Linear u) | 0.875 |
| 25 dB | Wave-FDTD (Intensity u^2) | 0.8889 |
| 15 dB | Raw Signal + Linear | 0.4306 |
| 15 dB | Raw Intensity + Linear | 0.4306 |
| 15 dB | Discrete ESN (24 nodes) | 1 |
| 15 dB | Wave-FDTD (Linear u) | 0.8194 |
| 15 dB | Wave-FDTD (Intensity u^2) | 0.8889 |
| 8 dB | Raw Signal + Linear | 0.4306 |
| 8 dB | Raw Intensity + Linear | 0.4167 |
| 8 dB | Discrete ESN (24 nodes) | 0.9861 |
| 8 dB | Wave-FDTD (Linear u) | 0.7778 |
| 8 dB | Wave-FDTD (Intensity u^2) | 0.8611 |

### NARMA-10 Nonlinear Benchmark (NRMSE, lower is better)
- Memoryless Direct (x, x^2): 1.2881
- Discrete ESN (24 nodes): 0.7091
- Wave-FDTD Reservoir (24 probes): 0.9099

## 4. Experiment 3: Active Ultrasonic NDT Defect Inversion (15 dB SNR)
| model | classification_accuracy | macro_f1 | mean_loc_error_mm | median_loc_error_mm |
| --- | --- | --- | --- | --- |
| Physics Features + RandomForest | 0.8261 | 0.8254 | 43.83 | 39.13 |
| End-to-End 1D-CNN (PyTorch) | 0.9565 | 0.9555 | 30.9 | 28.3 |
- **1D-CNN Defect Radius MAE:** 11.53 mm

### 1D-CNN Per-Class Classification Report
| index | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| no_defect | 1 | 1 | 1 | 14 |
| circular_void | 0.9231 | 0.9231 | 0.9231 | 13 |
| high_speed_inclusion | 1 | 1 | 1 | 14 |
| horizontal_crack | 0.9333 | 1 | 0.9655 | 14 |
| dual_scatterers | 0.9231 | 0.8571 | 0.8889 | 14 |
| accuracy | 0.9565 | 0.9565 | 0.9565 | 0.9565 |
| macro avg | 0.9559 | 0.956 | 0.9555 | 69 |
| weighted avg | 0.9564 | 0.9565 | 0.956 | 69 |