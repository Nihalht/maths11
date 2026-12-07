"""Intelligent signal processing modules powered by explicit FDTD wave simulations."""

from .beamforming import run_localization_and_trm_experiment
from .features import (
    add_awgn,
    compute_hilbert_envelope,
    extract_multichannel_features,
    gcc_phat_tdoa,
    matched_filter,
)
from .ndt_inversion import MultiSensorWaveCNN, run_ndt_defect_experiment
from .reservoir import run_narma10_wave_benchmark, run_waveform_reservoir_experiment

__all__ = [
    "add_awgn",
    "compute_hilbert_envelope",
    "extract_multichannel_features",
    "gcc_phat_tdoa",
    "matched_filter",
    "run_localization_and_trm_experiment",
    "run_waveform_reservoir_experiment",
    "run_narma10_wave_benchmark",
    "MultiSensorWaveCNN",
    "run_ndt_defect_experiment",
]
