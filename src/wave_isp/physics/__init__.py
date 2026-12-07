"""Wave physics solvers, source waveforms, and heterogeneous media builders."""

from .media import (
    create_defect_medium,
    create_homogeneous_medium,
    create_layered_medium,
    create_lens_medium,
    create_reservoir_medium,
    create_scatterer_medium,
)
from .solver_1d import WaveSolver1D, SimulationResult1D
from .solver_2d import WaveSolver2D, SimulationResult2D
from .sources import (
    continuous_sine,
    gabor_tone_burst,
    gaussian_derivative,
    gaussian_pulse,
    linear_chirp,
    ricker_wavelet,
    waveform_signal,
)

__all__ = [
    "WaveSolver1D",
    "SimulationResult1D",
    "WaveSolver2D",
    "SimulationResult2D",
    "ricker_wavelet",
    "gaussian_pulse",
    "gaussian_derivative",
    "gabor_tone_burst",
    "linear_chirp",
    "continuous_sine",
    "waveform_signal",
    "create_homogeneous_medium",
    "create_layered_medium",
    "create_lens_medium",
    "create_scatterer_medium",
    "create_reservoir_medium",
    "create_defect_medium",
]
