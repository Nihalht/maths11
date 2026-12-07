"""Numerical verification, convergence, stability, and dispersion analysis."""

from .verification import (
    compute_numerical_dispersion_curves,
    run_absorbing_boundary_benchmark,
    run_cfl_stability_sweep,
    run_convergence_1d,
    run_convergence_2d,
    run_energy_conservation_test,
    run_full_verification_suite,
    run_reciprocity_test,
)

__all__ = [
    "run_convergence_1d",
    "run_convergence_2d",
    "run_cfl_stability_sweep",
    "run_energy_conservation_test",
    "run_absorbing_boundary_benchmark",
    "run_reciprocity_test",
    "compute_numerical_dispersion_curves",
    "run_full_verification_suite",
]
