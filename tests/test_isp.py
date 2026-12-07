"""Integration tests for Intelligent Signal Processing modules."""

from __future__ import annotations

import numpy as np

from wave_isp.physics.media import create_homogeneous_medium
from wave_isp.physics.solver_2d import WaveSolver2D
from wave_isp.physics.sources import ricker_wavelet
from wave_isp.signal_processing.beamforming import (
    make_l_shaped_array,
    srp_phat_localize,
    time_reversal_fdtd_localize,
)
from wave_isp.signal_processing.features import add_awgn, gcc_phat_tdoa
from wave_isp.signal_processing.reservoir import run_narma10_wave_benchmark


def test_gcc_phat_tdoa_accuracy() -> None:
    dt = 1e-5
    t = np.arange(500) * dt
    s1 = ricker_wavelet(t, f0=4000.0, t0=1.2e-3)
    delay = 3.5e-4
    s2 = ricker_wavelet(t, f0=4000.0, t0=1.2e-3 + delay)
    tau, peak, _, _ = gcc_phat_tdoa(s2, s1, dt=dt, max_tau=1e-3, interp=4)
    assert abs(tau - delay) < 1.5 * dt
    assert peak > 0.7


def test_awgn_snr_calibration() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 2000)
    sig = np.sin(2.0 * np.pi * 15.0 * t)
    noisy = add_awgn(sig, snr_db=10.0, rng=rng)
    emp_snr = 10.0 * np.log10(np.mean(sig ** 2) / np.mean((noisy - sig) ** 2))
    assert abs(emp_snr - 10.0) < 0.6


def test_homogeneous_srp_and_trm_localization() -> None:
    nx, ny = 75, 75
    c0 = 1500.0
    sensors = make_l_shaped_array(1.0, 1.0, n_top=7, n_left=7)
    solver = WaveSolver2D(1.0, 1.0, nx, ny, c=create_homogeneous_medium(nx, ny, c0), boundary="sponge", sponge_width=10)
    dt = solver.max_dt(safety=0.8)
    nt = int(np.floor(1.05e-3 / dt)) + 1
    src = (0.52, 0.44)
    res = solver.run(nt=nt, dt=dt, point_sources=[(src[0], src[1], lambda t: ricker_wavelet(t, 5500.0, 2e-4))],
                     receivers=sensors, record_energy=False)

    est_srp, _ = srp_phat_localize(res.receiver_signals, np.asarray(sensors), dt, c0, solver.x, solver.y)
    est_trm, _, _ = time_reversal_fdtd_localize(res.receiver_signals, sensors, solver, dt)

    assert np.hypot(est_srp[0] - src[0], est_srp[1] - src[1]) < 0.03
    assert np.hypot(est_trm[0] - src[0], est_trm[1] - src[1]) < 0.03


def test_wave_narma10_beats_memoryless_baseline() -> None:
    res = run_narma10_wave_benchmark(seq_len=320, warmup=60, train_len=160, steps_per_symbol=5, seed=11)
    assert res["nrmse_wave_reservoir"] < res["nrmse_direct_memoryless"]
