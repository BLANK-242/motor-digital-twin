"""Analytic tests of the 1-DOF unbalance model (software simulation)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from motor_twin.models.vibration import (
    ILLUSTRATIVE_PARAMS,
    RotorParams,
    VibrationResult,
    rotor_derivatives,
    simulate_unbalance,
    steady_state_amplitude,
)

P = ILLUSTRATIVE_PARAMS
T_TAIL = 2.0  # s; transient decays as exp(-zeta*w_n*t) ~ exp(-63) by then


def _simulate(fr: float, t_end: float = 3.0, dt: float = 1e-3) -> VibrationResult:
    return simulate_unbalance(P, np.arange(0.0, t_end, dt), fr)


def _fit_amplitude(t: NDArray[np.float64], y: NDArray[np.float64], fr: float) -> float:
    """Phase-independent amplitude: least-squares fit of a*cos + b*sin + c at fr."""
    tail = t > T_TAIL
    w = 2.0 * np.pi * fr
    design = np.column_stack([np.cos(w * t[tail]), np.sin(w * t[tail]), np.ones(int(tail.sum()))])
    coef, *_ = np.linalg.lstsq(design, y[tail], rcond=None)
    return float(np.hypot(coef[0], coef[1]))


@pytest.mark.parametrize("fr", [30.0, 50.0, 100.7, 150.0])
def test_simulated_amplitude_matches_formula(fr: float) -> None:
    res = _simulate(fr)
    x_fit = _fit_amplitude(res.t, res.displacement, fr)
    assert x_fit == pytest.approx(steady_state_amplitude(P, fr), rel=5e-3)


@pytest.mark.parametrize("fr", [50.0, 80.0, 100.7, 150.0])
def test_acceleration_array_amplitude_is_omega_squared_x(fr: float) -> None:
    res = _simulate(fr)
    a_fit = _fit_amplitude(res.t, res.acceleration, fr)
    omega = 2.0 * np.pi * fr
    assert a_fit == pytest.approx(omega**2 * steady_state_amplitude(P, fr), rel=5e-3)


def test_peak_near_resonance() -> None:
    zeta = P.zeta
    f_expected = P.f_n / np.sqrt(1.0 - 2.0 * zeta**2)
    freqs = np.linspace(0.5 * P.f_n, 1.5 * P.f_n, 20001)
    amps = np.array([steady_state_amplitude(P, f) for f in freqs])
    f_peak = float(freqs[np.argmax(amps)])
    assert f_peak == pytest.approx(f_expected, rel=1e-3)
    assert f_peak == pytest.approx(P.f_n, rel=0.02)
    res = _simulate(f_peak)
    x_res = _fit_amplitude(res.t, res.displacement, f_peak)
    assert x_res > 2.0 * steady_state_amplitude(P, 0.5 * P.f_n)
    assert x_res > 2.0 * steady_state_amplitude(P, 2.0 * P.f_n)


def test_rotor_derivatives_vectorised_matches_scalar() -> None:
    x = np.array([1e-5, -2e-5])
    v = np.array([0.01, 0.02])
    t = np.array([0.0, 0.003])
    _, a_vec = rotor_derivatives(P, x, v, t, 50.0)
    a_arr = np.asarray(a_vec)
    for n in range(2):
        _, a_s = rotor_derivatives(P, float(x[n]), float(v[n]), float(t[n]), 50.0)
        assert a_arr[n] == pytest.approx(float(a_s))


def test_natural_frequency_and_damping() -> None:
    p = RotorParams(m=1.0, c=2.0, k=(2 * np.pi * 10.0) ** 2, m_u=0.0, e=0.0)
    assert p.f_n == pytest.approx(10.0)
    assert p.zeta == pytest.approx(2.0 / (2.0 * 2 * np.pi * 10.0))


@pytest.mark.parametrize("field", ["m", "c", "k"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_params_raise(field: str, bad: float) -> None:
    values = {"m": 10.0, "c": 600.0, "k": 4e6, "m_u": 0.01, "e": 0.05}
    values[field] = bad
    with pytest.raises(ValueError):
        RotorParams(**values)


@pytest.mark.parametrize("field", ["m_u", "e"])
@pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf")])
def test_invalid_unbalance_raises(field: str, bad: float) -> None:
    values = {"m": 10.0, "c": 600.0, "k": 4e6, "m_u": 0.01, "e": 0.05}
    values[field] = bad
    with pytest.raises(ValueError):
        RotorParams(**values)


def test_zero_unbalance_allowed() -> None:
    p = RotorParams(m=10.0, c=600.0, k=4e6, m_u=0.0, e=0.0)
    assert steady_state_amplitude(p, 50.0) == 0.0


def test_invalid_simulation_inputs_raise() -> None:
    with pytest.raises(ValueError):
        simulate_unbalance(P, np.array([0.0]), 50.0)  # 1-point t
    with pytest.raises(ValueError):
        simulate_unbalance(P, np.array([0.0, 0.0, 1.0]), 50.0)
    with pytest.raises(ValueError):
        simulate_unbalance(P, np.array([0.0, 1.0]), 0.0)
    with pytest.raises(ValueError):
        simulate_unbalance(P, np.array([0.0, 1.0]), 50.0, x0=(0.0, float("inf")))
