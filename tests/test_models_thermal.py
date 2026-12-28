"""Analytic tests of the first-order thermal model (software simulation)."""

from __future__ import annotations

import numpy as np
import pytest

from motor_twin.models.thermal import (
    ILLUSTRATIVE_PARAMS,
    ThermalParams,
    simulate_thermal,
    steady_state_temperature,
    thermal_derivative,
)

P = ILLUSTRATIVE_PARAMS
P_LOSS = 80.0  # W, illustrative


def test_tau_and_steady_state() -> None:
    assert P.tau == pytest.approx(1200.0)
    assert steady_state_temperature(P, P_LOSS) == pytest.approx(65.0)


def test_derivative_zero_at_steady_state() -> None:
    assert thermal_derivative(P, steady_state_temperature(P, P_LOSS), P_LOSS) == pytest.approx(0.0)


def test_simulated_steady_state() -> None:
    t = np.linspace(0.0, 12 * P.tau, 241)
    res = simulate_thermal(P, t, P_LOSS)
    assert res.temperature[-1] == pytest.approx(steady_state_temperature(P, P_LOSS), rel=1e-4)


def test_rise_at_tau_is_63_percent() -> None:
    res = simulate_thermal(P, np.array([0.0, P.tau]), P_LOSS)
    total = steady_state_temperature(P, P_LOSS) - P.t_amb
    fraction = (res.temperature[1] - P.t_amb) / total
    assert fraction == pytest.approx(1.0 - np.exp(-1.0), rel=1e-4)


def test_r_th_step_with_breakpoint_reaches_new_steady_state() -> None:
    t1 = 6 * P.tau

    def r_of_t(time: float) -> float:
        return P.r_th * (1.3 if time >= t1 else 1.0)

    t = np.linspace(0.0, 20 * P.tau, 401)
    res = simulate_thermal(P, t, P_LOSS, r_th=r_of_t, breakpoints=[t1])
    t_old = P.t_amb + P_LOSS * P.r_th
    t_new = P.t_amb + P_LOSS * P.r_th * 1.3
    assert res.temperature[t < t1][-1] == pytest.approx(t_old, rel=1e-2)
    assert res.temperature[-1] == pytest.approx(t_new, rel=1e-4)


def test_temp0_and_callable_power() -> None:
    t = np.linspace(0.0, 12 * P.tau, 100)
    res = simulate_thermal(P, t, lambda _t: 40.0, temp0=60.0)
    assert res.temperature[0] == pytest.approx(60.0)
    assert res.temperature[-1] == pytest.approx(steady_state_temperature(P, 40.0), rel=1e-4)


@pytest.mark.parametrize(
    ("c_th", "r_th", "t_amb"),
    [
        (0.0, 0.5, 25.0),
        (-1.0, 0.5, 25.0),
        (2400.0, 0.0, 25.0),
        (2400.0, -0.5, 25.0),
        (float("nan"), 0.5, 25.0),
        (float("inf"), 0.5, 25.0),
        (2400.0, 0.5, float("nan")),
    ],
)
def test_invalid_params_raise(c_th: float, r_th: float, t_amb: float) -> None:
    with pytest.raises(ValueError):
        ThermalParams(c_th=c_th, r_th=r_th, t_amb=t_amb)


@pytest.mark.parametrize("p_loss", [-1.0, float("nan"), float("inf")])
def test_invalid_steady_state_power_raises(p_loss: float) -> None:
    with pytest.raises(ValueError):
        steady_state_temperature(P, p_loss)


def test_invalid_simulation_inputs_raise() -> None:
    t = np.linspace(0.0, 100.0, 5)
    with pytest.raises(ValueError):
        simulate_thermal(P, np.array([0.0]), P_LOSS)  # 1-point t
    with pytest.raises(ValueError):
        simulate_thermal(P, np.array([0.0, 1.0, 1.0]), P_LOSS)  # not increasing
    with pytest.raises(ValueError):
        simulate_thermal(P, np.array([0.0, np.nan]), P_LOSS)
    with pytest.raises(ValueError):
        simulate_thermal(P, t, P_LOSS, temp0=float("nan"))
    with pytest.raises(ValueError):
        simulate_thermal(P, t, P_LOSS, r_th=lambda _t: -0.5)
    with pytest.raises(ValueError):
        simulate_thermal(P, t, P_LOSS, r_th=lambda _t: float("nan"))
