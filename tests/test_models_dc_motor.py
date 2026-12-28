"""Analytic tests of the DC motor model (software simulation)."""

from __future__ import annotations

import numpy as np
import pytest

from motor_twin.models.dc_motor import (
    ILLUSTRATIVE_PARAMS,
    DCMotorParams,
    dc_motor_derivatives,
    simulate_dc_motor,
    steady_state,
)

P = ILLUSTRATIVE_PARAMS
U = 12.0  # V, illustrative


def test_no_load_steady_state_formula() -> None:
    i_ss, w_ss = steady_state(P, U)
    assert w_ss == pytest.approx(P.k * U / (P.r * P.b + P.k**2), rel=1e-12)
    assert i_ss == pytest.approx(P.b * w_ss / P.k, rel=1e-12)


def test_derivatives_vanish_at_steady_state() -> None:
    i_ss, w_ss = steady_state(P, U, 0.3)
    di, dw = dc_motor_derivatives(P, i_ss, w_ss, U, 0.3)
    assert di == pytest.approx(0.0, abs=1e-9)
    assert dw == pytest.approx(0.0, abs=1e-9)


def test_simulated_no_load_steady_state() -> None:
    t = np.linspace(0.0, 30.0, 3001)
    res = simulate_dc_motor(P, t, U)
    i_ss, w_ss = steady_state(P, U)
    assert res.speed[-1] == pytest.approx(w_ss, rel=1e-6)
    assert res.current[-1] == pytest.approx(i_ss, rel=1e-6)


def test_simulated_loaded_steady_state() -> None:
    c_load = 0.3
    t = np.linspace(0.0, 30.0, 3001)
    res = simulate_dc_motor(P, t, U, load_torque=c_load)
    i_ss, w_ss = steady_state(P, U, c_load)
    assert w_ss == pytest.approx((P.k * U - P.r * c_load) / (P.r * P.b + P.k**2), rel=1e-12)
    assert P.k * i_ss == pytest.approx(P.b * w_ss + c_load, rel=1e-12)
    assert P.r * i_ss + P.k * w_ss == pytest.approx(U, rel=1e-12)
    assert res.speed[-1] == pytest.approx(w_ss, rel=1e-6)
    assert res.current[-1] == pytest.approx(i_ss, rel=1e-6)


def test_load_step_with_breakpoint_converges_to_new_steady_state() -> None:
    t_step, c_load = 30.0, 0.3

    def load(time: float) -> float:
        return c_load if time >= t_step else 0.0

    t = np.linspace(0.0, 70.0, 7001)
    res = simulate_dc_motor(P, t, U, load_torque=load, breakpoints=[t_step])
    before = t < t_step
    i0, w0 = steady_state(P, U)
    i1, w1 = steady_state(P, U, c_load)
    assert res.speed[before][-1] == pytest.approx(w0, rel=1e-6)
    assert res.current[before][-1] == pytest.approx(i0, rel=1e-4)
    assert res.current[-1] > res.current[before][-1]
    assert res.speed[-1] < res.speed[before][-1]
    assert res.speed[-1] == pytest.approx(w1, rel=1e-6)
    assert res.current[-1] == pytest.approx(i1, rel=1e-6)


@pytest.mark.parametrize("field", ["r", "l", "k", "j"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_params_raise(field: str, bad: float) -> None:
    values = {"r": 1.0, "l": 0.005, "k": 0.1, "j": 0.01, "b": 1e-3}
    values[field] = bad
    with pytest.raises(ValueError):
        DCMotorParams(**values)


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf")])
def test_invalid_friction_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        DCMotorParams(r=1.0, l=0.005, k=0.1, j=0.01, b=bad)


def test_zero_friction_allowed() -> None:
    assert DCMotorParams(r=1.0, l=0.005, k=0.1, j=0.01, b=0.0).b == 0.0


def test_invalid_simulation_inputs_raise() -> None:
    with pytest.raises(ValueError):
        simulate_dc_motor(P, np.array([0.0]), U)  # 1-point t
    with pytest.raises(ValueError):
        simulate_dc_motor(P, np.array([0.0, 0.0, 1.0]), U)
    with pytest.raises(ValueError):
        simulate_dc_motor(P, np.array([0.0, 1.0]), U, x0=(float("nan"), 0.0))
    with pytest.raises(ValueError):
        steady_state(P, float("nan"))
