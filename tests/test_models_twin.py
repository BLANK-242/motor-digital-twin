"""Analytic tests of the coupled twin (software simulation)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from motor_twin.models.plant import plant_from_twin, simulate_plant
from motor_twin.models.thermal import ThermalParams
from motor_twin.models.twin import (
    ALPHA_CU,
    ILLUSTRATIVE_TWIN,
    U_NOMINAL,
    TwinParams,
    predict,
    predict_1x_velocity,
    predict_electromechanical,
    predict_temperature,
    steady_state,
)
from motor_twin.models.vibration import steady_state_amplitude

TW = replace(ILLUSTRATIVE_TWIN, alpha_r=0.0, cooling=0.0)  # constant R and R_th: analytic tests
R, K, B, C = TW.motor.r, TW.motor.k, TW.motor.b, TW.c_load


def _roots_speed(u: float) -> float:
    """Independent solution: positive root of c*w^2 + (b + K^2/R)*w - K*u/R = 0."""
    roots = np.roots([C, B + K**2 / R, -K * u / R])
    return float(max(roots.real))


def test_operating_point_is_the_documented_one() -> None:
    i, w = steady_state(TW, U_NOMINAL)
    assert w == pytest.approx(157.0, abs=0.5)  # fr = 25 Hz
    assert 40.0 <= R * i * i <= 80.0  # copper losses, W
    assert 20.0 <= R * i * i * TW.thermal.r_th <= 40.0  # winding rise, K
    assert 1e-3 <= TW.motor.l / R < 1e-2  # electrical time constant in ms


@pytest.mark.parametrize("u", [5.0, 16.0, U_NOMINAL, 30.0])
def test_steady_state_matches_numpy_roots(u: float) -> None:
    # Closed form vs np.roots: only floating-point rounding separates them.
    i, w = steady_state(TW, u)
    assert w == pytest.approx(_roots_speed(u), rel=1e-12)
    assert i == pytest.approx((u - K * w) / R, rel=1e-12)
    assert K * i == pytest.approx(B * w + C * w * w, rel=1e-12)  # torque balance


def test_steady_state_is_odd_in_voltage_and_zero_at_rest() -> None:
    i_p, w_p = steady_state(TW, 12.0)
    i_n, w_n = steady_state(TW, -12.0)
    assert (i_n, w_n) == pytest.approx((-i_p, -w_p))
    assert steady_state(TW, 0.0) == (0.0, 0.0)


def test_predict_converges_to_the_steady_state_after_a_voltage_step() -> None:
    t = np.linspace(0.0, 8 * TW.thermal.tau, 401)  # 8 tau_th: exp(-8) = 3e-4 left

    def u(time: float) -> float:
        return U_NOMINAL if time < 100.0 else 18.0

    pred = predict(TW, t, u, 25.0, breakpoints=[100.0])
    i_ss, w_ss = steady_state(TW, 18.0)
    # Solver tolerance (rtol 1e-8) and the 3e-4 residual thermal transient only.
    assert pred.current[-1] == pytest.approx(i_ss, rel=1e-6)
    assert pred.speed[-1] == pytest.approx(w_ss, rel=1e-6)
    assert pred.temperature[-1] == pytest.approx(25.0 + R * i_ss**2 * TW.thermal.r_th, abs=0.02)
    # Before the step the twin sits in its steady state.
    i0, w0 = steady_state(TW, U_NOMINAL)
    assert pred.current[0] == pytest.approx(i0)
    assert pred.speed[0] == pytest.approx(w0)


def test_array_inputs_equal_callable_inputs_for_smooth_signals() -> None:
    t = np.arange(0.0, 601.0)
    u_arr = 20.0 + 3.0 * np.sin(2 * np.pi * t / 300.0)
    amb = 25.0 + 0.001 * t
    from_array = predict(TW, t, u_arr, amb)
    from_func = predict(
        TW,
        t,
        lambda x: 20.0 + 3.0 * np.sin(2 * np.pi * x / 300.0),
        lambda x: 25.0 + 0.001 * x,
    )
    # PCHIP sets the slope to 0 at the extrema of the samples, so the interpolation error of a
    # 300 s sine sampled at 1 Hz is ~1e-5 of its amplitude (measured gap 1.7e-4 rad/s on 134).
    assert np.max(np.abs(from_array.speed - from_func.speed)) < 1e-3
    assert np.max(np.abs(from_array.temperature - from_func.temperature)) < 1e-4


def test_inputs_are_not_mutated() -> None:
    t = np.arange(0.0, 50.0)
    u = np.full(t.size, 20.0)
    cur = np.full(t.size, 8.0)
    before = (t.copy(), u.copy(), cur.copy())
    predict(TW, t, u, 25.0)
    predict_temperature(TW, t, cur, 25.0)
    for a, b in zip((t, u, cur), before, strict=True):
        assert np.array_equal(a, b)


def test_predict_temperature_constant_current_reaches_steady_state() -> None:
    tau = TW.thermal.tau
    t = np.linspace(0.0, 12 * tau, 241)
    i0 = 9.0
    temp = predict_temperature(TW, t, np.full(t.size, i0), 25.0, temp0=25.0)
    t_ss = 25.0 + R * i0**2 * TW.thermal.r_th
    assert temp[-1] == pytest.approx(t_ss, rel=1e-5)


def test_predict_temperature_rise_at_tau_is_63_percent() -> None:
    tau = TW.thermal.tau
    t = np.array([0.0, tau])
    i0 = 9.0
    temp = predict_temperature(TW, t, np.full(2, i0), 25.0, temp0=25.0)
    rise = (temp[1] - 25.0) / (R * i0**2 * TW.thermal.r_th)
    assert rise == pytest.approx(1.0 - np.exp(-1.0), rel=1e-6)


def test_predict_temperature_follows_the_ambient() -> None:
    t = np.linspace(0.0, 12 * TW.thermal.tau, 241)
    temp = predict_temperature(TW, t, np.zeros(t.size), np.full(t.size, 31.0), temp0=25.0)
    assert temp[-1] == pytest.approx(31.0, rel=1e-5)


def test_predict_1x_velocity_matches_the_formula() -> None:
    w = np.array([100.0, 157.0, 200.0])
    expected = [1e3 * x * steady_state_amplitude(TW.rotor, x / (2 * np.pi)) for x in w]
    assert predict_1x_velocity(TW, w) == pytest.approx(expected, rel=1e-12)
    assert predict_1x_velocity(TW, 0.0) == pytest.approx(0.0)  # no rotation, no vibration


def test_invalid_inputs_are_rejected() -> None:
    t = np.arange(0.0, 10.0)
    with pytest.raises(ValueError, match="length"):
        predict(TW, t, np.zeros(5), 25.0)
    with pytest.raises(ValueError, match="finite"):
        predict(TW, t, np.full(10, np.nan), 25.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        predict(TW, t[::-1], 20.0, 25.0)
    with pytest.raises(ValueError, match="current"):
        predict_temperature(TW, t, np.zeros(3), 25.0)
    with pytest.raises(ValueError, match="c_load"):
        replace(TW, c_load=-1.0)
    with pytest.raises(TypeError):
        TwinParams(motor=1.0, c_load=1e-5, thermal=TW.thermal, rotor=TW.rotor)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c_th"):
        ThermalParams(c_th=-1.0, r_th=1.0, t_amb=0.0)


# --- R(T) = R20*(1 + alpha_r*(T - 20)) (decision of 2026-12-20) ---------------------------
TWR = replace(ILLUSTRATIVE_TWIN, cooling=0.0)  # R(T) only: alpha_r = ALPHA_CU, motor.r = R20


def test_resistance_law_and_validation() -> None:
    assert TWR.alpha_r == ALPHA_CU
    assert TWR.resistance(20.0) == pytest.approx(TWR.motor.r)
    assert TWR.resistance(120.0) == pytest.approx(TWR.motor.r * (1.0 + ALPHA_CU * 100.0))
    assert TW.resistance(120.0) == TW.motor.r  # alpha_r = 0: constant
    for bad in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha_r"):
            replace(TWR, alpha_r=bad)


def test_steady_state_uses_R_of_T_only_when_a_temperature_is_given() -> None:
    assert steady_state(TWR, U_NOMINAL) == steady_state(TW, U_NOMINAL)  # R20
    i_hot, w_hot = steady_state(TWR, U_NOMINAL, 80.0)
    r_hot = TWR.motor.r * (1.0 + ALPHA_CU * 60.0)
    assert i_hot == pytest.approx((U_NOMINAL - K * w_hot) / r_hot, rel=1e-12)
    assert K * i_hot == pytest.approx(B * w_hot + C * w_hot**2, rel=1e-12)
    assert steady_state(TW, U_NOMINAL, 80.0) == steady_state(TW, U_NOMINAL)  # alpha_r = 0


def test_predict_start_is_the_R_of_T_fixed_point_and_stays_there() -> None:
    t = np.linspace(0.0, 6 * TWR.thermal.tau, 241)
    pred = predict(TWR, t, U_NOMINAL, 25.0)
    temp = pred.temperature[0]
    i, _ = steady_state(TWR, U_NOMINAL, temp)
    # Fixed point T = T_amb + R(T)*i^2*R_th (residual limited by the 1e-10 K stop test) ...
    assert temp == pytest.approx(25.0 + TWR.resistance(temp) * i**2 * TWR.thermal.r_th, abs=1e-9)
    assert temp > 25.0 + R * steady_state(TW, U_NOMINAL)[0] ** 2 * TW.thermal.r_th - 5.0
    # ... and it is a steady state of the ODE: nothing moves (solver tolerance only).
    assert np.max(np.abs(pred.temperature - temp)) < 1e-5
    assert np.max(np.abs(pred.current - pred.current[0])) < 1e-6


def test_predict_with_R_of_T_equals_the_plant_from_twin() -> None:
    t = np.arange(0.0, 3001.0, 5.0)

    def u(time: float) -> float:
        return U_NOMINAL if time < 600.0 else 17.0

    pred = predict(TWR, t, u, 25.0, breakpoints=[600.0], rtol=1e-9, atol=1e-10)
    plant = plant_from_twin(TWR)
    assert plant.alpha_cu == ALPHA_CU
    run = simulate_plant(
        plant, t, u, breakpoints=[600.0], rtol=1e-9, atol=1e-10
    )  # plant ambient = thermal.t_amb = 25, swing off
    # Same equations, same solver: only the initial temperature differs (twin fixed point
    # to 1e-10 K, plant 200-step iteration), so the gap is at rounding level.
    assert np.max(np.abs(run.temperature - pred.temperature)) < 1e-6
    assert np.max(np.abs(run.current - pred.current)) < 1e-6
    assert np.max(np.abs(run.speed - pred.speed)) < 1e-5


def _reference_temperature(t: np.ndarray, cur: np.ndarray, tamb: float, temp0: float) -> np.ndarray:
    """Tight solve_ivp of C dT/dt = R(T) i^2 - (T - T_amb)/R_th, i^2 linear between samples."""
    th = TWR.thermal

    def rhs(time: float, y: np.ndarray) -> list[float]:
        i2 = float(np.interp(time, t, cur**2))
        return [(TWR.resistance(float(y[0])) * i2 - (float(y[0]) - tamb) / th.r_th) / th.c_th]

    sol = solve_ivp(rhs, (t[0], t[-1]), [temp0], t_eval=t, method="LSODA", rtol=1e-11, atol=1e-11)
    return sol.y[0]


def test_predict_temperature_with_R_of_T_matches_a_tight_solve_ivp() -> None:
    t = np.arange(0.0, 2401.0)  # dt = 1 s << tau = 1200 s
    cur = 9.0 + 3.0 * np.sin(2 * np.pi * t / 700.0) + 1.5 * np.sin(2 * np.pi * t / 90.0)
    temp = predict_temperature(TWR, t, cur, 25.0, temp0=40.0)
    ref = _reference_temperature(t, cur, 25.0, 40.0)
    # Second-order midpoint scheme; the bound below is the stated maximum error (degC).
    assert np.max(np.abs(temp - ref)) < 5e-3
    # The R(T) effect is real: the constant-R model is several kelvin below.
    assert np.max(np.abs(predict_temperature(TW, t, cur, 25.0, temp0=40.0) - ref)) > 1.0


def test_predict_temperature_with_R_of_T_steady_value_and_default_start() -> None:
    i0, tamb = 9.0, 25.0
    t = np.linspace(0.0, 12 * TWR.thermal.tau, 241)
    temp = predict_temperature(TWR, t, np.full(t.size, i0), tamb)
    loop = TWR.thermal.r_th * R * ALPHA_CU * i0**2
    t_ss = (tamb + TWR.thermal.r_th * R * (1 - 20 * ALPHA_CU) * i0**2) / (1 - loop)
    assert temp[0] == pytest.approx(t_ss, rel=1e-12)  # default start = steady value
    assert temp[-1] == pytest.approx(t_ss, rel=1e-12)
    cold = predict_temperature(TWR, t, np.full(t.size, i0), tamb, temp0=tamb)
    assert cold[-1] == pytest.approx(t_ss, rel=1e-5)
    # Closed form of the first-order step: time constant tau/(1 - loop) -> 63.2 % at that time.
    tau_eff = TWR.thermal.tau / (1.0 - loop)
    two = predict_temperature(TWR, np.array([0.0, tau_eff]), np.full(2, i0), tamb, temp0=tamb)
    assert (two[1] - tamb) / (t_ss - tamb) == pytest.approx(1.0 - np.exp(-1.0), rel=1e-9)


def test_predict_temperature_rejects_thermal_runaway() -> None:
    t = np.arange(0.0, 5.0)
    # R_th*R20*alpha*i^2 >= 1 for i^2 >= 1/(0.5*0.5*3.93e-3) = 1018 A^2, i.e. i >= 31.9 A.
    with pytest.raises(ValueError, match="thermal steady state"):
        predict_temperature(TWR, t, np.full(5, 40.0), 25.0)
    predict_temperature(TWR, t, np.full(5, 30.0), 25.0)  # just below the limit: fine


def test_predict_electromechanical_needs_the_temperature_when_alpha_r_is_positive() -> None:
    t = np.arange(0.0, 20.0)
    with pytest.raises(ValueError, match="temperature"):
        predict_electromechanical(TWR, t, 20.0)
    # alpha_r = 0: the argument is optional and ignored, results unchanged.
    i0, w0 = predict_electromechanical(TW, t, 20.0)
    i1, w1 = predict_electromechanical(TW, t, 20.0, temperature=90.0)
    assert np.array_equal(i0, i1) and np.array_equal(w0, w1)
    # With a hot winding the steady current is lower than at R20.
    i_hot, _ = predict_electromechanical(TWR, t, 20.0, temperature=np.full(t.size, 90.0))
    i_cold, _ = predict_electromechanical(TWR, t, 20.0, temperature=np.full(t.size, 20.0))
    assert i_hot[-1] < i_cold[-1]
    assert i_cold[-1] == pytest.approx(steady_state(TWR, 20.0)[0], rel=1e-6)
    assert i_hot[-1] == pytest.approx(steady_state(TWR, 20.0, 90.0)[0], rel=1e-6)


# --- speed cooling G(w) = (1 + c*(|w|/w_ref)^n)/R_th0 (decision of 2026-12-21) -------------
TWC = ILLUSTRATIVE_TWIN  # R(T) and cooling c = 0.3, n = 0.8, w_ref = 157 rad/s


def test_conductance_law_and_validation() -> None:
    th = TWC.thermal
    assert TWC.cooling == 0.3 and TWC.cooling_exponent == 0.8 and TWC.omega_ref == 157.0
    assert TWC.conductance(0.0) == pytest.approx(1.0 / th.r_th)  # standstill: 1/R_th0
    assert TWC.conductance(157.0) == pytest.approx(1.3 / th.r_th)  # (1 + c)/R_th0 at w_ref
    assert TWC.conductance(-80.0) == TWC.conductance(80.0)  # depends on |w|
    assert TWC.conductance(80.0) == pytest.approx((1 + 0.3 * (80 / 157) ** 0.8) / th.r_th)
    assert TWR.conductance(120.0) == 1.0 / th.r_th  # cooling = 0: exactly 1/R_th0
    for name, bad in (
        ("cooling", -0.1),
        ("cooling", float("nan")),
        ("omega_ref", 0.0),
        ("cooling_exponent", 0.0),
        ("cooling_exponent", float("inf")),
    ):
        with pytest.raises(ValueError, match=name):
            replace(TWC, **{name: bad})


def test_predict_start_with_cooling_is_the_fixed_point() -> None:
    t = np.linspace(0.0, 4 * TWC.thermal.tau, 161)
    pred = predict(TWC, t, U_NOMINAL, 25.0)
    temp = pred.temperature[0]
    i, w = steady_state(TWC, U_NOMINAL, temp)
    expected = 25.0 + TWC.resistance(temp) * i**2 / TWC.conductance(w)
    assert temp == pytest.approx(expected, abs=1e-9)
    assert temp < predict(TWR, t, U_NOMINAL, 25.0).temperature[0]  # the fan cools the winding
    assert np.max(np.abs(pred.temperature - temp)) < 1e-5  # it is a steady state of the ODE


def test_cooling_zero_is_the_r_of_t_model_exactly() -> None:
    t = np.arange(0.0, 601.0, 3.0)
    a = predict(TWR, t, U_NOMINAL, 25.0)
    b = predict(replace(TWR, omega_ref=100.0, cooling_exponent=1.0), t, U_NOMINAL, 25.0)
    assert np.array_equal(a.temperature, b.temperature)
    cur = np.full(t.size, 9.0)
    assert np.array_equal(
        predict_temperature(TWR, t, cur, 25.0),
        predict_temperature(TWR, t, cur, 25.0, speed=np.full(t.size, 120.0)),  # speed ignored
    )


def test_predict_with_cooling_equals_the_plant_from_twin() -> None:
    t = np.arange(0.0, 3001.0, 5.0)

    def u(time: float) -> float:
        return U_NOMINAL if time < 600.0 else 14.0

    pred = predict(TWC, t, u, 25.0, breakpoints=[600.0], rtol=1e-9, atol=1e-10)
    plant = plant_from_twin(TWC)
    assert (plant.cooling, plant.cooling_exponent, plant.omega_ref) == (0.3, 0.8, 157.0)
    run = simulate_plant(plant, t, u, breakpoints=[600.0], rtol=1e-9, atol=1e-10)
    assert np.max(np.abs(run.temperature - pred.temperature)) < 1e-6
    assert np.max(np.abs(run.current - pred.current)) < 1e-6
    assert np.max(np.abs(run.speed - pred.speed)) < 1e-5


def test_predict_temperature_with_cooling_matches_a_tight_solve_ivp() -> None:
    t = np.arange(0.0, 2401.0)  # dt = 1 s << tau
    cur = 9.0 + 3.0 * np.sin(2 * np.pi * t / 700.0) + 1.5 * np.sin(2 * np.pi * t / 90.0)
    speed = 130.0 + 40.0 * np.sin(2 * np.pi * t / 500.0)
    th = TWC.thermal

    def rhs(time: float, y: np.ndarray) -> list[float]:
        i2 = float(np.interp(time, t, cur**2))
        g = TWC.conductance(float(np.interp(time, t, speed)))
        return [(TWC.resistance(float(y[0])) * i2 - g * (float(y[0]) - 25.0)) / th.c_th]

    sol = solve_ivp(rhs, (0.0, t[-1]), [40.0], t_eval=t, method="LSODA", rtol=1e-11, atol=1e-11)
    temp = predict_temperature(TWC, t, cur, 25.0, speed=speed, temp0=40.0)
    # Second-order midpoint scheme; stated maximum error (degC):
    assert np.max(np.abs(temp - sol.y[0])) < 5e-3
    # Speed matters: the constant-conductance model is far off.
    assert np.max(np.abs(predict_temperature(TWR, t, cur, 25.0, temp0=40.0) - sol.y[0])) > 1.0


def test_predict_temperature_with_cooling_steady_value_and_errors() -> None:
    i0, w0, tamb = 9.0, 150.0, 25.0
    t = np.linspace(0.0, 12 * TWC.thermal.tau, 241)
    temp = predict_temperature(TWC, t, np.full(t.size, i0), tamb, speed=w0)  # scalar speed
    g = TWC.conductance(w0)
    t_ss = (g * tamb + R * (1 - 20 * ALPHA_CU) * i0**2) / (g - R * ALPHA_CU * i0**2)
    assert temp[0] == pytest.approx(t_ss, rel=1e-12)
    assert temp[-1] == pytest.approx(t_ss, rel=1e-12)
    with pytest.raises(ValueError, match="speed is required"):
        predict_temperature(TWC, t, np.full(t.size, i0), tamb)
    with pytest.raises(ValueError, match="thermal steady state"):
        predict_temperature(TWC, t[:5], np.full(5, 60.0), tamb, speed=0.0)


def test_fixed_point_that_does_not_converge_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # A resistance law that flips around 45 degC (unphysical, for the test only) makes the
    # iteration T -> T_amb + R(T)*i^2/G oscillate for ever: the check after the loop must raise.
    def flip(self: TwinParams, temp: float) -> float:
        return self.motor.r * (1.0 if temp < 45.0 else 20.0)

    monkeypatch.setattr(TwinParams, "resistance", flip)
    t = np.arange(0.0, 10.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        predict(TWR, t, U_NOMINAL, 25.0)


def test_predict_temperature_update_is_exact_and_stable_for_slow_decay() -> None:
    # Very weak cooling (large R_th0): a*h ~ 1e-9, the expm1 form keeps T1 = T0 + (g - a*T0)*h.
    slow = replace(TWR, thermal=replace(TWR.thermal, r_th=1e9, c_th=1.0))
    t = np.array([0.0, 1.0, 2.0])
    temp = predict_temperature(slow, t, np.zeros(3), 25.0, temp0=40.0)
    assert np.all(np.isfinite(temp))
    np.testing.assert_allclose(
        temp, 40.0 - (40.0 - 25.0) * np.array([0.0, 1.0, 2.0]) / 1e9, rtol=0, atol=1e-9
    )


# --- lumped speed-dependent loss P_w = k_w*w^2 (decision of 2026-12-21) ---------------------
TWK = replace(ILLUSTRATIVE_TWIN, k_w=1.2e-3)  # R(T), cooling c = 0.3 (n = 0.8) and k_w


def test_k_w_validation_and_default() -> None:
    assert ILLUSTRATIVE_TWIN.k_w == 0.0
    for bad in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="k_w"):
            replace(TWC, k_w=bad)


def test_predict_start_with_k_w_is_the_fixed_point_and_k_w_heats() -> None:
    t = np.linspace(0.0, 4 * TWK.thermal.tau, 161)
    pred = predict(TWK, t, U_NOMINAL, 25.0)
    temp = pred.temperature[0]
    i, w = steady_state(TWK, U_NOMINAL, temp)
    expected = 25.0 + (TWK.resistance(temp) * i**2 + TWK.k_w * w**2) / TWK.conductance(w)
    assert temp == pytest.approx(expected, abs=1e-9)
    assert temp > predict(TWC, t, U_NOMINAL, 25.0).temperature[0] + 3.0  # k_w*w^2 ~ 28 W more
    assert np.max(np.abs(pred.temperature - temp)) < 1e-5  # a steady state of the ODE


def test_predict_with_k_w_equals_the_plant_from_twin() -> None:
    t = np.arange(0.0, 3001.0, 5.0)

    def u(time: float) -> float:
        return U_NOMINAL if time < 600.0 else 14.0

    pred = predict(TWK, t, u, 25.0, breakpoints=[600.0], rtol=1e-9, atol=1e-10)
    plant = plant_from_twin(TWK)
    assert plant.k_fe == TWK.k_w and not plant.friction_heating
    run = simulate_plant(plant, t, u, breakpoints=[600.0], rtol=1e-9, atol=1e-10)
    assert np.max(np.abs(run.temperature - pred.temperature)) < 1e-6
    assert np.max(np.abs(run.speed - pred.speed)) < 1e-5


def test_predict_temperature_with_k_w_matches_a_tight_solve_ivp() -> None:
    t = np.arange(0.0, 2401.0)
    cur = 9.0 + 3.0 * np.sin(2 * np.pi * t / 700.0) + 1.5 * np.sin(2 * np.pi * t / 90.0)
    speed = 130.0 + 40.0 * np.sin(2 * np.pi * t / 500.0)
    th = TWK.thermal

    def rhs(time: float, y: np.ndarray) -> list[float]:
        i2 = float(np.interp(time, t, cur**2))
        w = float(np.interp(time, t, speed))
        heat = TWK.resistance(float(y[0])) * i2 + TWK.k_w * w * w
        return [(heat - TWK.conductance(w) * (float(y[0]) - 25.0)) / th.c_th]

    sol = solve_ivp(rhs, (0.0, t[-1]), [40.0], t_eval=t, method="LSODA", rtol=1e-11, atol=1e-11)
    temp = predict_temperature(TWK, t, cur, 25.0, speed=speed, temp0=40.0)
    # k_w*w^2 is interpolated linearly in w here but as w^2 of the samples in the model, hence a
    # slightly larger gap than without k_w; stated maximum error (degC):
    assert np.max(np.abs(temp - sol.y[0])) < 5e-3
    # k_w matters (about +28 W): the model without it is several kelvin lower.
    no_kw = predict_temperature(TWC, t, cur, 25.0, speed=speed, temp0=40.0)
    assert np.max(np.abs(no_kw - temp)) > 1.0


def test_k_w_alone_requires_the_speed() -> None:
    only_kw = replace(TWR, k_w=1e-3)  # no cooling, but P_w needs w
    t = np.arange(0.0, 10.0)
    with pytest.raises(ValueError, match="speed is required"):
        predict_temperature(only_kw, t, np.full(10, 9.0), 25.0)
    out = predict_temperature(only_kw, t, np.full(10, 9.0), 25.0, speed=150.0)
    base = predict_temperature(TWR, t, np.full(10, 9.0), 25.0)
    assert out[0] > base[0]
