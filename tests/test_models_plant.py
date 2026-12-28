"""Tests of the simulated plant: equivalence with the twin and effect directions (simulation)."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from motor_twin.models.plant import (
    MachineFault,
    PlantParams,
    draw_plant,
    plant_from_twin,
    simulate_plant,
    without_effects,
)
from motor_twin.models.twin import ILLUSTRATIVE_TWIN, U_NOMINAL, predict

TW = ILLUSTRATIVE_TWIN
T_END = 7200.0
T = np.linspace(0.0, T_END, 721)  # 10 s grid
STEP_AT = 1800.0


def _u(time_s: float) -> float:
    return U_NOMINAL if time_s < STEP_AT else 18.0


def _run(params: PlantParams, **kw):
    return simulate_plant(params, T, _u, breakpoints=[STEP_AT], **kw)


@pytest.fixture(scope="module")
def drawn() -> PlantParams:
    return draw_plant(TW, np.random.default_rng(5))


def test_plant_with_effects_off_reproduces_the_twin() -> None:
    plant = _run(plant_from_twin(TW))
    twin = predict(TW, T, _u, TW.thermal.t_amb, breakpoints=[STEP_AT])
    # Same equations, same solver (LSODA, rtol 1e-8): the gaps are solver-tolerance level.
    assert np.max(np.abs(plant.current - twin.current)) < 1e-5 * np.max(twin.current)
    assert np.max(np.abs(plant.speed - twin.speed)) < 1e-5 * np.max(twin.speed)
    assert np.max(np.abs(plant.temperature - twin.temperature)) < 1e-3  # K
    assert np.array_equal(plant.t_amb, np.full(T.size, TW.thermal.t_amb))


def test_copper_resistance_rises_with_temperature_and_lowers_the_current(
    drawn: PlantParams,
) -> None:
    cold = _run(replace(without_effects(drawn)))
    hot = _run(replace(without_effects(drawn), alpha_cu=3.93e-3))
    assert hot.temperature[-1] > 20.0  # winding above the 20 degC reference
    assert hot.current[-1] < cold.current[-1]
    assert hot.speed[-1] < cold.speed[-1]  # less torque for the same voltage


def test_resistance_formula() -> None:
    p = replace(without_effects(plant_from_twin(TW)), alpha_cu=3.93e-3)
    assert p.resistance(20.0) == pytest.approx(TW.motor.r)
    assert p.resistance(120.0) == pytest.approx(TW.motor.r * (1 + 3.93e-3 * 100.0))


def test_speed_dependent_cooling_lowers_the_temperature_at_higher_speed(
    drawn: PlantParams,
) -> None:
    base = without_effects(drawn)
    fan = replace(base, cooling=0.5)
    assert fan.effective_r_th(150.0) < fan.effective_r_th(50.0) < fan.thermal.r_th
    assert base.effective_r_th(150.0) == base.thermal.r_th
    with_fan, without_fan = _run(fan), _run(base)
    assert with_fan.temperature[-1] < without_fan.temperature[-1]
    # Same electrical loading (alpha = 0), so the only difference is R_th(w): at the end
    # w ~ 120 rad/s, R_th is divided by 1 + 0.5*w/157 (~1.4).
    rise_ratio = (with_fan.temperature[-1] - 25.0) / (without_fan.temperature[-1] - 25.0)
    assert rise_ratio == pytest.approx(1.0 / (1.0 + 0.5 * with_fan.speed[-1] / 157.0), rel=1e-2)


def test_overload_raises_current_and_lowers_speed(drawn: PlantParams) -> None:
    healthy = _run(drawn)
    faulty = _run(drawn, faults=[MachineFault("overload", 3600.0, 0.3)])
    before = T < 3600.0
    # Identical before the onset (same pieces, same solver): rounding level only.
    assert np.max(np.abs(faulty.current[before] - healthy.current[before])) < 1e-6
    assert faulty.current[-1] > healthy.current[-1]
    assert faulty.speed[-1] < healthy.speed[-1]
    assert faulty.temperature[-1] > healthy.temperature[-1]


def test_friction_fault_raises_current_and_lowers_speed(drawn: PlantParams) -> None:
    healthy = _run(drawn)
    faulty = _run(drawn, faults=[MachineFault("friction", 3600.0, 5.0)])
    assert faulty.current[-1] > healthy.current[-1]
    assert faulty.speed[-1] < healthy.speed[-1]


def test_cooling_fault_raises_temperature_with_current_nearly_unchanged(
    drawn: PlantParams,
) -> None:
    healthy = _run(drawn)
    faulty = _run(drawn, faults=[MachineFault("cooling", 3600.0, 0.5)])
    assert faulty.temperature[-1] - healthy.temperature[-1] > 5.0  # K
    rel = abs(faulty.current[-1] - healthy.current[-1]) / healthy.current[-1]
    # Only the copper resistance R(T) couples the temperature back to the current.
    assert rel < 0.02
    assert np.max(np.abs(faulty.speed - healthy.speed)) < 0.02 * np.max(healthy.speed)


def test_fault_ends_and_the_parameter_returns_to_nominal(drawn: PlantParams) -> None:
    healthy = _run(drawn)
    faulty = _run(drawn, faults=[MachineFault("overload", 1000.0, 0.3, end=2000.0)])
    during = (T > 1500.0) & (T < 2000.0)
    assert np.all(faulty.current[during] > healthy.current[during])
    # 5200 s after the end: electrical and mechanical states are back; temperature within 5 mK.
    assert faulty.current[-1] == pytest.approx(healthy.current[-1], rel=1e-5)
    assert faulty.temperature[-1] == pytest.approx(healthy.temperature[-1], abs=0.1)


def test_draw_plant_offsets_are_between_5_and_10_percent() -> None:
    signs = set()
    for seed in range(20):
        p = draw_plant(TW, np.random.default_rng(seed))
        m, th = TW.motor, TW.thermal
        ratios = [
            p.motor.r / m.r,
            p.motor.k / m.k,
            p.motor.j / m.j,
            p.motor.b / m.b,
            p.c_load / TW.c_load,
            p.thermal.c_th / th.c_th,
            p.thermal.r_th / th.r_th,
            p.rotor.m_u * p.rotor.e / (TW.rotor.m_u * TW.rotor.e),
        ]
        for ratio in ratios:
            assert 0.05 - 1e-12 <= abs(ratio - 1.0) <= 0.10 + 1e-12
            signs.add(ratio > 1.0)
        assert p.motor.l == m.l  # L is not drawn
    assert signs == {True, False}


def test_draw_plant_is_reproducible_and_validates_spread() -> None:
    a = draw_plant(TW, np.random.default_rng(1))
    b = draw_plant(TW, np.random.default_rng(1))
    assert a == b
    with pytest.raises(ValueError, match="spread"):
        draw_plant(TW, np.random.default_rng(1), (0.2, 0.1))


def test_initial_state_is_a_steady_state_without_ripple_and_drift() -> None:
    p = without_effects(PlantParams(TW.motor, TW.c_load, TW.thermal, TW.rotor))
    run = simulate_plant(p, np.array([0.0, 100.0]), U_NOMINAL)
    assert run.current[1] == pytest.approx(run.current[0], rel=1e-6)
    assert run.speed[1] == pytest.approx(run.speed[0], rel=1e-6)
    assert run.temperature[1] == pytest.approx(run.temperature[0], abs=1e-4)


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="magnitude"):
        MachineFault("overload", 0.0, -1.5)
    with pytest.raises(ValueError, match="kind"):
        MachineFault("leak", 0.0, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="end"):
        MachineFault("overload", 10.0, 0.1, end=5.0)
    with pytest.raises(ValueError, match="load_ripple"):
        PlantParams(TW.motor, TW.c_load, TW.thermal, TW.rotor, load_ripple=1.5)
    with pytest.raises(ValueError, match="omega_ref"):
        PlantParams(TW.motor, TW.c_load, TW.thermal, TW.rotor, omega_ref=0.0)


def test_two_hour_run_at_1_hz_is_fast(drawn: PlantParams) -> None:
    t = np.arange(0.0, T_END + 1.0)
    start = time.perf_counter()
    simulate_plant(drawn, t, _u, breakpoints=[STEP_AT])
    # Measured about 0.5 s; 10 s is the budget of the brief (a slow CI machine stays inside).
    assert time.perf_counter() - start < 10.0
