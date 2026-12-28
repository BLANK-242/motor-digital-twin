"""Tests of the twin's parameter fitting (software simulation, plant runs)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from motor_twin.models import identification
from motor_twin.models.identification import FitResult, fit_twin, fit_unbalance
from motor_twin.models.plant import draw_plant, simulate_plant, without_effects
from motor_twin.models.twin import ALPHA_CU, ILLUSTRATIVE_TWIN, predict_1x_velocity

TW = ILLUSTRATIVE_TWIN
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_jumeau.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_jumeau_ident", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _assert_no_parameter_at_a_bound(fit: FitResult) -> None:
    """The chosen thermal variant has no fitted c or k_w at a bound of its search interval."""
    p = fit.params
    kw_max = identification._KW_MAX * identification._KW_UNIT
    if fit.thermal_variant == "joint":
        assert 0.0 < p.cooling < identification._COOLING_MAX
        assert abs(fit.corr_c_kw or 2.0) <= identification._CORR_MAX
    if fit.thermal_variant in ("joint", "c_fixed"):
        assert 0.0 < p.k_w < kw_max
    if fit.thermal_variant == "c_fixed":
        assert p.cooling == TW.cooling
    if fit.thermal_variant == "c_fixed_no_loss":
        assert p.cooling == TW.cooling and p.k_w == 0.0


@pytest.fixture(scope="module")
def clean_fit(demo):
    """Noise-free plant run, every parameter 10 % off the twin's; only R(T) and the twin's own
    cooling law (c = 0.3, n = 0.8) are on, with no w^2 loss (k_w = 0: the joint fit ends with
    k_w at its lower bound, a physical "no loss" estimate, so rule (i-b) refits with k_w = 0
    and c free: variant "joint_no_loss")."""
    plant = replace(
        without_effects(draw_plant(TW, np.random.default_rng(3), spread=(0.10, 0.10))),
        alpha_cu=ALPHA_CU,
        cooling=TW.cooling,
        cooling_exponent=TW.cooling_exponent,
        omega_ref=TW.omega_ref,
    )
    u, corners = demo.voltage_profile(demo.LEVELS_TRAIN)
    t = np.arange(0.0, demo.T_END + 1.0)
    run = simulate_plant(plant, t, u, breakpoints=corners)
    fit = fit_twin(t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW)
    return plant, fit


def test_noise_free_fit_recovers_the_parameters_within_1_percent(clean_fit) -> None:
    plant, fit = clean_fit
    p = fit.params
    truth = {
        "R": (p.motor.r, plant.motor.r),
        "K": (p.motor.k, plant.motor.k),
        "b": (p.motor.b, plant.motor.b),
        "c_load": (p.c_load, plant.c_load),
        "R_th": (p.thermal.r_th, plant.thermal.r_th),
        "C_th": (p.thermal.c_th, plant.thermal.c_th),
    }
    # Same model structure, no noise: the gap is the solver tolerance (rtol 1e-7) and the
    # linear interpolation of the 1 Hz samples, measured at <= 0.06 %. 1 % is the brief's bound.
    for name, (fitted, true) in truth.items():
        assert fitted == pytest.approx(true, rel=0.01), name


def test_fit_returns_R20_and_is_exact_on_an_R_of_T_plant(clean_fit) -> None:
    plant, fit = clean_fit
    assert fit.params.alpha_r == ALPHA_CU  # kept from the nominal twin
    # motor.r is R20 (20 degC), not the hot resistance: gap to the true R20 <= 1 % (measured
    # <= 0.06 % by the test above); the hot resistance (~ +10 %) would fail this bound.
    assert fit.params.motor.r == pytest.approx(plant.motor.r, rel=0.01)
    assert fit.params.resistance(60.0) == pytest.approx(plant.resistance(60.0), rel=0.01)


def test_noise_free_fit_leaves_tiny_residuals_and_keeps_L(clean_fit) -> None:
    _, fit = clean_fit
    assert fit.params.motor.l == TW.motor.l  # L is not identifiable at 1 Hz: kept nominal
    assert fit.rms["current"] < 1e-2  # A (noise-free: only interpolation/solver errors)
    assert fit.rms["speed"] < 5e-2  # rad/s
    assert fit.rms["temperature"] < 1e-2  # degC
    assert fit.cost >= 0.0


def test_noisy_fit_gives_bounded_healthy_residuals_on_a_held_out_run(demo) -> None:
    plant = draw_plant(TW, np.random.default_rng(demo.SEED_PLANT))  # D1 effects ON
    train = demo.run_plant(plant, demo.LEVELS_TRAIN, demo.SEED_TRAIN)
    fit = fit_twin(
        train.t, train.voltage, train.current, train.speed, train.temperature, train.t_amb, TW
    )
    held_out = demo.run_plant(plant, demo.LEVELS_TEST, demo.SEED_TEST)  # other profile and seed
    res = demo.residuals(fit.params, held_out)
    rms = {k: float(np.sqrt(np.mean(v**2))) for k, v in res.named().items()}
    # Sanity bounds only, about 2-3x the values measured on 2026-12-02 (0.18 A, 1.1 rad/s,
    # 0.47 degC, 0.35 degC for r_T*): below 5 % of the mean current (9 A), 2 % of the mean speed
    # (135 rad/s) and 1.5 degC. They guard against a broken fit, they are not a performance claim.
    assert rms["r_i"] < 0.5
    assert rms["r_w"] < 3.0
    assert rms["r_T"] < 1.5
    assert rms["r_T*"] < 1.5
    # Speed cooling G(w) is modelled: the fit residual on the training run (0.44 degC with R(T)
    # only, measured on 2026-12-20) improves; the fitted c comes with its standard error.
    assert fit.rms["temperature"] < 0.44
    assert fit.cooling_se is not None and fit.cooling_se >= 0.0
    assert fit.thermal_variant == "joint"  # on this machine c and k_w are both free (2026-12-21)
    _assert_no_parameter_at_a_bound(fit)
    # The model error (R(T), ripple, unmodelled losses) is real: the residual is not pure noise.
    assert rms["r_w"] > demo.NOISE_W


def test_fit_does_not_mutate_its_inputs(demo) -> None:
    plant = without_effects(draw_plant(TW, np.random.default_rng(3)))
    t = np.arange(0.0, 1201.0)
    run = simulate_plant(plant, t, 22.0)
    arrays = [t, run.voltage, run.current, run.speed, run.temperature, run.t_amb]
    before = [a.copy() for a in arrays]
    fit_twin(
        t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW, fit_inertia=False
    )
    for a, b in zip(arrays, before, strict=True):
        assert np.array_equal(a, b)


def test_fit_twin_rejects_bad_inputs() -> None:
    t = np.arange(0.0, 20.0)
    ok = np.full(t.size, 10.0)
    with pytest.raises(ValueError, match="current"):
        fit_twin(t, ok, ok[:5], ok, ok, ok, TW)
    with pytest.raises(ValueError, match="speed"):
        fit_twin(t, ok, ok, np.where(t == 3, np.nan, ok), ok, ok, TW)
    with pytest.raises(ValueError, match="b and c_load"):
        fit_twin(t, ok, ok, ok, ok, ok, replace(TW, motor=replace(TW.motor, b=0.0)))


def test_fit_unbalance_recovers_m_u_e() -> None:
    speeds = np.linspace(60.0, 190.0, 14)  # rad/s
    true = replace(TW.rotor, m_u=0.013)
    twin_true = replace(TW, rotor=true)
    amplitude = predict_1x_velocity(twin_true, speeds)
    # Noise-free data and a linear least squares: only rounding remains.
    assert fit_unbalance(speeds, amplitude, TW.rotor) == pytest.approx(true.m_u * true.e, rel=1e-12)
    # 2 % relative noise on 14 points: the estimate error is ~ 2 %/sqrt(14) ~ 0.5 %; 3 % bound.
    rng = np.random.default_rng(0)
    noisy = amplitude * (1.0 + 0.02 * rng.standard_normal(speeds.size))
    assert fit_unbalance(speeds, noisy, TW.rotor) == pytest.approx(true.m_u * true.e, rel=0.03)


def test_fit_unbalance_validates_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        fit_unbalance([100.0, 120.0], [1.0], TW.rotor)
    with pytest.raises(ValueError, match="non-zero"):
        fit_unbalance([0.0, 0.0], [1.0, 1.0], TW.rotor)


def test_fit_recovers_the_cooling_coefficient_when_only_R_of_T_and_cooling_are_on(demo) -> None:
    true_c = 0.5  # differs from the nominal 0.3
    plant = replace(
        without_effects(draw_plant(TW, np.random.default_rng(3), spread=(0.10, 0.10))),
        alpha_cu=ALPHA_CU,
        cooling=true_c,
        cooling_exponent=TW.cooling_exponent,  # same law as the twin (n = 0.8)
        omega_ref=TW.omega_ref,
    )
    u, corners = demo.voltage_profile(demo.LEVELS_TRAIN)
    t = np.arange(0.0, demo.T_END + 1.0)
    run = simulate_plant(plant, t, u, breakpoints=corners)
    fit = fit_twin(t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW)
    assert fit.params.cooling == pytest.approx(true_c, abs=0.05)  # measured gap in the report
    # R_th0 and C_th are recovered too (same structure, no noise).
    assert fit.params.thermal.r_th == pytest.approx(plant.thermal.r_th, rel=0.03)
    assert fit.params.thermal.c_th == pytest.approx(plant.thermal.c_th, rel=0.03)
    assert fit.rms["temperature"] < 0.05


@pytest.fixture(scope="module")
def structure_fit(demo):
    """Noise-free plant of the twin's own structure: R(T), cooling c = 0.5 with n = 0.8, and one
    w^2 heat term k_fe = 1.5e-3 (friction heating off); true values drawn 10 % off, no noise."""
    plant = replace(
        without_effects(draw_plant(TW, np.random.default_rng(3), spread=(0.10, 0.10))),
        alpha_cu=ALPHA_CU,
        cooling=0.5,
        cooling_exponent=TW.cooling_exponent,
        omega_ref=TW.omega_ref,
        k_fe=1.5e-3,
    )
    u, corners = demo.voltage_profile(demo.LEVELS_TRAIN)
    t = np.arange(0.0, demo.T_END + 1.0)
    run = simulate_plant(plant, t, u, breakpoints=corners)
    fit = fit_twin(t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW)
    return plant, fit, (t, run)


def test_joint_fit_recovers_c_and_k_w_on_the_twin_structure(structure_fit) -> None:
    plant, fit, _ = structure_fit
    assert fit.thermal_variant == "joint"
    assert fit.params.cooling == pytest.approx(0.5, abs=0.03)
    assert fit.params.k_w == pytest.approx(1.5e-3, rel=0.05)
    assert fit.params.thermal.r_th == pytest.approx(plant.thermal.r_th, rel=0.03)
    assert fit.params.thermal.c_th == pytest.approx(plant.thermal.c_th, rel=0.03)
    assert fit.rms["temperature"] < 0.05
    assert fit.cooling_se is not None and fit.k_w_se is not None
    assert fit.corr_c_kw is not None and abs(fit.corr_c_kw) <= 0.95
    _assert_no_parameter_at_a_bound(fit)


def test_fallback_branches_are_taken_when_flagged(structure_fit, monkeypatch) -> None:
    _, _, (t, run) = structure_fit
    args = (t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW)
    flagged = identification._ThermalFit
    # (ii) joint flagged: c = nominal, k_w fitted (kept, here on the true structure).
    monkeypatch.setattr(flagged, "flagged_joint", lambda self: True)
    fit = fit_twin(*args)
    assert fit.thermal_variant == "c_fixed"
    assert fit.params.cooling == TW.cooling and fit.params.k_w > 0.0
    assert fit.cooling_se is None and fit.corr_c_kw is None and fit.k_w_se is not None
    # (iii) k_w flagged too: c = nominal, k_w = 0.
    monkeypatch.setattr(flagged, "flagged_kw", lambda self: True)
    fit = fit_twin(*args)
    assert fit.thermal_variant == "c_fixed_no_loss"
    assert fit.params.cooling == TW.cooling and fit.params.k_w == 0.0
    assert fit.cooling_se is None and fit.k_w_se is None and fit.corr_c_kw is None


def test_default_machines_keep_every_fitted_thermal_parameter_off_its_bounds(demo) -> None:
    for seed in (101, 202):  # make_machine seeds; all D1 effects on, noisy probes
        plant = draw_plant(TW, np.random.default_rng(seed))
        train = demo.run_plant(plant, demo.LEVELS_TRAIN, seed)
        fit = fit_twin(
            train.t, train.voltage, train.current, train.speed, train.temperature, train.t_amb, TW
        )
        _assert_no_parameter_at_a_bound(fit)
        assert fit.rms["temperature"] < 0.5


def _fake_fit(x: list[float], jac: np.ndarray) -> identification._ThermalFit:
    sol = OptimizeResult(
        x=np.array(x),
        active_mask=np.zeros(len(x), dtype=int),
        success=True,
        jac=jac,
        fun=np.ones(jac.shape[0]),
        status=1,
    )
    return identification._ThermalFit(["c", "kw"], sol, TW, 25.0, [0.0, 0.0], [2.0, 20.0])


def test_bound_tests_catch_values_just_inside_a_bound() -> None:
    fit = _fake_fit([1.9995, 0.0001], np.eye(2))  # active_mask is 0 for both
    assert fit.at_upper("c") and not fit.at_lower("c")
    assert fit.at_lower("kw") and not fit.at_upper("kw")
    assert not _fake_fit([0.5, 5.0], np.eye(2)).at_bound("c")


@pytest.mark.parametrize(("eps", "ill_conditioned"), [(2e-9, True), (2e-7, False)])
def test_conditioning_cutoff_sits_at_1e8(eps: float, ill_conditioned: bool) -> None:
    # two unit columns at an angle ~eps: the normalised condition number is ~2/eps
    jac = np.array([[1.0, 1.0], [0.0, eps], [0.0, 0.0]])
    fit = _fake_fit([0.3, 1.0], jac)
    assert (fit.corr_c_kw() is None) is ill_conditioned  # the 1e8 cutoff itself
    assert fit.flagged_joint()  # no covariance, or |corr(c, k_w)| ~ 1 > 0.95


def test_independent_well_conditioned_parameters_are_not_flagged() -> None:
    fit = _fake_fit([0.3, 1.0], np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    assert fit.corr_c_kw() == pytest.approx(0.0, abs=1e-12)
    assert not fit.flagged_joint() and not fit.kw_zero_only()


def test_a_zero_loss_plant_keeps_c_fitted(clean_fit) -> None:
    plant, fit = clean_fit
    assert fit.thermal_variant == "joint_no_loss" and fit.params.k_w == 0.0
    assert fit.params.cooling == pytest.approx(plant.cooling, abs=0.03)
    assert fit.cooling_se is not None and fit.k_w_se is None and fit.thermal_converged


def test_unconverged_thermal_fits_fall_back_and_are_reported(structure_fit, monkeypatch) -> None:
    _, _, (t, run) = structure_fit
    monkeypatch.setattr(identification, "_THERMAL_MAX_NFEV", 1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit = fit_twin(t, run.voltage, run.current, run.speed, run.temperature, run.t_amb, TW)
    assert fit.thermal_variant == "c_fixed_no_loss" and not fit.thermal_converged
