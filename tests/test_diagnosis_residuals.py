"""Residuals and the healthy calibration."""

import numpy as np
import pytest
from diag_synth import BASE, synth_run
from scipy.stats import chi2

from motor_twin.diagnosis.residuals import (
    RESIDUAL_NAMES,
    Calibration,
    run_level_stats,
    slow_residuals,
)


def test_residuals_are_measured_minus_predicted() -> None:
    run = synth_run(0)
    res = slow_residuals(run)
    assert set(res) == set(RESIDUAL_NAMES)
    np.testing.assert_allclose(res["r_i"], run.measured["current"] - BASE["current"])
    np.testing.assert_allclose(res["r_w"], run.measured["speed"] - BASE["speed"])
    np.testing.assert_allclose(res["r_T_A"], run.measured["temp_a"] - BASE["temp"])
    np.testing.assert_allclose(res["d_AB"], run.measured["temp_a"] - run.measured["temp_b"])
    np.testing.assert_allclose(res["r_T_mean"], 0.5 * (res["r_T_A"] + res["r_T_B"]))
    np.testing.assert_allclose(res["r_Ts_mean"], 0.5 * (res["r_Ts_A"] + res["r_Ts_B"]))


def test_calibration_pools_the_healthy_runs() -> None:
    runs = [synth_run(s) for s in range(3)]
    cal = Calibration.fit(runs, method="pooled")
    assert cal.sigma_method == "pooled"
    pooled = np.concatenate([slow_residuals(r)["r_i"] for r in runs])
    assert cal.stats["r_i"].mu == pytest.approx(pooled.mean())
    assert cal.stats["r_i"].sigma == pytest.approx(pooled.std(ddof=1))
    assert cal.n_runs == 3 and cal.duration_s == 3 * 3600.0
    # d_AB of two independent probes of sigma 0.2: sigma 0.2*sqrt(2)
    assert cal.sigma_ab == pytest.approx(0.2 * np.sqrt(2), rel=0.05)
    z = cal.z(runs[0])
    assert abs(float(np.mean(np.concatenate([cal.z(r)["r_i"] for r in runs])))) < 1e-9
    assert set(z) == set(RESIDUAL_NAMES)


def test_pair_acceptance_follows_the_budget() -> None:
    runs = [synth_run(s) for s in range(3)]  # the random-effects sigma needs >= 3 runs
    assert Calibration.fit(runs, u_ab=0.5).pair_accepted  # |mu_AB| ~ 0
    assert not Calibration.fit(runs, u_ab=1e-6).pair_accepted
    default = Calibration.fit(runs)
    assert default.u_ab == pytest.approx(0.74, abs=0.01)  # temperature_budget(60, "A")


def test_calibration_rejects_faulty_or_no_runs() -> None:
    with pytest.raises(ValueError):
        Calibration.fit([])
    with pytest.raises(ValueError):
        Calibration.fit([synth_run(0, onset=100.0, d_current=1.0, kind="offset")])


def test_run_level_sigma_matches_the_formula() -> None:
    rng = np.random.default_rng(3)
    runs = [rng.normal(offset, 0.3, 3600) for offset in (-0.4, 0.1, 0.2, 0.5, -0.1, 0.0)]
    stats = run_level_stats(runs)
    means = np.array([r.mean() for r in runs])
    within = np.mean([r.var(ddof=1) for r in runs])
    upper = 5 * means.var(ddof=1) / chi2.ppf(0.05, 5)
    assert stats.mu == pytest.approx(means.mean())
    assert stats.sigma == pytest.approx(np.sqrt(within + upper))


def test_run_offsets_widen_sigma_beyond_the_pooled_estimate() -> None:
    rng = np.random.default_rng(4)
    runs = [rng.normal(offset, 0.3, 3600) for offset in (-0.4, 0.1, 0.2, 0.5, -0.1, 0.0)]
    pooled_sigma = np.concatenate(runs).std(ddof=1)
    assert run_level_stats(runs).sigma > 1.5 * pooled_sigma  # 95 % bound on 6 run means
    same = [rng.normal(0.0, 0.3, 3600) for _ in range(6)]  # no run offset: sigma ~ within
    assert run_level_stats(same).sigma == pytest.approx(0.3, rel=0.05)


def test_random_effects_is_the_default_and_checks_its_inputs() -> None:
    runs = [synth_run(s) for s in range(3)]
    cal = Calibration.fit(runs)
    assert cal.sigma_method == "random_effects"
    assert cal.stats["r_i"].sigma >= Calibration.fit(runs, method="pooled").stats["r_i"].sigma
    with pytest.raises(ValueError, match="at least 3 healthy runs"):
        Calibration.fit(runs[:1])
    with pytest.raises(ValueError, match="at least 3 healthy runs"):
        Calibration.fit(runs[:2])  # factor (n - 1)/chi2 = 254: refused
    with pytest.raises(ValueError, match="method must be one of"):
        Calibration.fit(runs, method="median")
