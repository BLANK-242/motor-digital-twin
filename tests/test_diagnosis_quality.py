"""Quality checks (step 1): synthetic channels with known noise, stuck and range faults."""

import numpy as np
from diag_synth import synth_run

from motor_twin.diagnosis.quality import (
    QualityBaseline,
    check_quality,
    noise_measure,
)


def test_noise_measure_estimates_the_std_of_first_differences() -> None:
    rng = np.random.default_rng(0)
    sigma = 0.3
    x = rng.normal(0.0, sigma, 5000)
    m = noise_measure(x, 1.0)
    assert np.all(np.isnan(m[:59])) and np.all(np.isfinite(m[59:]))
    # first differences of white noise have std sigma*sqrt(2); a 60-sample median is within ~25 %
    assert abs(np.median(m[59:]) / (sigma * np.sqrt(2)) - 1.0) < 0.05
    assert np.max(m[59:]) < 2.0 * sigma * np.sqrt(2)


def test_noise_measure_ignores_ramps_and_steps() -> None:
    n = np.arange(600, dtype=float)
    ramp = np.asarray(
        np.clip(n - 200, 0, 30) * 2.0, dtype=np.float64
    )  # a 30 s ramp of slope 2 per sample, then flat
    step = np.asarray(10.0 * (n > 300), dtype=np.float64)
    assert np.nanmax(noise_measure(ramp, 1.0)) < 1e-9  # exactly linear pieces: median of d2 = 0
    assert np.nanmax(noise_measure(step, 1.0)) < 1e-9


def test_healthy_synthetic_runs_pass_and_baseline_is_the_worst_healthy_value() -> None:
    runs = [synth_run(s) for s in range(3)]
    base = QualityBaseline.fit(runs)
    assert all(v > 0 for v in base.noise.values())
    assert check_quality(synth_run(10), base) == []


def test_stuck_noise_and_range_are_detected() -> None:
    base = QualityBaseline.fit([synth_run(s) for s in range(3)])
    stuck = check_quality(synth_run(11, onset=1000.0, stuck="current", kind="stuck"), base)
    assert [(f.channel, f.check) for f in stuck] == [("current", "blocage")]
    assert stuck[0].t == 1000.0 + 59.0  # 60 zero differences reached at sample 1059

    # added noise on a probe: 4x the healthy value is exceeded within the first window
    rng = np.random.default_rng(1)
    run = synth_run(12)
    run.measured["temp_a"][1500:] += rng.normal(0.0, 2.0, 3600 - 1500)
    noisy = check_quality(run, base)
    assert [(f.channel, f.check) for f in noisy] == [("temp_a", "bruit")]
    assert 1500 < noisy[0].t < 1700

    hot = synth_run(13)
    hot.measured["temp_b"][2000:] += 200.0
    assert ("temp_b", "plage") in [(f.channel, f.check) for f in check_quality(hot, base)]


def test_adc_saturation_flags_are_reported_with_their_first_instant() -> None:
    base = QualityBaseline.fit([synth_run(s) for s in range(2)])
    run = synth_run(14)
    run.saturated["speed"][700:710] = True
    fails = check_quality(run, base)
    assert [(f.channel, f.check, f.t) for f in fails] == [("speed", "saturation", 700.0)]
