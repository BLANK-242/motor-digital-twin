"""The 3-step diagnosis on synthetic runs with known shifts (sigma_i 0.1 A, sigma_w 0.5 rad/s,
sigma_T 0.2 degC), so every expected label follows from the rules, not from a simulation."""

from typing import Any

import numpy as np
import pytest
from diag_synth import synth_run

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.isolation import (
    STEP1,
    STEP3,
    diagnose_slow,
    prepare_slow_run,
    residual_reports,
    score_slow_run,
    truncate_run,
)
from motor_twin.diagnosis.residuals import Calibration
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_SENSOR_SUSPECT,
    LABEL_UNDETERMINED,
    label_sensor_faulty,
)

DET = PersistentDetector(4.0, 30.0)
ONSET = 1500.0


@pytest.fixture(scope="module")
def cal() -> Calibration:
    return Calibration.fit([synth_run(s) for s in range(4)])


def diag(cal: Calibration, **shift: Any):
    run = synth_run(50, onset=ONSET, kind="x", **shift)
    return diagnose_slow(run, cal, DET, after=ONSET)


def test_healthy_run_is_sain_without_alarm(cal: Calibration) -> None:
    d = diagnose_slow(synth_run(60), cal, DET)
    assert d.label == LABEL_HEALTHY and d.t_alarm is None
    assert set(d.evidence.values()) >= {"0"}
    assert d.evidence[STEP1] == "capteurs corrects"


def test_overload_signature(cal: Calibration) -> None:
    d = diag(cal, d_current=+1.0, d_speed=-5.0, d_temp_a=+2.0, d_temp_b=+2.0)
    assert d.label == LABEL_OVERLOAD
    assert d.evidence["r_i"] == "+" and d.evidence["r_w"] == "−"
    assert d.t_alarm is not None and ONSET <= d.t_alarm <= ONSET + 40


def test_one_sided_current_and_speed_faults_name_their_sensor(cal: Calibration) -> None:
    assert diag(cal, d_current=-1.0).label == label_sensor_faulty("current")
    assert diag(cal, d_speed=+5.0).label == label_sensor_faulty("speed")


def test_degraded_cooling_needs_both_temperature_residuals(cal: Calibration) -> None:
    d = diag(cal, d_temp_a=+2.0, d_temp_b=+2.0)
    assert d.label == LABEL_COOLING
    assert d.evidence["r_T_mean"] == "+" and d.evidence["r_Ts_mean"] == "+"
    # colder than predicted is not a cooling fault
    assert diag(cal, d_temp_a=-2.0, d_temp_b=-2.0).label == LABEL_UNDETERMINED


def test_probe_pair_arbitration(cal: Calibration) -> None:
    assert diag(cal, d_temp_a=+4.0).label == label_sensor_faulty("temp_a")
    assert diag(cal, d_temp_b=-4.0).label == label_sensor_faulty("temp_b")
    # both probes move apart in opposite directions: the twin cannot tell which one is wrong
    assert diag(cal, d_temp_a=+4.0, d_temp_b=-4.0).label == LABEL_SENSOR_INCONSISTENT


def test_pair_rejected_at_commissioning_gives_no_arbitration() -> None:
    bad = Calibration.fit([synth_run(s) for s in range(2)], u_ab=1e-6, method="pooled")
    assert diag(bad, d_temp_a=+4.0).label == LABEL_SENSOR_INCONSISTENT


def test_quality_failure_gives_capteur_suspect(cal: Calibration) -> None:
    run = synth_run(70, onset=ONSET, stuck="speed", kind="stuck")
    d = diagnose_slow(run, cal, DET, after=ONSET)
    assert d.label == LABEL_SENSOR_SUSPECT
    assert "speed" in d.evidence[STEP1] and "blocage" in d.evidence[STEP1]


def test_truncated_run_only_sees_the_samples_before_the_cut(cal: Calibration) -> None:
    run = synth_run(80, onset=ONSET, d_current=+1.0, d_speed=-5.0, kind="x")
    before = diagnose_slow(run, cal, DET, until=ONSET - 10)
    after = diagnose_slow(run, cal, DET, until=ONSET + 100)
    assert before.label == LABEL_HEALTHY and after.label == LABEL_OVERLOAD
    assert truncate_run(run, 99.0).t[-1] == 99.0
    with pytest.raises(ValueError):
        truncate_run(run, 0.0)


def test_residual_reports_give_z_first_alarm_and_direction(cal: Calibration) -> None:
    run = synth_run(90, onset=ONSET, d_current=-1.0, kind="x")
    reports = residual_reports(prepare_slow_run(run, cal), DET, after=ONSET)
    r = reports["r_i"]
    assert r.direction == -1 and r.state == "−"
    assert r.t_alarm is not None and r.t_alarm == pytest.approx(ONSET + 29.0, abs=15.0)
    assert r.z.shape == run.t.shape and r.z[-1] < -4.0
    assert reports["r_w"].state == "0" and reports["r_w"].t_alarm is None


def test_scoring_counts_false_alarms_before_the_onset_only(cal: Calibration) -> None:
    run = synth_run(100, onset=ONSET, d_current=+1.0, d_speed=-5.0, kind="x", label=LABEL_OVERLOAD)
    run.measured["current"][300:340] += 5.0  # a 40 s excursion well before the onset
    out = score_slow_run(run, cal, DET, group="g")
    assert out.false_alarms == 1 and out.group == "g"
    assert out.healthy_s == ONSET and out.duration_s == 3600.0
    assert out.detected and out.delay_s is not None and out.delay_s < 40
    assert out.diagnosis.label == LABEL_OVERLOAD

    healthy = score_slow_run(synth_run(101), cal, DET)
    assert healthy.false_alarms == 0 and healthy.healthy_s == 3600.0 and not healthy.detected


def test_longer_persistence_removes_the_short_excursion(cal: Calibration) -> None:
    run = synth_run(110)
    run.measured["current"][300:340] += 5.0
    assert score_slow_run(run, cal, PersistentDetector(4.0, 30.0)).false_alarms == 1
    assert score_slow_run(run, cal, PersistentDetector(4.0, 60.0)).false_alarms == 0
    assert np.isfinite(score_slow_run(run, cal, PersistentDetector(4.0, 30.0)).duration_s)


def test_replay_waits_for_the_settle_window_before_reading_the_signature(
    cal: Calibration,
) -> None:
    # r_i alarms at ~1530 s, r_w only at ~1630 s: read at once, the cut run names the current sensor
    run = synth_run(120, onset=ONSET, d_current=+1.0, kind="x")
    run.measured["speed"][1600:] -= 5.0
    naive = diagnose_slow(run, cal, DET, until=1560.0, settle_s=0)
    assert naive.label == label_sensor_faulty("current")
    settled = diagnose_slow(run, cal, DET, until=1560.0)  # default max(2 T_p, 60 s) = 60 s
    assert settled.label == LABEL_UNDETERMINED and "stabilisation" in settled.evidence[STEP3]
    assert settled.t_alarm == naive.t_alarm  # the alarm itself is reported at once
    assert diagnose_slow(run, cal, DET, until=1900.0).label == LABEL_OVERLOAD
    assert diagnose_slow(run, cal, DET).label == LABEL_OVERLOAD  # whole-run scoring unchanged
