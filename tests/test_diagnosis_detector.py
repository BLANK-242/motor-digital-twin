from __future__ import annotations

import numpy as np
import pytest

from motor_twin.diagnosis.detector import (
    PersistentDetector,
    ResidualStats,
    alarm_onsets,
    sampling_rate,
)
from motor_twin.diagnosis.runs import Diagnosis, GroundTruth, RunOutcome


def test_stats_fit_and_z() -> None:
    stats = ResidualStats.fit([1.0, 2.0, 3.0, 4.0])
    assert stats.mu == pytest.approx(2.5)
    assert stats.sigma == pytest.approx(np.std([1, 2, 3, 4], ddof=1))  # unbiased (ddof = 1)
    assert stats.z([2.5, 2.5 + stats.sigma]) == pytest.approx([0.0, 1.0])
    with pytest.raises(ValueError):
        ResidualStats.fit([1.0, 1.0, 1.0])  # sigma = 0
    with pytest.raises(ValueError):
        ResidualStats(0.0, 0.0)


def test_n_persist() -> None:
    det = PersistentDetector(k=3.0, t_p=30.0)
    assert det.n_persist(1.0) == 30  # T_p * fe
    assert det.n_persist(0.1) == 3  # 30 s at one sample every 10 s
    assert det.n_persist(0.04) == 2  # ceil(1.2)
    assert PersistentDetector(k=3.0, t_p=0.0).n_persist(1.0) == 1  # at least one sample


def test_alarm_needs_m_consecutive_exceedances_both_signs() -> None:
    det = PersistentDetector(k=3.0, t_p=3.0)  # M = 3 at 1 Hz
    z = np.array([0, 4, 4, 0, 4, 4, 4, 4, 0, -5, -5, -5, np.nan, -5])
    alarm = det.alarm(z, 1.0)
    expected = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0]  # NaN breaks the run
    assert alarm.astype(int).tolist() == expected
    assert alarm_onsets(alarm).tolist() == [6, 11]


def test_exactly_k_is_not_an_exceedance() -> None:
    det = PersistentDetector(k=3.0, t_p=0.0)
    assert det.alarm([3.0, -3.0, 3.0001], 1.0).tolist() == [False, False, True]


def test_first_alarm_and_direction() -> None:
    t = np.arange(20.0)
    z = np.zeros(20)
    z[5:8] = 4.0  # positive burst, alarm at t = 7 (M = 3)
    z[12:20] = -6.0  # negative step, alarm at t = 14
    det = PersistentDetector(k=3.0, t_p=3.0)
    assert det.first_alarm(t, z) == 7.0
    assert det.first_alarm(t, z, after=10.0) == 14.0
    assert det.first_alarm(t, np.zeros(20)) is None
    assert det.direction(t, z, 7.0) == 1
    assert det.direction(t, z, 14.0) == -1
    with pytest.raises(ValueError):
        det.direction(t, z, 7.5)  # not an instant of t


def test_sampling_rate() -> None:
    assert sampling_rate([0.0, 10.0, 20.0, 30.0]) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        sampling_rate([0.0, 1.0, 1.0])


def test_run_outcome_delay_and_detection() -> None:
    fault = GroundTruth("surcharge mécanique", kind="overload", onset_s=100.0, size=0.2)
    hit = RunOutcome(fault, Diagnosis("surcharge mécanique", t_alarm=160.0), 3600.0, 100.0)
    assert hit.detected and hit.delay_s == pytest.approx(60.0)
    early = RunOutcome(fault, Diagnosis("sain", t_alarm=50.0), 3600.0, 100.0, false_alarms=1)
    assert not early.detected and early.delay_s is None  # an alarm before the onset is false
    healthy = RunOutcome(GroundTruth("sain"), Diagnosis("sain"), 3600.0, 3600.0)
    assert not healthy.detected
    with pytest.raises(ValueError):
        RunOutcome(fault, Diagnosis("sain"), 3600.0, 4000.0)  # healthy_s > duration_s


def test_diagnosis_container() -> None:
    d = Diagnosis("sain")
    assert d.t_alarm is None and dict(d.evidence) == {}
    with pytest.raises(ValueError):
        Diagnosis("sain", t_alarm=float("nan"))
