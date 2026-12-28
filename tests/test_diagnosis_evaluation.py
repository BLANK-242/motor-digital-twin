"""Evaluation statistics: exact formulas, bootstrap determinism and the ROC choice rule."""

import math

import numpy as np
import pytest

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.evaluation import (
    NON_COMMITTAL,
    Rate,
    RocPoint,
    choose_operating_point,
    clopper_pearson,
    clopper_pearson_upper,
    confusion_matrix,
    delay_stats,
    detection_by_group,
    detection_probability,
    false_alarm_stats,
    garwood,
    roc_grid,
    wrong_attribution,
)
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_UNDETERMINED,
    Diagnosis,
    GroundTruth,
    RunOutcome,
)


def fault(label: str, predicted: str, delay: float | None, kind: str = "overload", fa: int = 0):
    onset = 1000.0
    t_alarm = None if delay is None else onset + delay
    return RunOutcome(
        GroundTruth(label, kind, onset, 0.2),
        Diagnosis(predicted, t_alarm),
        duration_s=3600.0,
        healthy_s=onset,
        false_alarms=fa,
    )


def healthy(fa: int = 0, predicted: str = LABEL_HEALTHY):
    return RunOutcome(
        GroundTruth(LABEL_HEALTHY), Diagnosis(predicted, None), 3600.0, 3600.0, false_alarms=fa
    )


def test_clopper_pearson_exact_values() -> None:
    low, high = clopper_pearson(0, 20)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 20))
    low, high = clopper_pearson(20, 20)
    assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 20))
    assert clopper_pearson_upper(0, 60) == pytest.approx(1 - 0.05 ** (1 / 60))
    assert clopper_pearson_upper(0, 60) == pytest.approx(3 / 60, rel=0.03)  # the "3/n" rule
    assert clopper_pearson_upper(5, 5) == 1.0
    low, high = clopper_pearson(5, 10)  # known table value: 0.1871 to 0.8129
    assert (low, high) == (pytest.approx(0.1871, abs=1e-4), pytest.approx(0.8129, abs=1e-4))
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_garwood_zero_events_and_known_table_values() -> None:
    rate, low, high = garwood(0, 10.0)
    assert (rate, low) == (0.0, 0.0)
    assert high == pytest.approx(-math.log(0.025) / 10.0)
    rate, low, high = garwood(10, 1.0)  # Poisson table: 4.795 to 18.390 for 10 events
    assert (rate, low, high) == (
        10.0,
        pytest.approx(4.795, abs=1e-3),
        pytest.approx(18.39, abs=1e-2),
    )
    with pytest.raises(ValueError):
        garwood(1, 0.0)


def test_detection_probability_and_groups() -> None:
    outcomes = [
        fault(LABEL_OVERLOAD, LABEL_OVERLOAD, 30.0),
        fault(LABEL_OVERLOAD, LABEL_HEALTHY, None),
        fault(LABEL_COOLING, LABEL_COOLING, 100.0, kind="cooling"),
        healthy(),
    ]
    rate = detection_probability(outcomes)
    assert (rate.k, rate.n, rate.value) == (2, 3, pytest.approx(2 / 3))
    assert rate.low < rate.value < rate.high
    groups = detection_by_group(outcomes, lambda truth: truth.kind)
    assert groups["overload"].k == 1 and groups["overload"].n == 2
    assert groups["cooling"] == Rate(1, 1, 1.0, *clopper_pearson(1, 1))
    with pytest.raises(ValueError):
        detection_probability([healthy()])


def test_false_alarm_stats_use_all_fault_free_exposure() -> None:
    outcomes = [healthy(fa=1), healthy(), fault(LABEL_OVERLOAD, LABEL_OVERLOAD, 5.0, fa=1)]
    fa = false_alarm_stats(outcomes)
    assert fa.events == 2
    assert fa.hours == pytest.approx((3600 + 3600 + 1000) / 3600)
    assert fa.per_hour == pytest.approx(2 / fa.hours)
    assert fa.per_hour_low < fa.per_hour < fa.per_hour_high
    assert fa.healthy_runs is not None
    assert (fa.healthy_runs.k, fa.healthy_runs.n) == (1, 2)


def test_delay_stats_are_deterministic_and_exact_for_constant_delays() -> None:
    same = [fault(LABEL_OVERLOAD, LABEL_OVERLOAD, 40.0) for _ in range(10)]
    ds = delay_stats(same)
    assert ds is not None
    assert (ds.median, ds.median_low, ds.median_high) == (40.0, 40.0, 40.0)
    assert ds.p95 == 40.0 and ds.n == 10
    varied = [fault(LABEL_OVERLOAD, LABEL_OVERLOAD, float(d)) for d in range(10, 110, 10)]
    a, b = delay_stats(varied), delay_stats(varied)
    assert a == b and a is not None
    assert a.median == 55.0 and a.median_low <= 55.0 <= a.median_high
    assert a.p95_high <= 100.0
    assert delay_stats([healthy()]) is None


def test_confusion_matrix_and_isolation_rates() -> None:
    outcomes = (
        [fault(LABEL_OVERLOAD, LABEL_OVERLOAD, 10.0) for _ in range(8)]
        + [fault(LABEL_OVERLOAD, LABEL_UNDETERMINED, 10.0) for _ in range(2)]
        + [healthy() for _ in range(5)]
    )
    cm = confusion_matrix(outcomes)
    i = {name: k for k, name in enumerate(cm.labels)}
    assert cm.counts[i[LABEL_OVERLOAD], i[LABEL_OVERLOAD]] == 8
    assert cm.counts[i[LABEL_OVERLOAD], i[LABEL_UNDETERMINED]] == 2
    assert cm.counts[i[LABEL_HEALTHY], i[LABEL_HEALTHY]] == 5
    rate, low, high, n = cm.isolation[LABEL_OVERLOAD]
    assert (rate, n) == (0.8, 10) and low < 0.8 < high
    assert cm.isolation[LABEL_HEALTHY][:3] == (1.0, 1.0, 1.0)
    assert cm.counts.sum() == len(outcomes)


def test_wrong_attribution_treats_indetermine_as_a_missed_isolation() -> None:
    outcomes = [fault(LABEL_OVERLOAD, LABEL_OVERLOAD, 5.0) for _ in range(29)]
    outcomes.append(fault(LABEL_OVERLOAD, LABEL_UNDETERMINED, 5.0))
    outcomes.append(fault(LABEL_OVERLOAD, LABEL_HEALTHY, None))  # not detected: not counted
    wrong, n, rate, upper = wrong_attribution(outcomes)
    assert (wrong, n, rate) == (0, 30, 0.0)
    assert upper == pytest.approx(1 - 0.05 ** (1 / 30))

    outcomes.append(fault(LABEL_OVERLOAD, LABEL_COOLING, 5.0))
    outcomes.append(fault(LABEL_OVERLOAD, LABEL_SENSOR_INCONSISTENT, 5.0))
    assert wrong_attribution(outcomes)[:2] == (2, 32)
    assert wrong_attribution(outcomes, NON_COMMITTAL)[:2] == (1, 32)
    with pytest.raises(ValueError):
        wrong_attribution([healthy()])


def point(k: float, t_p: float, det: float, events: int, delay: float | None) -> RocPoint:
    return RocPoint(
        k, t_p, Rate(round(det * 10), 10, det, 0, 1), events, 10.0, events / 10, 1.0, delay
    )


def test_choice_rule_prefers_zero_false_alarms_then_detection_then_delay() -> None:
    pts = [
        point(3, 10, 1.0, 2, 5.0),  # best detection but false alarms
        point(4, 60, 0.8, 0, 100.0),
        point(5, 10, 0.9, 0, 200.0),
        point(5, 30, 0.9, 0, 50.0),  # ties on detection: smaller median delay wins
    ]
    chosen = choose_operating_point(pts)
    assert (chosen.k, chosen.t_p) == (5, 30)
    # no pair with zero false alarm: the lowest false-alarm rate
    noisy = [point(3, 10, 1.0, 3, 5.0), point(4, 60, 0.7, 1, 100.0), point(5, 60, 0.6, 1, 10.0)]
    assert (choose_operating_point(noisy).k, choose_operating_point(noisy).t_p) == (4, 60)
    with pytest.raises(ValueError):
        choose_operating_point([])


def test_roc_grid_reapplies_the_detector_at_every_grid_point() -> None:
    calls: list[tuple[float, float]] = []

    def score(det: PersistentDetector) -> list[RunOutcome]:
        calls.append((det.k, det.t_p))
        # a stricter detector (larger k) misses the fault and has no false alarm
        strict = det.k >= 4.0
        return [
            fault(LABEL_OVERLOAD, LABEL_OVERLOAD, None if strict else 20.0, fa=0 if strict else 1),
            healthy(),
        ]

    pts = roc_grid(score, ks=(3.0, 4.0), t_ps=(10.0, 60.0))
    assert calls == [(3.0, 10.0), (3.0, 60.0), (4.0, 10.0), (4.0, 60.0)]
    assert [p.detection.value for p in pts] == [1.0, 1.0, 0.0, 0.0]
    assert [p.false_events for p in pts] == [1, 1, 0, 0]
    assert pts[0].median_delay == 20.0 and pts[2].median_delay is None
    assert np.isclose(pts[0].hours, (1000 + 3600) / 3600)
    assert choose_operating_point(pts).k == 4.0  # zero false alarms wins, even with 0 detection
