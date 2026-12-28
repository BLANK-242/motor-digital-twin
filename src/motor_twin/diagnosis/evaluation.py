"""Evaluation protocol of spec §7.0 D5, generic over ``RunOutcome`` (slow and vibration runs).

Quantities and their uncertainty (95 % unless stated):

* detection probability = detected fault runs / fault runs, with its Clopper-Pearson interval;
* false alarms per hour = Σ false alarms / Σ fault-free hours, with the exact Poisson (Garwood)
  interval; assumptions: alarm onsets are independent events at a constant rate (checked only
  by the fraction below; clustered alarms make the interval too narrow);
* fraction of healthy runs with at least one false alarm (per recording), Clopper-Pearson;
* detection delay: median and 95th percentile of the detected fault runs, with a run-level
  percentile bootstrap interval (resampling the detected runs, fixed seed);
* confusion matrix true label → predicted label, per-class correct-isolation rate with a
  bootstrap interval (resampling the runs of the class);
* wrong-attribution rate among detected fault runs, with the one-sided 95 % Clopper-Pearson
  upper bound (1 − 0.05^(1/n) when 0 wrong, about 3/n);
* ROC over a grid of (k, T_p) on training runs only and a choice rule (``choose_operating_point``).

Runs are treated as independent: the machine-to-machine variability (few machines) is NOT
captured by these intervals. Symbols: k threshold (units of σ); T_p persistence (s).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta, chi2

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.runs import (
    LABEL_HEALTHY,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_UNDETERMINED,
    GroundTruth,
    RunOutcome,
)

__all__ = [
    "K_GRID",
    "N_BOOT",
    "NON_COMMITTAL",
    "TP_GRID",
    "ConfusionMatrix",
    "DelayStats",
    "FalseAlarmStats",
    "Rate",
    "RocPoint",
    "choose_operating_point",
    "clopper_pearson",
    "clopper_pearson_upper",
    "confusion_matrix",
    "delay_stats",
    "detection_by_group",
    "detection_probability",
    "false_alarm_stats",
    "garwood",
    "label_counts",
    "roc_grid",
    "wrong_attribution",
]

K_GRID = (3.0, 3.5, 4.0, 4.5, 5.0)
TP_GRID = (10.0, 30.0, 60.0, 120.0, 300.0)  # s
N_BOOT = 2000
SEED = 20261202


@dataclass(frozen=True)
class Rate:
    """A proportion k/n with a confidence interval [low, high] (all dimensionless)."""

    k: int
    n: int
    value: float
    low: float
    high: float


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 − alpha) interval of a binomial proportion k/n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k = {k}, n = {n}")
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 − alpha) upper bound of k/n; 1 − alpha^(1/n) when k = 0."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k = {k}, n = {n}")
    return 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def garwood(events: int, exposure_h: float, alpha: float = 0.05) -> tuple[float, float, float]:
    """Poisson rate (events per hour) with its exact two-sided interval: (rate, low, high).

    low = χ²(α/2; 2k)/2/T and high = χ²(1 − α/2; 2k + 2)/2/T, k events over T hours; for k = 0
    the upper bound is −ln(α/2)/T.
    """
    if events < 0 or not (math.isfinite(exposure_h) and exposure_h > 0):
        raise ValueError("need events >= 0 and a finite exposure > 0")
    low = 0.0 if events == 0 else float(chi2.ppf(alpha / 2, 2 * events)) / 2.0
    high = float(chi2.ppf(1 - alpha / 2, 2 * events + 2)) / 2.0
    return events / exposure_h, low / exposure_h, high / exposure_h


def _rate(k: int, n: int) -> Rate:
    low, high = clopper_pearson(k, n)
    return Rate(k, n, k / n, low, high)


def _fault_runs(outcomes: Sequence[RunOutcome]) -> list[RunOutcome]:
    return [o for o in outcomes if o.truth.kind != "none"]


def detection_probability(outcomes: Sequence[RunOutcome]) -> Rate:
    """Detected fault runs over fault runs (``ValueError`` if there is no fault run)."""
    faults = _fault_runs(outcomes)
    if not faults:
        raise ValueError("no fault run")
    return _rate(sum(o.detected for o in faults), len(faults))


def detection_by_group(
    outcomes: Sequence[RunOutcome], key: Callable[[GroundTruth], Hashable]
) -> dict[Hashable, Rate]:
    """Detection probability per group of fault runs, e.g. per (family, size bin)."""
    groups: dict[Hashable, list[RunOutcome]] = {}
    for o in _fault_runs(outcomes):
        groups.setdefault(key(o.truth), []).append(o)
    return {g: detection_probability(runs) for g, runs in groups.items()}


@dataclass(frozen=True)
class FalseAlarmStats:
    """False alarms: count, fault-free hours, rate per hour with Garwood interval, and the
    fraction of healthy runs with at least one false alarm."""

    events: int
    hours: float
    per_hour: float
    per_hour_low: float
    per_hour_high: float
    healthy_runs: Rate | None


def false_alarm_stats(outcomes: Sequence[RunOutcome]) -> FalseAlarmStats:
    """False-alarm rate per hour over ALL fault-free exposure (healthy runs and the part of the
    fault runs before the onset), and the per-recording fraction over the healthy runs."""
    events = sum(o.false_alarms for o in outcomes)
    hours = sum(o.healthy_s for o in outcomes) / 3600.0
    rate, low, high = garwood(events, hours)
    healthy = [o for o in outcomes if o.truth.kind == "none"]
    per_run = _rate(sum(o.false_alarms > 0 for o in healthy), len(healthy)) if healthy else None
    return FalseAlarmStats(events, hours, rate, low, high, per_run)


@dataclass(frozen=True)
class DelayStats:
    """Delay (s) of the detected fault runs: median and 95th percentile with bootstrap intervals."""

    n: int
    median: float
    median_low: float
    median_high: float
    p95: float
    p95_low: float
    p95_high: float


def delay_stats(
    outcomes: Sequence[RunOutcome], n_boot: int = N_BOOT, seed: int = SEED
) -> DelayStats | None:
    """Median and 95th percentile of the detection delays with run-level bootstrap 95 % intervals
    (percentile method, ``n_boot`` resamples of the detected runs, fixed ``seed``); None if no
    run was detected."""
    delays = np.array([o.delay_s for o in outcomes if o.delay_s is not None], dtype=float)
    if delays.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delays.size, size=(n_boot, delays.size))
    boot = delays[idx]
    med = np.median(boot, axis=1)
    p95 = np.percentile(boot, 95, axis=1)
    lo, hi = 2.5, 97.5
    return DelayStats(
        n=int(delays.size),
        median=float(np.median(delays)),
        median_low=float(np.percentile(med, lo)),
        median_high=float(np.percentile(med, hi)),
        p95=float(np.percentile(delays, 95)),
        p95_low=float(np.percentile(p95, lo)),
        p95_high=float(np.percentile(p95, hi)),
    )


@dataclass(frozen=True)
class ConfusionMatrix:
    """Rows: true labels; columns: predicted labels; ``counts[i, j]`` runs.

    ``isolation[label]`` = (rate, low, high, n): fraction of the runs of that true label whose
    predicted label is the same, with a bootstrap 95 % interval (resampling the class's runs).
    """

    labels: tuple[str, ...]
    counts: NDArray[np.int64]
    isolation: dict[str, tuple[float, float, float, int]]


def confusion_matrix(
    outcomes: Sequence[RunOutcome],
    labels: Sequence[str] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> ConfusionMatrix:
    """Confusion matrix with « indéterminé » and « sain » among the predicted labels."""
    if labels is None:
        names = {o.truth.label for o in outcomes} | {o.diagnosis.label for o in outcomes}
        names |= {LABEL_UNDETERMINED, LABEL_HEALTHY}
        labels = sorted(names)
    labs = tuple(labels)
    pos = {name: i for i, name in enumerate(labs)}
    counts = np.zeros((len(labs), len(labs)), dtype=np.int64)
    ok: dict[str, list[bool]] = {}
    for o in outcomes:
        counts[pos[o.truth.label], pos[o.diagnosis.label]] += 1
        ok.setdefault(o.truth.label, []).append(o.diagnosis.label == o.truth.label)
    rng = np.random.default_rng(seed)
    iso: dict[str, tuple[float, float, float, int]] = {}
    for name, flags in ok.items():
        arr = np.array(flags, dtype=float)
        boot = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
        iso[name] = (
            float(arr.mean()),
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
            int(arr.size),
        )
    return ConfusionMatrix(labs, counts, iso)


def wrong_attribution(
    outcomes: Sequence[RunOutcome],
    abstain: Sequence[str] = (LABEL_UNDETERMINED,),
) -> tuple[int, int, float, float]:
    """Wrong attributions among detected fault runs: (wrong, detected, rate, upper bound).

    A run is wrong if its predicted label differs from the truth and is not in ``abstain``
    (default « indéterminé »: a missed isolation, not an error; add
    ``LABEL_SENSOR_INCONSISTENT`` to also treat « incohérence capteurs » as an abstention).
    The bound is the one-sided 95 % Clopper-Pearson upper bound of the rate.
    """
    detected = [o for o in _fault_runs(outcomes) if o.detected]
    if not detected:
        raise ValueError("no detected fault run")
    wrong = sum(
        o.diagnosis.label != o.truth.label and o.diagnosis.label not in abstain for o in detected
    )
    return wrong, len(detected), wrong / len(detected), clopper_pearson_upper(wrong, len(detected))


NON_COMMITTAL = (LABEL_UNDETERMINED, LABEL_SENSOR_INCONSISTENT)
"""Predicted labels that do not name a cause (use as ``abstain`` of ``wrong_attribution``)."""


@dataclass(frozen=True)
class RocPoint:
    """One (k, T_p) of the grid: detection probability and false alarms on the given runs."""

    k: float
    t_p: float
    detection: Rate
    false_events: int
    hours: float
    false_per_hour: float
    false_per_hour_high: float
    median_delay: float | None


def roc_grid(
    score: Callable[[PersistentDetector], Sequence[RunOutcome]],
    ks: Sequence[float] = K_GRID,
    t_ps: Sequence[float] = TP_GRID,
) -> list[RocPoint]:
    """Apply the detector at every grid point; ``score(detector)`` returns the runs' outcomes
    (the residuals are computed once outside, only the persistence rule is re-applied)."""
    points = []
    for k in ks:
        for t_p in t_ps:
            outcomes = score(PersistentDetector(k, t_p))
            fa = false_alarm_stats(outcomes)
            delays = [o.delay_s for o in outcomes if o.delay_s is not None]
            points.append(
                RocPoint(
                    k=k,
                    t_p=t_p,
                    detection=detection_probability(outcomes),
                    false_events=fa.events,
                    hours=fa.hours,
                    false_per_hour=fa.per_hour,
                    false_per_hour_high=fa.per_hour_high,
                    median_delay=float(np.median(delays)) if delays else None,
                )
            )
    return points


def choose_operating_point(points: Sequence[RocPoint]) -> RocPoint:
    """Choice rule: among the pairs with zero false alarm on the (training) runs, the highest
    detection probability, ties broken by the smaller median delay; if no pair has zero false
    alarm, the lowest false-alarm rate (then the highest detection probability)."""
    if not points:
        raise ValueError("no ROC point")
    inf = math.inf
    clean = [p for p in points if p.false_events == 0]
    if clean:
        return min(
            clean,
            key=lambda p: (
                -p.detection.value,
                inf if p.median_delay is None else p.median_delay,
                p.k,
                p.t_p,
            ),
        )
    return min(points, key=lambda p: (p.false_per_hour, -p.detection.value, p.k, p.t_p))


def label_counts(outcomes: Sequence[RunOutcome]) -> Counter[str]:
    """Number of runs per predicted label (for quick prints)."""
    return Counter(o.diagnosis.label for o in outcomes)
