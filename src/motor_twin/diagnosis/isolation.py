"""The 3-step diagnosis of the slow channels (spec §7.6, D3-D4), software simulation.

1. Sensor quality (``quality.py``): saturation, stuck, abnormal noise, out of range → « capteur
   suspect ».
2. Probe pair (D4): at commissioning the pair is accepted if |μ_AB| ≤ U_AB; at run time the
   persistent detector watches (d_AB − μ_AB)/σ_AB. On alarm the twin arbitrates with the
   normalised r_Ts_A and r_Ts_B over the window that starts at the pair alarm: one probe
   alarmed (persistent |z| > k) and the other with median |z| < k/2 → « capteur défaillant
   (sonde T_A|T_B) », otherwise « incohérence capteurs, source indéterminée ».
3. Signature of the alarmed residuals, each read as "+", "−" or "0" (direction of the mean of z
   over the persistence window that ended in the first alarm):

   * r_i "+" and r_w "−" → surcharge mécanique;
   * r_i alarmed, r_w "0" → capteur défaillant (courant);
   * r_w alarmed, r_i "0" → capteur défaillant (vitesse);
   * r_i and r_w "0", pair-averaged r_T "+" and r_T* "+" → refroidissement dégradé;
   * nothing alarmed → sain; any other pattern → indéterminé.

Offline scoring: a run is diagnosed over all its samples (or those up to ``until``, which lets a
dashboard replay a run); ``after`` ignores alarms before an instant (the fault onset when
scoring, so that earlier false alarms, counted separately, do not hide the fault).
Symbols: z = (r − μ)/σ normalised residual (-); k threshold (-); T_p persistence (s).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from motor_twin.diagnosis.detector import PersistentDetector, alarm_onsets, sampling_rate
from motor_twin.diagnosis.quality import QualityFailure, check_quality
from motor_twin.diagnosis.residuals import RESIDUAL_NAMES, Calibration
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_SENSOR_SUSPECT,
    LABEL_UNDETERMINED,
    Diagnosis,
    GroundTruth,
    RunOutcome,
    SlowRun,
    label_sensor_faulty,
)

__all__ = [
    "PAIR_CONSISTENT",
    "SETTLING",
    "PreparedRun",
    "ResidualReport",
    "diagnose_prepared",
    "diagnose_slow",
    "prepare_slow_run",
    "residual_reports",
    "score_slow_run",
    "score_slow_runs",
    "truncate_run",
]

STEP1, STEP2, STEP3 = "étape 1 (qualité)", "étape 2 (paire de sondes)", "étape 3 (signature)"
_SIGN = {1: "+", -1: "−"}
STEP3_RESIDUALS = ("r_i", "r_w", "r_T_mean", "r_Ts_mean")
SETTLE_MIN_S = 60.0  # s, minimum settle window of a replayed run
# Evidence texts that a reader (the dashboard) tests for: step 2 passed, step 3 still waiting.
PAIR_CONSISTENT = "paire cohérente"
SETTLING = "signature en cours de stabilisation"


def truncate_run(run: SlowRun, until: float) -> SlowRun:
    """The samples of ``run`` with t ≤ ``until`` (s), same truth; at least 2 samples needed."""
    keep = run.t <= until
    if int(np.sum(keep)) < 2:
        raise ValueError(f"fewer than 2 samples up to t = {until}")
    cut = lambda d: {k: np.asarray(v)[keep] for k, v in d.items()}  # noqa: E731
    return SlowRun(
        t=run.t[keep],
        measured=cut(run.measured),
        saturated=cut(run.saturated),
        predicted=cut(run.predicted),
        truth=run.truth,
    )


@dataclass(frozen=True, eq=False)
class PreparedRun:
    """Instants and truth of a run with its normalised residuals and quality failures (all
    independent of the detector), so that a grid of detectors can be applied without recomputing
    them. The measured and predicted channels are not kept (memory)."""

    t: NDArray[np.float64]
    truth: GroundTruth
    z: Mapping[str, NDArray[np.float64]]
    quality: tuple[QualityFailure, ...]


def prepare_slow_run(
    run: SlowRun, calibration: Calibration, until: float | None = None
) -> PreparedRun:
    """Normalise the residuals and run the quality checks (up to ``until`` s if given)."""
    if until is not None:
        run = truncate_run(run, until)
    return PreparedRun(
        run.t, run.truth, calibration.z(run), tuple(check_quality(run, calibration.quality))
    )


@dataclass(frozen=True, eq=False)
class ResidualReport:
    """One residual for display: normalised series z (-), first persistent alarm time (s, None
    if none) and its direction (+1 high, −1 low, None if no alarm)."""

    name: str
    z: NDArray[np.float64]
    t_alarm: float | None
    direction: int | None

    @property
    def state(self) -> str:
        """ "+", "−" or "0"."""
        return "0" if self.direction is None else _SIGN[self.direction]


def residual_reports(
    prepared: PreparedRun, detector: PersistentDetector, after: float | None = None
) -> dict[str, ResidualReport]:
    """Per residual: z, first alarm at or after ``after`` and its direction."""
    t = prepared.t
    out: dict[str, ResidualReport] = {}
    for name in RESIDUAL_NAMES:
        z = prepared.z[name]
        t_a = detector.first_alarm(t, z, after=after)
        d = None if t_a is None else detector.direction(t, z, t_a)
        out[name] = ResidualReport(name, z, t_a, d)
    return out


def _step2(
    prepared: PreparedRun,
    calibration: Calibration,
    detector: PersistentDetector,
    reports: Mapping[str, ResidualReport],
) -> tuple[str | None, str]:
    """Pair check. Returns (label or None if the pair is consistent, trace text)."""
    pair = reports["d_AB"]
    if pair.t_alarm is None:
        return None, PAIR_CONSISTENT
    if not calibration.pair_accepted:
        return LABEL_SENSOR_INCONSISTENT, "paire rejetée à la mise en service : pas d'arbitrage"
    t, t_ab = prepared.t, pair.t_alarm
    window = t >= t_ab
    alarmed: dict[str, bool] = {}
    normal: dict[str, bool] = {}
    for probe in ("A", "B"):
        z = prepared.z[f"r_Ts_{probe}"]
        alarmed[probe] = detector.first_alarm(t, z, after=t_ab) is not None
        normal[probe] = float(np.nanmedian(np.abs(z[window]))) < detector.k / 2
    for bad, good in (("A", "B"), ("B", "A")):
        if alarmed[bad] and normal[good]:
            channel = f"temp_{bad.lower()}"
            return label_sensor_faulty(channel), f"incohérence A/B, le jumeau accuse la sonde {bad}"
    return LABEL_SENSOR_INCONSISTENT, "incohérence A/B, le jumeau ne tranche pas"


def _step3(states: Mapping[str, str]) -> tuple[str, str]:
    si, sw = states["r_i"], states["r_w"]
    if si == "+" and sw == "−":
        return LABEL_OVERLOAD, "r_i + et r_ω − : surcharge mécanique"
    if si != "0" and sw == "0":
        return label_sensor_faulty("current"), "r_i seul : capteur de courant"
    if sw != "0" and si == "0":
        return label_sensor_faulty("speed"), "r_ω seul : capteur de vitesse"
    if si == "0" and sw == "0" and states["r_T_mean"] == "+" and states["r_Ts_mean"] == "+":
        return LABEL_COOLING, "r_i et r_ω normaux, r_T et r_T* + : refroidissement dégradé"
    return LABEL_UNDETERMINED, "signature non reconnue"


def diagnose_prepared(
    prepared: PreparedRun,
    calibration: Calibration,
    detector: PersistentDetector,
    after: float | None = None,
    settle_s: float | None = None,
) -> Diagnosis:
    """The 3-step diagnosis of a prepared run (see the module docstring).

    ``settle_s``: if given, step 3 reads the signature only once the first alarm of the step-3
    residuals is at least ``settle_s`` seconds older than the last sample; before that the label
    is « indéterminé » (see ``diagnose_slow``). None (offline scoring) reads it at once.
    """
    reports = residual_reports(prepared, detector, after)
    quality = [f for f in prepared.quality if after is None or f.t >= after]
    times = [r.t_alarm for r in reports.values() if r.t_alarm is not None]
    times += [f.t for f in quality]
    t_alarm = min(times) if times else None
    evidence: dict[str, str] = {name: rep.state for name, rep in reports.items()}
    if quality:
        evidence[STEP1] = "; ".join(f"{f.channel}: {f.check} (t = {f.t:g} s)" for f in quality)
        evidence[STEP2] = evidence[STEP3] = "non évalué (étape 1 en échec)"
        return Diagnosis(LABEL_SENSOR_SUSPECT, t_alarm, evidence)
    evidence[STEP1] = "capteurs corrects"
    label, text = _step2(prepared, calibration, detector, reports)
    evidence[STEP2] = text
    if label is not None:
        evidence[STEP3] = "non évalué (étape 2 en échec)"
        return Diagnosis(label, t_alarm, evidence)
    if t_alarm is None:
        evidence[STEP3] = "aucun résidu en alarme"
        return Diagnosis(LABEL_HEALTHY, None, evidence)
    firsts = [t for n in STEP3_RESIDUALS if (t := reports[n].t_alarm) is not None]
    if settle_s is not None and firsts:
        age = float(prepared.t[-1]) - min(firsts)
        if age < settle_s:
            evidence[STEP3] = f"{SETTLING} (première alarme il y a {age:g} s < {settle_s:g} s)"
            return Diagnosis(LABEL_UNDETERMINED, t_alarm, evidence)
    label, text = _step3({name: rep.state for name, rep in reports.items()})
    evidence[STEP3] = text
    return Diagnosis(label, t_alarm, evidence)


def diagnose_slow(
    run: SlowRun,
    calibration: Calibration,
    detector: PersistentDetector,
    *,
    after: float | None = None,
    until: float | None = None,
    settle_s: float | None = None,
) -> Diagnosis:
    """Diagnose ``run`` (the samples up to ``until`` s if given, alarms from ``after`` s on).

    Replay rule (settle window): when a run is cut with ``until``, the residuals of a fault do
    not alarm together (e.g. r_i before r_w for an overload), so the signature read right after
    the first alarm can wrongly name a sensor. Then step 3 waits ``settle_s`` seconds after the
    first alarm of r_i, r_w, r_T, r_T* and says « indéterminé » meanwhile. Default
    ``settle_s = max(2·T_p, 60 s)`` when ``until`` is given, none otherwise: the evaluation of
    whole runs (``score_slow_run``) is unchanged. Pass ``settle_s=0`` to disable.
    """
    if settle_s is None and until is not None:
        settle_s = max(2.0 * detector.t_p, SETTLE_MIN_S)
    return diagnose_prepared(
        prepare_slow_run(run, calibration, until), calibration, detector, after, settle_s or None
    )


def _count_false_alarms(
    prepared: PreparedRun, detector: PersistentDetector, onset: float | None
) -> int:
    """Alarm onsets of the union of all residuals' alarms, plus the quality failures, before the
    fault onset (the whole run if healthy)."""
    t = prepared.t
    fe = sampling_rate(t)
    union = np.zeros(t.size, dtype=bool)
    for name in RESIDUAL_NAMES:
        union |= detector.alarm(prepared.z[name], fe)
    starts = t[alarm_onsets(union)]
    limit = np.inf if onset is None else onset
    return int(np.sum(starts < limit)) + sum(1 for f in prepared.quality if f.t < limit)


def score_slow_run(
    prepared: PreparedRun | SlowRun,
    calibration: Calibration,
    detector: PersistentDetector,
    group: str = "",
) -> RunOutcome:
    """Diagnose a run and score it against its truth (``RunOutcome``).

    Fault runs are diagnosed from the fault onset on (``after``); the alarm onsets before the
    onset (all residuals, plus quality failures) are the false alarms.
    """
    prep = (
        prepared if isinstance(prepared, PreparedRun) else prepare_slow_run(prepared, calibration)
    )
    t, truth = prep.t, prep.truth
    onset = truth.onset_s
    diagnosis = diagnose_prepared(prep, calibration, detector, after=onset)
    duration = float(t[-1] - t[0] + 1.0 / sampling_rate(t))
    healthy = duration if onset is None else min(max(onset - float(t[0]), 0.0), duration)
    return RunOutcome(
        truth=truth,
        diagnosis=diagnosis,
        duration_s=duration,
        healthy_s=healthy,
        false_alarms=_count_false_alarms(prep, detector, onset),
        group=group,
    )


def score_slow_runs(
    runs: Sequence[PreparedRun],
    calibration: Calibration,
    detector: PersistentDetector,
    group: str = "",
) -> list[RunOutcome]:
    """``score_slow_run`` for a list of prepared runs of one machine."""
    return [score_slow_run(r, calibration, detector, group) for r in runs]
