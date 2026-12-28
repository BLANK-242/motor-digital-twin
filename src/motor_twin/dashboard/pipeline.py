"""Data of the dashboard: one test machine of the evaluation, one 1 h run per scenario.

Software simulation, illustrative parameters. The dashboard replays the diagnosis that
``scripts/demo_diagnostic.py`` evaluates, through the slow-channel diagnosis package:

* ``diagnosis.pipeline.build_calibrated_machine``: confirmatory test machine T207 of the
  evaluation (plant drawn at random, twin fitted on a healthy 2 h run, residual statistics and
  quality baselines from 6 healthy 1 h runs; about 1 min, cached by the app);
* ``diagnosis.pipeline.simulate_slow_run``: the 1 h run of a scenario at 1 Hz;
* ``diagnosis.isolation``: the 3-step diagnosis read on the samples received up to the time
  cursor, with the replay's settle window (step 3 names a fault only once the first alarm of
  r_i, r_ω, r_T or r_T* is max(2·T_p, 60 s) old; « indéterminé » until then).

The detector uses the thresholds frozen by the evaluation on the training machines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.isolation import (
    PAIR_CONSISTENT,
    SETTLE_MIN_S,
    SETTLING,
    STEP2,
    STEP3,
    STEP3_RESIDUALS,
    diagnose_prepared,
    prepare_slow_run,
    residual_reports,
)
from motor_twin.diagnosis.pipeline import (
    CalibratedMachine,
    build_calibrated_machine,
    simulate_slow_run,
)
from motor_twin.diagnosis.quality import QualityFailure
from motor_twin.diagnosis.residuals import Calibration, slow_residuals
from motor_twin.diagnosis.runs import (
    LABEL_SENSOR_INCONSISTENT,
    Diagnosis,
    SlowRun,
    label_sensor_faulty,
)
from motor_twin.diagnosis.scenarios import RUN_S, FaultSpec, fault_spec
from motor_twin.models.twin import TwinParams

from .model import RESIDUAL_COLUMNS

__all__ = [
    "DURATION_S",
    "K_SIGMA",
    "MACHINE_SEED",
    "SOURCE",
    "T_P",
    "CalibratedMachine",
    "ChannelView",
    "DiagnosisState",
    "ResidualView",
    "RunView",
    "Scenario",
    "fault_of",
    "prepare_machine",
    "run_view",
    "simulate",
]

DURATION_S = RUN_S  # s, one run
MACHINE_SEED = 207  # confirmatory test machine T207 of scripts/demo_diagnostic.py (never tuned on)
# Frozen by scripts/demo_diagnostic.py on the training machines E101-E103 (no false alarm there,
# then best detection, then shortest median delay): see the log it writes in outputs/.
K_SIGMA = 3.0  # threshold k (-), frozen 2026-12-21 with the random-effects sigma
T_P = 10.0  # persistence T_p (s)
# Residual of the dashboard -> residual of the diagnosis package (r_T and r_T* average the
# residuals of the two winding probes).
SOURCE = {
    "r_i": "r_i",
    "r_w": "r_w",
    "r_T": "r_T_mean",
    "r_Ts": "r_Ts_mean",
    "r_Ts_A": "r_Ts_A",
    "r_Ts_B": "r_Ts_B",
    "d_AB": "d_AB",
}
NO_SIZE = ("stuck", "saturation")  # sensor faults without a magnitude


@dataclass(frozen=True)
class Scenario:
    """What to inject.

    ``family``: "sain", "machine" or "capteur". ``kind``: machine fault ("overload", "friction",
    "cooling") or sensor fault ("offset", "drift", "stuck", "saturation", "noise").
    ``channel``: faulty sensor ("current", "speed", "temp_a", "temp_b"). ``size``: relative
    change for a machine fault; signed offset, or value reached 1 h after the onset for a drift
    (A, rad/s or °C); rms of the added noise; unused for "stuck" and "saturation".
    ``onset_min``: injection time (min). ``seed``: voltage profile and noise of the run.
    """

    family: str = "sain"
    kind: str = "none"
    channel: str | None = None
    size: float = 0.0
    onset_min: float = 20.0
    seed: int = 7


@dataclass(frozen=True)
class ChannelView:
    key: str
    measured: NDArray[np.float64]
    predicted: NDArray[np.float64] | None = None
    predicted_alt: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class ResidualView:
    """Residual r (its unit), normalised z (-), first persistent alarm (s) and its direction
    (+1 high, −1 low, 0 without alarm)."""

    key: str
    r: NDArray[np.float64]
    z: NDArray[np.float64]
    t_alarm: float | None
    direction: int


@dataclass(frozen=True)
class DiagnosisState:
    """The 3-step diagnosis read on the samples up to ``t`` (s).

    ``observed``: "+", "-" or "0" per column of the signature table. ``failures``: (channel,
    check, first instant in s) of the failed quality checks (step 1). ``pair_ok``: step 2 did
    not conclude (also when step 1 concluded first); ``pair_detail`` says what it concluded
    otherwise. ``settle_until``: while step 3 waits for the signature to settle, the instant (s)
    at which it will read it; None otherwise.
    """

    t: float
    label: str
    t_alarm: float | None
    observed: dict[str, str]
    failures: tuple[tuple[str, str, float], ...]
    pair_ok: bool
    pair_detail: str
    settle_until: float | None = None

    @property
    def quality_ok(self) -> bool:
        return not self.failures

    @property
    def settling(self) -> bool:
        return self.settle_until is not None


_PAIR_DETAIL = {
    label_sensor_faulty("temp_a"): "la sonde T_A s’écarte du jumeau",
    label_sensor_faulty("temp_b"): "la sonde T_B s’écarte du jumeau",
}


@dataclass(frozen=True)
class RunView:
    """One run as the dashboard shows it, and the diagnosis replayed at any instant."""

    t: NDArray[np.float64]
    channels: dict[str, ChannelView]
    residuals: dict[str, ResidualView]
    k: float
    t_p: float
    onset_s: float | None
    truth: str
    scenario: Scenario
    twin: TwinParams
    run: SlowRun
    calibration: Calibration
    thermal_variant: str = "joint"

    @property
    def settle_s(self) -> float:
        """Settle window of the replay (s), as ``diagnose_slow`` sets it."""
        return max(2.0 * self.t_p, SETTLE_MIN_S)

    def diagnosis_at(self, t: float) -> DiagnosisState:
        """The diagnosis on the samples received up to t (s): ``diagnose_slow(run, calibration,
        detector, until=t)``, with the quality failures and the settle deadline kept."""
        until = max(float(t), float(self.t[1]))  # the checks need two samples
        prepared = prepare_slow_run(self.run, self.calibration, until)
        detector = PersistentDetector(self.k, self.t_p)
        diagnosis = diagnose_prepared(prepared, self.calibration, detector, None, self.settle_s)
        return self._state(diagnosis, prepared.quality, float(t))

    def _state(
        self, diagnosis: Diagnosis, quality: tuple[QualityFailure, ...], now: float
    ) -> DiagnosisState:
        evidence = diagnosis.evidence
        observed = {c: evidence[SOURCE[c]].replace("−", "-") for c in RESIDUAL_COLUMNS}
        failures = tuple((f.channel, f.check, f.t) for f in quality)
        concluded = not failures and evidence.get(STEP2, PAIR_CONSISTENT) != PAIR_CONSISTENT
        if not concluded:
            detail = ""
        elif diagnosis.label in _PAIR_DETAIL:
            detail = _PAIR_DETAIL[diagnosis.label]
        elif diagnosis.label == LABEL_SENSOR_INCONSISTENT and not self.calibration.pair_accepted:
            detail = "paire refusée à la mise en service : pas d’arbitrage"
        else:
            detail = "écart entre les sondes, le jumeau ne désigne aucune des deux"
        settle_until = None
        if evidence.get(STEP3, "").startswith(SETTLING):
            firsts = [
                a
                for name in STEP3_RESIDUALS
                if (a := self.residuals[_KEY_OF[name]].t_alarm) is not None and a <= now
            ]
            settle_until = min(firsts) + self.settle_s if firsts else None
        return DiagnosisState(
            now,
            diagnosis.label,
            diagnosis.t_alarm,
            observed,
            failures,
            not concluded,
            detail,
            settle_until,
        )


_KEY_OF = {source: key for key, source in SOURCE.items()}


def prepare_machine(seed: int = MACHINE_SEED) -> CalibratedMachine:
    """The machine of ``seed`` with its fitted twin and healthy calibration, named as in the
    evaluation (about 40 s)."""
    return build_calibrated_machine(seed, f"T{seed}")


def fault_of(scenario: Scenario) -> FaultSpec | None:
    """The fault of the scenario with its expected label (None for a healthy run)."""
    if scenario.family == "machine":
        return fault_spec(scenario.kind, None, scenario.size)
    if scenario.family == "capteur":
        size = None if scenario.kind in NO_SIZE else scenario.size
        return fault_spec(scenario.kind, scenario.channel, size)
    return None


def run_view(
    run: SlowRun,
    calibration: Calibration,
    scenario: Scenario,
    twin: TwinParams,
    k: float = K_SIGMA,
    t_p: float = T_P,
    thermal_variant: str = "joint",
) -> RunView:
    """Channels, residuals and alarms of a run. The alarms are searched over the whole run: the
    detector is causal, so an alarm at or before the cursor is the one the replay finds."""
    raw = slow_residuals(run)
    reports = residual_reports(prepare_slow_run(run, calibration), PersistentDetector(k, t_p))
    residuals = {
        key: ResidualView(
            key, raw[src], reports[src].z, reports[src].t_alarm, reports[src].direction or 0
        )
        for key, src in SOURCE.items()
    }
    m, p = run.measured, run.predicted
    channels = {
        "current": ChannelView("current", m["current"], p["current"]),
        "speed": ChannelView("speed", m["speed"], p["speed"]),
        "temp_a": ChannelView("temp_a", m["temp_a"], p["temperature"], p["temp_a_star"]),
        "temp_b": ChannelView("temp_b", m["temp_b"]),
        "voltage": ChannelView("voltage", m["voltage"]),
    }
    return RunView(
        t=np.asarray(run.t, dtype=float),
        channels=channels,
        residuals=residuals,
        k=k,
        t_p=t_p,
        onset_s=run.truth.onset_s,
        truth=run.truth.label,
        scenario=scenario,
        twin=twin,
        run=run,
        calibration=calibration,
        thermal_variant=thermal_variant,
    )


def simulate(machine: CalibratedMachine, scenario: Scenario) -> RunView:
    """Run the machine for 1 h with the scenario's fault, injected at ``onset_min``."""
    spec = fault_of(scenario)
    onset = 60.0 * scenario.onset_min if spec is not None else None
    run = simulate_slow_run(machine, spec, scenario.seed, onset=onset)
    return run_view(
        run,
        machine.calibration,
        scenario,
        machine.machine.twin,
        thermal_variant=machine.machine.thermal_variant,
    )
