"""Vibration diagnosis (diagnostic vibratoire): software simulation, illustrative values.

Chain of this module (simulation logicielle)::

    machine draw + speed profile + fault -> acceleration on a fine grid (m/s^2)
      -> accelerometer chain (anti-aliasing, sampling at fe, noise, 16-bit ADC)
      -> one snapshot every ``period_s`` seconds -> features (VIBRATION_FEATURES)
      -> normalised residuals z of six states -> persistent detector -> label

Snapshot choice (chosen, not from a datasheet): ``snapshot_s`` = 1 s every ``period_s`` = 60 s
over ``duration_s`` = 3600 s, i.e. 60 snapshots per run, fe = 12 kHz. One snapshot has
N = fe * snapshot_s = 12000 samples, so the frequency resolution is delta_f = fe/N = 1 Hz
(fe: sampling frequency (Hz); N: number of samples). The slow period keeps the simulation cheap
and stands for a periodic recording, not a continuous stream.

Residuals, and what the twin does NOT know (spec §7.0, D2 and D3):

* ``r_1x`` is a PHYSICS residual: the twin (1-DOF rotor, ``models.twin``) predicts the 1x
  velocity amplitude at the MEASURED speed. Its healthy spread comes from the machine-to-machine
  unbalance draw. It is normalised as the relative residual (v1x - v1x_hat) / v1x_hat
  (dimensionless), because the healthy error scales with the predicted amplitude, which itself
  changes with speed by a factor of about 4 over the operating range (v ~ omega^3 below the
  resonance). Symbols: v1x: measured 1x velocity amplitude (mm/s peak); v1x_hat: twin
  prediction (mm/s peak).
* The 2x and 3x lines and the three envelope-spectrum amplitudes (BPFO, BPFI, BSF) have NO
  physics in the twin: the twin models neither misalignment nor bearing impacts. Their reference
  is a healthy BASELINE LEARNED FROM DATA: the log of the amplitude is fitted by a straight line
  in log(speed) on healthy training runs (log-log fit), and the residual (log amplitude minus
  the fit) is normalised by its healthy standard deviation. The report must say so. Symbols:
  a: amplitude (m/s^2 peak); omega: measured speed (rad/s); z: normalised residual (-).

All simulation parameters are ILLUSTRATIVE (chosen), including the bearing geometry
(N_b = 7, d = 8 mm, D = 40 mm, phi = 0: NOT a datasheet), the resonance, the fault sizes and
the noise of the vibration channel (the accelerometer noise density is the IIS3DWB's verified
value, see ``acquisition.sensors``).

Amplitude convention: spectra are PEAK amplitudes; ``rms`` and ``kurtosis`` come from the samples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from motor_twin.acquisition.chain import AcquisitionChain
from motor_twin.acquisition.sensors import accelerometer_chain, encoder_speed_resolution
from motor_twin.diagnosis.detector import (
    PersistentDetector,
    ResidualStats,
    alarm_onsets,
    sampling_rate,
)
from motor_twin.diagnosis.runs import (
    LABEL_HEALTHY,
    LABEL_MISALIGNMENT,
    LABEL_UNBALANCE,
    LABEL_UNDETERMINED,
    VIBRATION_FEATURES,
    Diagnosis,
    GroundTruth,
    RunOutcome,
    VibrationRun,
    label_bearing,
)
from motor_twin.models.twin import ILLUSTRATIVE_TWIN, TwinParams, predict_1x_velocity
from motor_twin.models.vibration_faults import (
    bearing_impacts,
    misalignment_acceleration,
    unbalance_acceleration,
)
from motor_twin.signal.bearing import BearingGeometry, fault_frequencies
from motor_twin.signal.envelope import envelope_spectrum
from motor_twin.signal.indicators import kurtosis, line_amplitude, rms
from motor_twin.signal.spectrum import single_sided_spectrum

__all__ = [
    "BEARING_KINDS",
    "STATES",
    "VibrationBaseline",
    "VibrationScenario",
    "diagnose_vibration",
    "snapshot_features",
    "simulate_vibration_run",
    "vibration_outcome",
]

# --- Illustrative settings (chosen, NOT datasheet values) ----------------------------------
FE = 12_000.0  # sampling frequency fe (Hz)
# Fine grid standing for continuous time (Hz): M = 8, exactly 20*fc with fc = 4.8 kHz (the
# coarsest grid the chain accepts; the simulated filter is then 0.8 % off the analog one).
FS_ANALOG = 96_000.0
SNAPSHOT_S = 1.0  # length of one snapshot (s): delta_f = 1 Hz
PERIOD_S = 60.0  # one snapshot every PERIOD_S seconds
DURATION_S = 3600.0  # duration of a run (s): 60 snapshots
T_TRANSIENT_S = 0.03  # simulated then dropped: start-up of the anti-aliasing filter (s)
SPEED_RANGE = (100.0, 170.0)  # operating points (rad/s), i.e. fr = 15.9 to 27.1 Hz
SPEED_HOLD_SNAPSHOTS = (5, 20)  # a speed level is held for 5 to 20 snapshots
ENCODER_PPR = 600  # encoder pulses per revolution (E6B2-CWZ6C-600 preset)
ENCODER_GATE_S = 0.1  # pulse-counting gate time (s), chosen
UNBALANCE_SPREAD = 0.10  # machine unbalance m_u*e drawn uniformly in +/-10 % around the twin's
HEALTHY_HARMONIC = 0.003  # healthy 2x and 3x lines at 157 rad/s (m/s^2 peak), x U(0.5, 1.5)
HEALTHY_HARMONIC_SPEED = 157.0  # reference speed of HEALTHY_HARMONIC (rad/s), scaling in omega^2
MISALIGNMENT_RATIO_3X = 0.5  # a3 = 0.5*a2 for an injected misalignment (-)
GEOMETRY = BearingGeometry(n_balls=7, ball_diameter=8.0, pitch_diameter=40.0, contact_angle_deg=0.0)
F_RES = 3_200.0  # structural resonance (Hz), machine draw +/-5 %
F_RES_SPREAD = 0.05
ZETA_RES = 0.05  # resonance damping ratio (-)
BAND_RELATIVE = (0.6875, 1.3125)  # envelope band as a fraction of f_res: 2200 to 4200 Hz at 3200 Hz
IMPACT_JITTER = 0.01  # random slip of impacts (fraction of the period)
BPFI_MODULATION = 0.5  # load-zone modulation of the inner-race impacts (-)
TOL_BINS = 2  # half-width of the 1x, 2x, 3x line search (bins)
ENV_TOL_RELATIVE = 0.02  # +/-2 % search around a bearing frequency (at least one bin)
# --------------------------------------------------------------------------------------------

BEARING_KINDS = ("BPFO", "BPFI", "BSF")
FAULT_KINDS = ("none", "unbalance", "misalignment", "bearing")
STATES = ("r1x", "a2x", "a3x", "env_bpfo", "env_bpfi", "env_bsf")
"""Six normalised residuals read by the diagnosis: r_1x (physics) and five data-baseline ones."""
_LOG_STATES = {
    "a2x": "a2x",
    "a3x": "a3x",
    "env_bpfo": "env_bpfo",
    "env_bpfi": "env_bpfi",
    "env_bsf": "env_bsf",
}
_AMPLITUDE_FLOOR = 1e-12  # keeps log() finite (m/s^2)
_CHAIN: AcquisitionChain = accelerometer_chain(FE)  # IIS3DWB preset: fc = min(6.3 kHz, 0.4 fe)


@dataclass(frozen=True)
class VibrationScenario:
    """What to simulate (all values illustrative).

    Attributes:
        machine_seed: draws the machine (unbalance mass, healthy harmonics, resonance).
        profile_seed: draws the speed profile and the noise of this run.
        fault_kind: "none", "unbalance", "misalignment" or "bearing".
        bearing_kind: "BPFO", "BPFI" or "BSF" (required for a bearing fault).
        size: fault magnitude: relative increase of the unbalance m_u*e (-); misalignment peak
            2x acceleration a2 (m/s^2, a3 = a2/2); bearing impact amplitude (m/s^2).
        onset_s: fault onset (s); snapshots at t >= onset are faulty.
        duration_s, period_s, snapshot_s: run length, snapshot period and snapshot length (s).
    """

    machine_seed: int
    profile_seed: int
    fault_kind: str = "none"
    bearing_kind: str | None = None
    size: float = 0.0
    onset_s: float | None = None
    duration_s: float = DURATION_S
    period_s: float = PERIOD_S
    snapshot_s: float = SNAPSHOT_S

    def __post_init__(self) -> None:
        if self.fault_kind not in FAULT_KINDS:
            raise ValueError(f"fault_kind must be one of {FAULT_KINDS}, got {self.fault_kind!r}")
        if self.fault_kind == "bearing" and self.bearing_kind not in BEARING_KINDS:
            raise ValueError(f"a bearing fault needs bearing_kind in {BEARING_KINDS}")
        if (self.fault_kind == "none") != (self.onset_s is None):
            raise ValueError("a healthy run has no onset, and a fault has one")
        if self.fault_kind != "none" and not (math.isfinite(self.size) and self.size > 0):
            raise ValueError("size must be finite and > 0 for a fault")
        if not (self.snapshot_s > 0 and self.period_s >= self.snapshot_s):
            raise ValueError("need 0 < snapshot_s <= period_s")
        if not self.duration_s >= 2 * self.period_s:
            raise ValueError("duration_s must hold at least 2 snapshots")


def _machine(machine_seed: int) -> tuple[float, float, float, float]:
    """Machine draw: (unbalance factor, healthy a2 scale, healthy a3 scale, f_res in Hz)."""
    rng = np.random.default_rng([machine_seed, 7])
    unbalance = 1.0 + rng.uniform(-UNBALANCE_SPREAD, UNBALANCE_SPREAD)
    a2 = HEALTHY_HARMONIC * rng.uniform(0.5, 1.5)
    a3 = HEALTHY_HARMONIC * rng.uniform(0.5, 1.5)
    f_res = F_RES * (1.0 + rng.uniform(-F_RES_SPREAD, F_RES_SPREAD))
    return float(unbalance), float(a2), float(a3), float(f_res)


def _speed_profile(rng: np.random.Generator, n_snapshots: int) -> NDArray[np.float64]:
    """True speed (rad/s) per snapshot: piecewise constant levels held 5 to 20 snapshots."""
    out = np.empty(n_snapshots)
    i = 0
    while i < n_snapshots:
        hold = int(rng.integers(SPEED_HOLD_SNAPSHOTS[0], SPEED_HOLD_SNAPSHOTS[1] + 1))
        out[i : i + hold] = rng.uniform(*SPEED_RANGE)
        i += hold
    return out


def snapshot_features(
    x: NDArray[np.float64], speed_measured: float, env_band: tuple[float, float]
) -> dict[str, float]:
    """Features of one snapshot of acceleration x (m/s^2) read at the MEASURED speed (rad/s)."""
    fr = speed_measured / (2.0 * math.pi)  # Hz
    # Flat-top window: scalloping loss < 0.01 dB, so a line off a bin keeps its amplitude.
    f, amp = single_sided_spectrum(x, FE, "flattop")
    df = FE / x.size
    tol = TOL_BINS * df
    out = {
        "v1x_mm_s": 1e3 * line_amplitude(f, amp, fr, tol) / (2.0 * math.pi * fr),
        "a2x": line_amplitude(f, amp, 2.0 * fr, tol),
        "a3x": line_amplitude(f, amp, 3.0 * fr, tol),
    }
    fe_freq, env_amp = envelope_spectrum(x, FE, env_band)
    freqs = fault_frequencies(GEOMETRY, fr)
    for name, f0 in (("env_bpfo", freqs.bpfo), ("env_bpfi", freqs.bpfi), ("env_bsf", freqs.bsf)):
        out[name] = line_amplitude(fe_freq, env_amp, f0, max(ENV_TOL_RELATIVE * f0, df))
    out["rms"] = rms(x)
    out["kurtosis"] = kurtosis(x)
    return out


def simulate_vibration_run(
    scenario: VibrationScenario, twin: TwinParams = ILLUSTRATIVE_TWIN
) -> VibrationRun:
    """Simulate one run (simulation logicielle) and return its per-snapshot features.

    The machine's true unbalance mass differs from the twin's by up to +/-10 %. The twin's
    prediction uses the nominal parameters ``twin`` and the encoder-measured speed. Acceleration
    (m/s^2) per snapshot = 1x unbalance + healthy 2x/3x lines (+ misalignment 2x/3x) (+ bearing
    impacts at the fault frequency of the TRUE speed) + sensor noise, through the accelerometer
    chain. Features are read at the measured speed.
    """
    sc = scenario
    unbalance_factor, a2_h, a3_h, f_res = _machine(sc.machine_seed)
    rng = np.random.default_rng([sc.machine_seed, sc.profile_seed, 11])
    n_snap = int(sc.duration_s // sc.period_s)
    # Snapshot start instants (s): P, 2P, ..., nP.
    t_snap = np.asarray((np.arange(n_snap) + 1) * sc.period_s, dtype=np.float64)
    speed_true = _speed_profile(rng, n_snap)
    step = encoder_speed_resolution(ENCODER_PPR, ENCODER_GATE_S)  # rad/s
    speed_meas = np.round(speed_true / step) * step

    base = replace(twin.rotor, m_u=twin.rotor.m_u * unbalance_factor)
    faulty_rotor = base
    if sc.fault_kind == "unbalance":
        faulty_rotor = replace(base, m_u=base.m_u * (1.0 + sc.size))
    band = (BAND_RELATIVE[0] * f_res, BAND_RELATIVE[1] * f_res)
    n_fine = round((sc.snapshot_s + T_TRANSIENT_S) * FS_ANALOG)
    drop = round(T_TRANSIENT_S * FE)
    t_local = np.arange(n_fine) / FS_ANALOG

    rows: dict[str, list[float]] = {k: [] for k in VIBRATION_FEATURES}
    for j in range(n_snap):
        fr = speed_true[j] / (2.0 * math.pi)
        t_abs = t_snap[j] - T_TRANSIENT_S + t_local
        faulty = sc.onset_s is not None and t_snap[j] >= sc.onset_s
        scale = (speed_true[j] / HEALTHY_HARMONIC_SPEED) ** 2
        rotor = faulty_rotor if faulty and sc.fault_kind == "unbalance" else base
        a2, a3 = a2_h * scale, a3_h * scale
        if faulty and sc.fault_kind == "misalignment":
            a2, a3 = a2 + sc.size, a3 + MISALIGNMENT_RATIO_3X * sc.size
        phases = rng.uniform(0.0, 2.0 * math.pi, 2)
        x_fine = unbalance_acceleration(t_abs, rotor, fr) + misalignment_acceleration(
            t_abs, fr, a2, a3, phases[0], phases[1]
        )
        if faulty and sc.fault_kind == "bearing":
            ff = fault_frequencies(GEOMETRY, fr)
            f_fault = {"BPFO": ff.bpfo, "BPFI": ff.bpfi, "BSF": ff.bsf}[str(sc.bearing_kind)]
            modulation = BPFI_MODULATION if sc.bearing_kind == "BPFI" else 0.0
            x_fine = x_fine + bearing_impacts(
                t_abs,
                f_fault,
                sc.size,
                f_res,
                ZETA_RES,
                fr=fr,
                modulation=modulation,
                jitter=IMPACT_JITTER,
                rng=rng,
            )
        x = _CHAIN.acquire(x_fine, FS_ANALOG, rng=rng).x[drop:]
        for key, value in snapshot_features(x, float(speed_meas[j]), band).items():
            rows[key].append(value)

    predicted = predict_1x_velocity(twin, speed_meas)
    truth = _truth(sc)
    return VibrationRun(
        t=t_snap,
        speed=speed_meas,
        features={k: np.asarray(v, dtype=float) for k, v in rows.items()},
        predicted_v1x=np.asarray(predicted, dtype=float),
        truth=truth,
    )


def _truth(sc: VibrationScenario) -> GroundTruth:
    if sc.fault_kind == "none":
        return GroundTruth(label=LABEL_HEALTHY)
    label = {
        "unbalance": LABEL_UNBALANCE,
        "misalignment": LABEL_MISALIGNMENT,
    }.get(sc.fault_kind) or label_bearing(str(sc.bearing_kind))
    return GroundTruth(label=label, kind=sc.fault_kind, onset_s=sc.onset_s, size=sc.size)


@dataclass(frozen=True)
class _LogLogModel:
    """log(a) = intercept + slope * log(omega), with the healthy spread of the residual."""

    intercept: float
    slope: float
    stats: ResidualStats

    def residual(self, amplitude: NDArray[np.float64], speed: NDArray[np.float64]) -> NDArray:
        """log(a) - fit (-): natural log of an amplitude in m/s^2 minus the fitted log."""
        log_a = np.log(np.maximum(amplitude, _AMPLITUDE_FLOOR))
        return log_a - (self.intercept + self.slope * np.log(speed))


@dataclass(frozen=True)
class VibrationBaseline:
    """Healthy reference of the six states, learned on HEALTHY training runs only.

    * ``r1x``: PHYSICS residual, relative residual (v1x - v1x_hat)/v1x_hat (-) against the
      twin's 1x prediction at the measured speed; ``r1x_stats`` is its healthy (mu, sigma).
    * 2x, 3x and the three envelope amplitudes: the twin has NO physics for them. Their
      reference is a log-log fit on speed learned from data (``models``), and the residual is
      the log amplitude minus the fit, normalised by its healthy sigma.

    ``z(run)`` returns the six normalised residuals z = (r - mu)/sigma (-), keyed by ``STATES``.
    """

    r1x_stats: ResidualStats
    models: Mapping[str, _LogLogModel]

    @classmethod
    def fit(cls, runs: Sequence[VibrationRun]) -> VibrationBaseline:
        """Fit on healthy runs (ValueError if any run carries a fault or the list is empty)."""
        if not runs:
            raise ValueError("need at least one healthy run")
        if any(r.truth.kind != "none" for r in runs):
            raise ValueError("the baseline is learned on healthy runs only")
        speed = np.concatenate([r.speed for r in runs])
        v1x = np.concatenate([r.features["v1x_mm_s"] for r in runs])
        pred = np.concatenate([r.predicted_v1x for r in runs])
        r1x_stats = ResidualStats.fit((v1x - pred) / pred)
        models: dict[str, _LogLogModel] = {}
        for state, feature in _LOG_STATES.items():
            amp = np.concatenate([r.features[feature] for r in runs])
            log_a = np.log(np.maximum(amp, _AMPLITUDE_FLOOR))
            if np.ptp(np.log(speed)) < 1e-6:  # one operating point: no slope to fit
                slope, intercept = 0.0, float(np.mean(log_a))
            else:
                slope, intercept = np.polyfit(np.log(speed), log_a, 1)
            fit = intercept + slope * np.log(speed)
            models[state] = _LogLogModel(
                float(intercept), float(slope), ResidualStats.fit(log_a - fit)
            )
        return cls(r1x_stats, models)

    def z(self, run: VibrationRun) -> dict[str, NDArray[np.float64]]:
        """Normalised residuals of a run, one array per state of ``STATES``."""
        v1x = run.features["v1x_mm_s"]
        out = {"r1x": self.r1x_stats.z((v1x - run.predicted_v1x) / run.predicted_v1x)}
        for state, feature in _LOG_STATES.items():
            model = self.models[state]
            out[state] = model.stats.z(model.residual(run.features[feature], run.speed))
        return out


@dataclass(frozen=True)
class _Reading:
    """What the detector saw on one run."""

    first: dict[str, float]  # first persistent alarm per alarmed state (s)
    sign: dict[str, int]  # +1 / -1 at that alarm
    z_peak: dict[str, float]  # largest z of the state from its first alarm on (-)
    union_alarm: NDArray[np.bool_]  # any state alarmed, per snapshot
    t: NDArray[np.float64]


def _read(
    run: VibrationRun,
    baseline: VibrationBaseline,
    detector: PersistentDetector,
    after: float | None,
) -> _Reading:
    if run.t.size < 2:
        raise ValueError("a run needs at least 2 snapshots")
    z = baseline.z(run)
    fe = sampling_rate(run.t)
    first: dict[str, float] = {}
    sign: dict[str, int] = {}
    z_peak: dict[str, float] = {}
    union = np.zeros(run.t.size, dtype=bool)
    for state in STATES:
        alarm = detector.alarm(z[state], fe)
        union |= alarm
        if after is not None:
            alarm = alarm & (run.t >= after)
        hits = np.flatnonzero(alarm)
        if hits.size:
            first[state] = float(run.t[hits[0]])
            sign[state] = detector.direction(run.t, z[state], first[state])
            z_peak[state] = float(np.nanmax(z[state][hits[0] :]))
    return _Reading(first, sign, z_peak, union, run.t)


def _decide(reading: _Reading) -> tuple[str, dict[str, str]]:
    """Signature rules of spec §7.0 D3 (vibration rows).

    Envelope band alarmed (+) -> bearing, kind of the largest z; else 2x or 3x alarmed (+) ->
    misalignment; else r_1x alarmed (+) -> unbalance; no alarm -> healthy; else undetermined.
    """
    evidence = {
        s: "0" if s not in reading.first else ("+" if reading.sign[s] > 0 else "-") for s in STATES
    }
    if not reading.first:
        return LABEL_HEALTHY, evidence
    env_high = [s for s in ("env_bpfo", "env_bpfi", "env_bsf") if evidence[s] == "+"]
    if env_high:
        best = max(env_high, key=lambda s: reading.z_peak[s])
        return label_bearing(best.removeprefix("env_").upper()), evidence
    if evidence["a2x"] == "+" or evidence["a3x"] == "+":
        return LABEL_MISALIGNMENT, evidence
    if evidence["r1x"] == "+":
        return LABEL_UNBALANCE, evidence
    return LABEL_UNDETERMINED, evidence


def diagnose_vibration(
    run: VibrationRun,
    baseline: VibrationBaseline,
    detector: PersistentDetector,
    *,
    after: float | None = None,
) -> Diagnosis:
    """Run-level diagnosis from the six persistent-alarm states (software tool, no physics).

    ``t_alarm`` is the first persistent alarm of any state (s). ``evidence`` maps each state of
    ``STATES`` to "+", "-" (alarmed, direction read at its first alarm) or "0" (no alarm).
    The persistence T_p (s) becomes M = ceil(T_p/period) snapshots (done by the detector).
    ``after``: ignore alarms before this instant (s); the scoring uses the fault onset, so a
    false alarm before the onset does not hide the detection (it is counted as a false alarm).
    """
    return _diagnosis(_read(run, baseline, detector, after))


def _diagnosis(reading: _Reading) -> Diagnosis:
    label, evidence = _decide(reading)
    t_alarm = min(reading.first.values()) if reading.first else None
    return Diagnosis(label=label, t_alarm=t_alarm, evidence=evidence)


def vibration_outcome(
    run: VibrationRun,
    baseline: VibrationBaseline,
    detector: PersistentDetector,
    group: str = "",
) -> RunOutcome:
    """Score one run: diagnosis, false alarms and fault-free exposure (s).

    False alarms = onsets of an alarm (any state) before the fault onset, or anywhere in a
    healthy run. Exposure = the onset (the run starts at t = 0) or the whole run if healthy.
    The duration is the last snapshot instant, n snapshots times the period (s).
    """
    onset = run.truth.onset_s
    reading = _read(run, baseline, detector, onset)
    diagnosis = _diagnosis(reading)
    onsets = alarm_onsets(reading.union_alarm)
    horizon = math.inf if onset is None else onset
    false_alarms = int(np.sum(run.t[onsets] < horizon))
    duration = float(run.t[-1])  # snapshots at P, 2P, ..., nP: a run of n*P seconds
    healthy_s = duration if onset is None else min(onset, duration)
    return RunOutcome(
        truth=run.truth,
        diagnosis=diagnosis,
        duration_s=duration,
        healthy_s=healthy_s,
        false_alarms=false_alarms,
        group=group,
    )
