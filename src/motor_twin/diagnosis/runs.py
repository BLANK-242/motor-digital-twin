"""Containers for one run (simulated or recorded), shared by scenarios, residuals and evaluation.

A *slow run* holds the electro-thermal channels sampled at a low rate (about 1 Hz): voltage,
current, speed, the two winding-temperature probes and the ambient probe, with the twin's
predictions. A *vibration run* holds one row of indicators per vibration snapshot (an
accelerometer recording of a few seconds, taken every few minutes), with the twin's 1×
prediction. Both carry the ground truth used to score the diagnosis.

Diagnosis labels are the French strings of spec §7.6 and §7.0 (D3); they are defined here
once so that the scenario generator and the isolation logic always agree.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "CHANNEL_NAMES_FR",
    "LABEL_COOLING",
    "LABEL_HEALTHY",
    "LABEL_MISALIGNMENT",
    "LABEL_OVERLOAD",
    "LABEL_SENSOR_INCONSISTENT",
    "LABEL_SENSOR_SUSPECT",
    "LABEL_UNBALANCE",
    "LABEL_UNDETERMINED",
    "PREDICTED_SLOW",
    "SLOW_CHANNELS",
    "VIBRATION_FEATURES",
    "Diagnosis",
    "GroundTruth",
    "RunOutcome",
    "SlowRun",
    "VibrationRun",
    "label_bearing",
    "label_sensor_faulty",
]

# --- Diagnosis labels (French, as shown to the user) -------------------------------------
LABEL_HEALTHY = "sain"
LABEL_SENSOR_SUSPECT = "capteur suspect"
LABEL_SENSOR_INCONSISTENT = "incohérence capteurs, source indéterminée"
LABEL_UNBALANCE = "balourd"
LABEL_MISALIGNMENT = "désalignement"
LABEL_COOLING = "refroidissement dégradé"
LABEL_OVERLOAD = "surcharge mécanique"
LABEL_UNDETERMINED = "indéterminé"

# --- Channels ------------------------------------------------------------------------------
SLOW_CHANNELS = ("voltage", "current", "speed", "temp_a", "temp_b", "t_amb")
"""Measured slow channels: voltage (V), current (A), speed (rad/s), winding probes A and B
(°C), ambient probe (°C)."""

PREDICTED_SLOW = ("current", "speed", "temperature", "temp_a_star", "temp_b_star")
"""Twin predictions on the slow grid: current î (A) and speed ω̂ (rad/s) from the measured
voltage; temperature T̂(î) from the predicted current (°C); and, per probe, T̂(i_mes) from the
measured current (°C), used by the residuals r_T*,A and r_T*,B (spec §7.0, D3)."""

VIBRATION_FEATURES = (
    "v1x_mm_s",
    "a2x",
    "a3x",
    "env_bpfo",
    "env_bpfi",
    "env_bsf",
    "rms",
    "kurtosis",
)
"""Per-snapshot indicators: 1× velocity amplitude (mm/s peak), 2× and 3× acceleration lines
(m/s² peak), envelope-spectrum amplitude at BPFO, BPFI and BSF (m/s² peak), RMS (m/s²) and
kurtosis (dimensionless) of the acceleration."""

CHANNEL_NAMES_FR: Mapping[str, str] = {
    "voltage": "tension",
    "current": "capteur de courant",
    "speed": "capteur de vitesse",
    "temp_a": "sonde T_A",
    "temp_b": "sonde T_B",
    "t_amb": "sonde ambiante",
    "accelerometer": "accéléromètre",
}


def label_sensor_faulty(channel: str) -> str:
    """French label « capteur défaillant (<capteur>) » for a channel key of SLOW_CHANNELS."""
    if channel not in CHANNEL_NAMES_FR:
        raise ValueError(f"unknown channel {channel!r}")
    return f"capteur défaillant ({CHANNEL_NAMES_FR[channel]})"


def label_bearing(kind: str) -> str:
    """French label « défaut de roulement (BPFO|BPFI|BSF) »."""
    if kind not in ("BPFO", "BPFI", "BSF"):
        raise ValueError(f"bearing fault kind must be BPFO, BPFI or BSF, got {kind!r}")
    return f"défaut de roulement ({kind})"


def _as_1d(name: str, values: object, size: int | None = None) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if size is not None and arr.size != size:
        raise ValueError(f"{name} has {arr.size} samples, expected {size}")
    return arr


@dataclass(frozen=True)
class GroundTruth:
    """What really happened in a run.

    Attributes:
        label: the expected diagnosis (one of the French labels above).
        kind: fault kind: "none", a machine fault ("overload", "friction", "cooling",
            "unbalance", "misalignment", "bearing") or a sensor fault ("drift", "offset",
            "stuck", "saturation", "noise").
        onset_s: fault onset (s), None for a healthy run.
        size: fault magnitude in its own unit (relative change for machine faults), or None.
        channel: the faulty sensor channel for a sensor fault, else None.
    """

    label: str
    kind: str = "none"
    onset_s: float | None = None
    size: float | None = None
    channel: str | None = None

    def __post_init__(self) -> None:
        if self.onset_s is not None and not np.isfinite(self.onset_s):
            raise ValueError("onset_s must be finite or None")
        if (self.kind == "none") != (self.onset_s is None):
            raise ValueError("a healthy run (kind 'none') has no onset, and a fault has one")


@dataclass(frozen=True)
class Diagnosis:
    """What the diagnosis concluded for one run (compared with ``GroundTruth`` when scoring).

    Attributes:
        label: one of the French labels above (``label_sensor_faulty`` and ``label_bearing``
            included).
        t_alarm: first persistent alarm (s), None if no alarm was raised.
        evidence: short reasons, e.g. residual name -> "+", "-" or "0" (signature read), or
            check name -> what failed; shown in the demo and the dashboard.
    """

    label: str
    t_alarm: float | None = None
    evidence: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.t_alarm is not None and not np.isfinite(self.t_alarm):
            raise ValueError("t_alarm must be finite or None")


@dataclass(frozen=True)
class RunOutcome:
    """Scored result of one run, the unit of the evaluation protocol (spec §7.0, D5).

    Attributes:
        truth: what really happened.
        diagnosis: what the diagnosis concluded.
        duration_s: monitored duration of the run (s), > 0.
        healthy_s: fault-free exposure (s): the whole run if healthy, else onset - start.
        false_alarms: alarm onsets during the fault-free part (count, >= 0).
        group: machine (plant draw) the run belongs to, for splits and run-level bootstrap.
    """

    truth: GroundTruth
    diagnosis: Diagnosis
    duration_s: float
    healthy_s: float
    false_alarms: int = 0
    group: str = ""

    def __post_init__(self) -> None:
        if not (np.isfinite(self.duration_s) and self.duration_s > 0):
            raise ValueError(f"duration_s must be finite and > 0, got {self.duration_s}")
        if not (np.isfinite(self.healthy_s) and 0 <= self.healthy_s <= self.duration_s):
            raise ValueError(f"healthy_s must be in [0, duration_s], got {self.healthy_s}")
        if self.false_alarms < 0:
            raise ValueError("false_alarms must be >= 0")

    @property
    def detected(self) -> bool:
        """A fault run with an alarm at or after the onset (always False for a healthy run)."""
        return self.delay_s is not None

    @property
    def delay_s(self) -> float | None:
        """Detection delay t_alarm - onset (s) of a detected fault run, else None."""
        onset, t_alarm = self.truth.onset_s, self.diagnosis.t_alarm
        if onset is None or t_alarm is None or t_alarm < onset:
            return None
        return t_alarm - onset


@dataclass(frozen=True, eq=False)
class SlowRun:
    """Electro-thermal channels of one run, on a common slow grid.

    Attributes:
        t: sample instants (s), strictly increasing.
        measured: one array per name of SLOW_CHANNELS (units in SLOW_CHANNELS' doc).
        saturated: ADC saturation flags, one boolean array per measured channel.
        predicted: one array per name of PREDICTED_SLOW.
        truth: ground truth of the run.
    """

    t: NDArray[np.float64]
    measured: Mapping[str, NDArray[np.float64]]
    saturated: Mapping[str, NDArray[np.bool_]]
    predicted: Mapping[str, NDArray[np.float64]]
    truth: GroundTruth

    def __post_init__(self) -> None:
        t = _as_1d("t", self.t)
        if t.size < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("t must have at least 2 strictly increasing samples")
        for keys, mapping, name in (
            (SLOW_CHANNELS, self.measured, "measured"),
            (SLOW_CHANNELS, self.saturated, "saturated"),
            (PREDICTED_SLOW, self.predicted, "predicted"),
        ):
            missing = set(keys) - set(mapping)
            if missing:
                raise ValueError(f"{name} lacks {sorted(missing)}")
            for key in keys:
                _as_1d(f"{name}[{key!r}]", mapping[key], t.size)


@dataclass(frozen=True, eq=False)
class VibrationRun:
    """Vibration indicators of one run, one row per snapshot.

    Attributes:
        t: snapshot instants (s), strictly increasing.
        speed: measured shaft speed at each snapshot (rad/s).
        features: one array per name of VIBRATION_FEATURES (units in its doc).
        predicted_v1x: the twin's 1× velocity amplitude at the measured speed (mm/s peak).
        truth: ground truth of the run.
    """

    t: NDArray[np.float64]
    speed: NDArray[np.float64]
    features: Mapping[str, NDArray[np.float64]]
    predicted_v1x: NDArray[np.float64]
    truth: GroundTruth

    def __post_init__(self) -> None:
        t = _as_1d("t", self.t)
        if t.size < 1 or np.any(np.diff(t) <= 0):
            raise ValueError("t must have at least 1 sample, strictly increasing")
        _as_1d("speed", self.speed, t.size)
        _as_1d("predicted_v1x", self.predicted_v1x, t.size)
        missing = set(VIBRATION_FEATURES) - set(self.features)
        if missing:
            raise ValueError(f"features lacks {sorted(missing)}")
        for key in VIBRATION_FEATURES:
            _as_1d(f"features[{key!r}]", self.features[key], t.size)
