"""Synthetic runs for the dashboard tests: the real diagnosis on cheap runs (constant
predictions, white-noise measurements from diag_synth), no plant and no fit.

With k = 4 and T_p = 10 s at 1 Hz, a step of 10 sigma injected at ONSET alarms at ONSET + 9 s
(the 10th sample above the threshold) and step 3 reads the signature 60 s later.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache

from diag_synth import synth_run

from motor_twin.dashboard.pipeline import RunView, Scenario, run_view
from motor_twin.diagnosis.residuals import Calibration
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_SENSOR_SUSPECT,
    label_sensor_faulty,
)
from motor_twin.models.twin import ILLUSTRATIVE_TWIN

ONSET = 1200.0  # s
ALARM = ONSET + 9.0  # s, first persistent alarm of a 10-sigma step
READ = ALARM + 60.0  # s, step 3 reads the signature from here on


@dataclass(frozen=True)
class Fault:
    """Shifts of the measured channels after the onset (A, rad/s, °C), frozen channel, expected
    label and the scenario shown on the page."""

    label: str
    scenario: Scenario
    shifts: dict[str, float] = field(default_factory=dict[str, float])
    stuck: str | None = None


FAULTS = {
    "sain": Fault(LABEL_HEALTHY, Scenario()),
    "surcharge": Fault(
        LABEL_OVERLOAD,
        Scenario("machine", "overload", None, 0.4),
        {"d_current": 1.0, "d_speed": -5.0},
    ),
    "refroidissement": Fault(
        LABEL_COOLING, Scenario("machine", "cooling", None, 0.5), {"d_temp_a": 2.0, "d_temp_b": 2.0}
    ),
    "courant": Fault(
        label_sensor_faulty("current"),
        Scenario("capteur", "offset", "current", 1.0),
        {"d_current": 1.0},
    ),
    "sonde_a": Fault(
        label_sensor_faulty("temp_a"),
        Scenario("capteur", "offset", "temp_a", 3.0),
        {"d_temp_a": 3.0},
    ),
    "sondes": Fault(
        LABEL_SENSOR_INCONSISTENT,
        Scenario("capteur", "offset", "temp_a", 3.0),
        {"d_temp_a": 3.0, "d_temp_b": -3.0},
    ),
    "blocage_vitesse": Fault(
        LABEL_SENSOR_SUSPECT, Scenario("capteur", "stuck", "speed", 0.0), stuck="speed"
    ),
}


@cache
def calibration() -> Calibration:
    return Calibration.fit([synth_run(s) for s in range(4)])


def make_view(fault: str = "surcharge", *, seed: int = 50) -> RunView:
    """A 1 h run at 1 Hz with the named fault of FAULTS injected at ONSET."""
    f = FAULTS[fault]
    if fault == "sain":
        run = synth_run(seed)
    else:
        run = synth_run(
            seed, onset=ONSET, kind=f.scenario.kind, label=f.label, stuck=f.stuck, **f.shifts
        )
    scenario = replace(f.scenario, onset_min=ONSET / 60.0)
    return run_view(run, calibration(), scenario, ILLUSTRATIVE_TWIN)
