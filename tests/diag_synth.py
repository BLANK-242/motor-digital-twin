"""Cheap synthetic slow runs for the diagnosis tests (no plant, no fit): constant predictions and
white-noise measurements, so the expected residual statistics are known exactly."""

from __future__ import annotations

import numpy as np

from motor_twin.diagnosis.runs import GroundTruth, SlowRun

N = 3600
SIGMA = {"current": 0.1, "speed": 0.5, "temp": 0.2}
BASE = {"current": 5.0, "speed": 150.0, "temp": 50.0}


def synth_run(
    seed: int,
    *,
    onset: float | None = None,
    d_current: float = 0.0,
    d_speed: float = 0.0,
    d_temp_a: float = 0.0,
    d_temp_b: float = 0.0,
    d_amb: float = 0.0,
    stuck: str | None = None,
    kind: str = "x",
    label: str = "sain",
) -> SlowRun:
    """A 1 h run at 1 Hz: after ``onset`` the measured channels are shifted by the given amounts
    (A, rad/s, degC) and ``stuck`` (a channel name) is frozen."""
    rng = np.random.default_rng(seed)
    t = np.arange(float(N))
    after = t >= (onset if onset is not None else np.inf)

    def chan(name: str, shift: float) -> np.ndarray:
        x = BASE[name] + rng.normal(0.0, SIGMA[name], N)
        return x + shift * after

    measured = {
        "voltage": np.full(N, 20.0),
        "current": chan("current", d_current),
        "speed": chan("speed", d_speed),
        "temp_a": chan("temp", d_temp_a),
        "temp_b": chan("temp", d_temp_b),
        "t_amb": 25.0 + rng.normal(0.0, 0.1, N) + d_amb * after,
    }
    if stuck is not None and onset is not None:
        first = int(onset)
        measured[stuck] = measured[stuck].copy()
        measured[stuck][first:] = measured[stuck][first - 1]
    predicted = {
        "current": np.full(N, BASE["current"]),
        "speed": np.full(N, BASE["speed"]),
        "temperature": np.full(N, BASE["temp"]),
        "temp_a_star": np.full(N, BASE["temp"]),
        "temp_b_star": np.full(N, BASE["temp"]),
    }
    truth = (
        GroundTruth(label="sain")
        if onset is None
        else GroundTruth(label=label, kind=kind, onset_s=onset)
    )
    return SlowRun(
        t=t,
        measured=measured,
        saturated={k: np.zeros(N, dtype=bool) for k in measured},
        predicted=predicted,
        truth=truth,
    )
