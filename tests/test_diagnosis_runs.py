"""Run containers: required channels, shapes and the shared French labels."""

import numpy as np
import pytest

from motor_twin.diagnosis.runs import (
    PREDICTED_SLOW,
    SLOW_CHANNELS,
    VIBRATION_FEATURES,
    GroundTruth,
    SlowRun,
    VibrationRun,
    label_bearing,
    label_sensor_faulty,
)


def _slow(n=5, **override):
    t = np.arange(n, dtype=float)
    kwargs = {
        "t": t,
        "measured": {k: np.zeros(n) for k in SLOW_CHANNELS},
        "saturated": {k: np.zeros(n, dtype=bool) for k in SLOW_CHANNELS},
        "predicted": {k: np.zeros(n) for k in PREDICTED_SLOW},
        "truth": GroundTruth("sain"),
    }
    kwargs.update(override)
    return SlowRun(**kwargs)


def _vib(n=3, **override):
    kwargs = {
        "t": np.arange(n, dtype=float) * 60.0,
        "speed": np.full(n, 157.0),
        "features": {k: np.ones(n) for k in VIBRATION_FEATURES},
        "predicted_v1x": np.ones(n),
        "truth": GroundTruth("sain"),
    }
    kwargs.update(override)
    return VibrationRun(**kwargs)


def test_valid_runs_build():
    assert _slow().t.size == 5
    assert _vib().features["kurtosis"].size == 3


@pytest.mark.parametrize(
    "override",
    [
        {"t": np.array([0.0, 0.0, 1.0, 2.0, 3.0])},  # not strictly increasing
        {"measured": {k: np.zeros(5) for k in SLOW_CHANNELS if k != "temp_b"}},  # missing probe B
        {"predicted": {k: np.zeros(4) for k in PREDICTED_SLOW}},  # wrong length
    ],
)
def test_slow_run_rejects_bad_inputs(override):
    with pytest.raises(ValueError):
        _slow(**override)


def test_vibration_run_rejects_missing_feature():
    features = {k: np.ones(3) for k in VIBRATION_FEATURES if k != "env_bpfi"}
    with pytest.raises(ValueError):
        _vib(features=features)


def test_ground_truth_onset_matches_kind():
    GroundTruth("surcharge mécanique", kind="overload", onset_s=3600.0, size=0.3)
    with pytest.raises(ValueError):
        GroundTruth("sain", kind="none", onset_s=10.0)
    with pytest.raises(ValueError):
        GroundTruth("surcharge mécanique", kind="overload")


def test_labels():
    assert label_sensor_faulty("temp_a") == "capteur défaillant (sonde T_A)"
    assert label_bearing("BPFO") == "défaut de roulement (BPFO)"
    with pytest.raises(ValueError):
        label_sensor_faulty("pressure")
    with pytest.raises(ValueError):
        label_bearing("cage")
