"""Vibration diagnosis (simulation logicielle): features, baseline, decision rules, scoring."""

import math
from typing import Any

import numpy as np
import pytest

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.runs import (
    LABEL_HEALTHY,
    LABEL_MISALIGNMENT,
    LABEL_UNBALANCE,
    LABEL_UNDETERMINED,
    VIBRATION_FEATURES,
    GroundTruth,
    VibrationRun,
    label_bearing,
)
from motor_twin.diagnosis.vibration import (
    FE,
    STATES,
    VibrationBaseline,
    VibrationScenario,
    diagnose_vibration,
    simulate_vibration_run,
    snapshot_features,
    vibration_outcome,
)

BAND = (2200.0, 4200.0)


# --- features on analytic signals ---------------------------------------------------------
def _sine_snapshot(fr: float, a1: float, a2: float = 0.0, n: int = 12_000) -> np.ndarray:
    t = np.arange(n) / FE
    return a1 * np.sin(2 * np.pi * fr * t + 0.3) + a2 * np.sin(2 * np.pi * 2 * fr * t + 1.1)


def test_pure_1x_sine_gives_velocity_a_over_2pi_fr():
    # fr = 20.37 Hz is NOT on a 1 Hz bin: the flat-top window must keep the amplitude.
    fr, a1 = 20.37, 0.5  # Hz, m/s^2 peak
    feats = snapshot_features(_sine_snapshot(fr, a1), 2 * math.pi * fr, BAND)
    expected = 1e3 * a1 / (2 * math.pi * fr)  # mm/s peak
    assert feats["v1x_mm_s"] == pytest.approx(expected, rel=0.005)


def test_injected_2x_line_is_read_back():
    fr, a2 = 23.6, 0.08  # Hz, m/s^2 peak
    feats = snapshot_features(_sine_snapshot(fr, 0.4, a2), 2 * math.pi * fr, BAND)
    assert feats["a2x"] == pytest.approx(a2, rel=0.01)
    assert feats["a3x"] < 0.001  # nothing at 3x


def test_features_have_the_contract_keys_and_kurtosis_of_a_sine():
    feats = snapshot_features(_sine_snapshot(20.0, 1.0), 2 * math.pi * 20.0, BAND)
    assert set(feats) == set(VIBRATION_FEATURES)
    assert feats["rms"] == pytest.approx(1 / math.sqrt(2), rel=1e-3)
    assert feats["kurtosis"] == pytest.approx(1.5, abs=0.01)


# --- simulated runs -----------------------------------------------------------------------
def _short(**kw: Any) -> VibrationScenario:
    params: dict[str, Any] = {"machine_seed": 3, "profile_seed": 5, "duration_s": 120.0}
    return VibrationScenario(**{**params, **kw})


def test_scenario_validation():
    with pytest.raises(ValueError, match="bearing_kind"):
        VibrationScenario(1, 1, "bearing", None, 0.1, 10.0)
    with pytest.raises(ValueError, match="onset"):
        VibrationScenario(1, 1, "unbalance", None, 0.5, None)
    with pytest.raises(ValueError, match="onset"):
        VibrationScenario(1, 1, "none", None, 0.0, 10.0)
    with pytest.raises(ValueError, match="fault_kind"):
        VibrationScenario(1, 1, "oops")


def test_run_structure_speed_and_reproducibility():
    sc = VibrationScenario(2, 9, duration_s=600.0)
    run = simulate_vibration_run(sc)
    again = simulate_vibration_run(sc)
    assert run.t.size == 10 and run.truth.label == LABEL_HEALTHY
    assert set(run.features) == set(VIBRATION_FEATURES)
    assert np.all((run.speed > 99.0) & (run.speed < 171.0))
    assert np.unique(run.speed).size <= 2  # levels are held 5 to 20 snapshots of 10
    step = 2 * math.pi / (600 * 0.1)  # encoder: rad/s per count
    assert np.allclose(run.speed / step, np.round(run.speed / step))
    assert np.array_equal(run.features["v1x_mm_s"], again.features["v1x_mm_s"])
    assert np.all(run.predicted_v1x > 0)


def test_healthy_1x_is_within_the_machine_spread_of_the_twin():
    run = simulate_vibration_run(VibrationScenario(4, 4, duration_s=300.0))
    ratio = run.features["v1x_mm_s"] / run.predicted_v1x
    # machine unbalance within +/-10 % of the twin's, plus noise: well inside +/-20 %
    assert np.all(np.abs(ratio - 1.0) < 0.2)


def test_bearing_fault_raises_its_own_envelope_feature_only():
    healthy = simulate_vibration_run(_short())
    for kind, key in (("BPFO", "env_bpfo"), ("BPFI", "env_bpfi"), ("BSF", "env_bsf")):
        faulty = simulate_vibration_run(
            _short(fault_kind="bearing", bearing_kind=kind, size=0.4, onset_s=0.0)
        )
        assert faulty.truth.label == label_bearing(kind)
        ratio = {
            k: float(np.mean(faulty.features[k]) / np.mean(healthy.features[k]))
            for k in ("env_bpfo", "env_bpfi", "env_bsf")
        }
        assert ratio[key] > 5.0, (kind, ratio)
        assert all(v < 2.5 for k, v in ratio.items() if k != key), (kind, ratio)


def test_unbalance_and_misalignment_move_the_right_features():
    healthy = simulate_vibration_run(_short())
    unb = simulate_vibration_run(_short(fault_kind="unbalance", size=1.0, onset_s=0.0))
    mis = simulate_vibration_run(_short(fault_kind="misalignment", size=0.05, onset_s=0.0))
    # unbalance x2 in m_u*e: the 1x velocity doubles (same machine, same speeds)
    assert np.mean(unb.features["v1x_mm_s"] / healthy.features["v1x_mm_s"]) == pytest.approx(
        2.0, rel=0.1
    )
    assert np.mean(mis.features["a2x"]) > 5 * np.mean(healthy.features["a2x"])
    assert np.mean(mis.features["v1x_mm_s"] / healthy.features["v1x_mm_s"]) == pytest.approx(
        1.0, rel=0.1
    )


# --- baseline -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim_baseline():
    train = [simulate_vibration_run(VibrationScenario(m, m, duration_s=600.0)) for m in range(1, 7)]
    return VibrationBaseline.fit(train)


def test_healthy_baseline_gives_mostly_small_z_on_held_out_machines(sim_baseline):
    zs = []
    for m in (50, 51):
        run = simulate_vibration_run(VibrationScenario(m, m, duration_s=600.0))
        zs.append(np.concatenate([sim_baseline.z(run)[s] for s in STATES]))
    z = np.concatenate(zs)
    assert np.mean(np.abs(z) < 3.0) > 0.95, np.mean(np.abs(z) < 3.0)


def test_baseline_refuses_faulty_or_empty_training_runs():
    faulty = simulate_vibration_run(_short(fault_kind="unbalance", size=0.5, onset_s=0.0))
    with pytest.raises(ValueError, match="healthy"):
        VibrationBaseline.fit([faulty])
    with pytest.raises(ValueError, match="at least one"):
        VibrationBaseline.fit([])


# --- decision rules on hand-made feature tables --------------------------------------------
N_SNAP = 40
T = np.asarray((np.arange(N_SNAP) + 1) * 60.0, dtype=np.float64)
ONSET_INDEX = 20  # fault from T[20] on


def _table_run(rng, factors=None, truth=None) -> VibrationRun:
    """Hand-made features: speed 150 rad/s, v1x = twin * (1 + 5 % noise), lognormal lines."""
    speed = np.full(N_SNAP, 150.0)
    pred = np.full(N_SNAP, 1.0)
    f = {
        "v1x_mm_s": pred * (1 + 0.05 * rng.standard_normal(N_SNAP)),
        **{
            k: 0.01 * np.exp(0.3 * rng.standard_normal(N_SNAP))
            for k in ("a2x", "a3x", "env_bpfo", "env_bpfi", "env_bsf")
        },
        "rms": np.full(N_SNAP, 0.06),
        "kurtosis": np.full(N_SNAP, 3.0),
    }
    for key, factor in (factors or {}).items():
        f[key] = f[key].copy()
        f[key][ONSET_INDEX:] *= factor
    return VibrationRun(T, speed, f, pred, truth or GroundTruth(LABEL_HEALTHY))


@pytest.fixture(scope="module")
def table_baseline():
    rng = np.random.default_rng(0)
    return VibrationBaseline.fit([_table_run(rng) for _ in range(10)])


DET = PersistentDetector(4.0, 120.0)  # 2 consecutive snapshots at a 60 s period


def _faulty(rng, factors, label):
    return _table_run(rng, factors, GroundTruth(label, "x", float(T[ONSET_INDEX]), 1.0))


@pytest.mark.parametrize(
    ("factors", "expected"),
    [
        ({"v1x_mm_s": 3.0}, LABEL_UNBALANCE),
        ({"a2x": 20.0}, LABEL_MISALIGNMENT),
        ({"a3x": 20.0}, LABEL_MISALIGNMENT),
        ({"a2x": 20.0, "v1x_mm_s": 3.0}, LABEL_MISALIGNMENT),  # r_1x "0 or +" is allowed
        ({"env_bpfi": 20.0}, label_bearing("BPFI")),
        ({"env_bpfo": 20.0, "v1x_mm_s": 3.0}, label_bearing("BPFO")),
        ({"env_bsf": 20.0, "a2x": 20.0}, label_bearing("BSF")),  # envelope wins over 2x
        ({"env_bpfo": 8.0, "env_bpfi": 30.0}, label_bearing("BPFI")),  # largest z
        ({"v1x_mm_s": 0.2}, LABEL_UNDETERMINED),  # r_1x low: no row of the table
        ({"a2x": 0.02}, LABEL_UNDETERMINED),  # a "-" 2x alarm is not misalignment
    ],
)
def test_decision_rules(table_baseline, factors, expected):
    rng = np.random.default_rng(7)
    diag = diagnose_vibration(_faulty(rng, factors, "x"), table_baseline, DET, after=T[ONSET_INDEX])
    assert diag.label == expected, diag.evidence
    assert diag.t_alarm == pytest.approx(T[ONSET_INDEX + 1])  # M = 2 snapshots: second one


def test_no_alarm_is_healthy_with_all_states_zero(table_baseline):
    diag = diagnose_vibration(_table_run(np.random.default_rng(8)), table_baseline, DET)
    assert diag.label == LABEL_HEALTHY and diag.t_alarm is None
    assert set(diag.evidence) == set(STATES) and set(diag.evidence.values()) == {"0"}


def test_persistence_is_in_seconds_over_the_snapshot_period(table_baseline):
    run = _faulty(np.random.default_rng(9), {"a2x": 20.0}, LABEL_MISALIGNMENT)
    for t_p in (60.0, 120.0, 250.0):  # M = 1, 2, ceil(4.17) = 5 snapshots
        det = PersistentDetector(4.0, t_p)
        diag = diagnose_vibration(run, table_baseline, det)
        m = math.ceil(t_p / 60.0)
        assert diag.t_alarm == pytest.approx(T[ONSET_INDEX + m - 1]), t_p


def test_outcome_counts_false_alarms_before_the_onset_only(table_baseline):
    rng = np.random.default_rng(10)
    run = _faulty(rng, {"env_bpfo": 20.0}, label_bearing("BPFO"))
    # a block of 3 high snapshots at 5..7: one false alarm before the onset
    spike = run.features["env_bpfi"].copy()
    spike[5:8] *= 30.0
    feats = {**run.features, "env_bpfi": spike}
    run = VibrationRun(run.t, run.speed, feats, run.predicted_v1x, run.truth)
    out = vibration_outcome(run, table_baseline, DET, group="m1")
    assert out.false_alarms == 1
    assert out.detected and out.delay_s == pytest.approx(60.0)
    assert out.diagnosis.label == label_bearing("BPFO")  # alarms before the onset are ignored
    assert out.healthy_s == pytest.approx(T[ONSET_INDEX]) and out.duration_s == pytest.approx(T[-1])
    assert out.group == "m1"


def test_outcome_of_a_healthy_run_has_full_exposure(table_baseline):
    run = _table_run(np.random.default_rng(11))
    spike = run.features["env_bsf"].copy()
    spike[10:12] *= 30.0
    run = VibrationRun(
        run.t, run.speed, {**run.features, "env_bsf": spike}, run.predicted_v1x, run.truth
    )
    out = vibration_outcome(run, table_baseline, DET)
    assert out.false_alarms == 1 and not out.detected
    assert out.healthy_s == out.duration_s == pytest.approx(T[-1])
