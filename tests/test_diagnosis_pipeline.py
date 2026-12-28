"""Entry points used by the dashboard, on an unfitted machine (the real fit takes 30 s and is
exercised by the demo test)."""

import pickle

import numpy as np
import pytest

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.isolation import diagnose_slow, prepare_slow_run, residual_reports
from motor_twin.diagnosis.pipeline import CalibratedMachine, simulate_slow_run
from motor_twin.diagnosis.residuals import RESIDUAL_NAMES, Calibration
from motor_twin.diagnosis.runs import LABEL_HEALTHY
from motor_twin.diagnosis.scenarios import Machine, fault_spec, generate_run
from motor_twin.models.plant import draw_plant
from motor_twin.models.twin import ILLUSTRATIVE_TWIN


@pytest.fixture(scope="module")
def cm() -> CalibratedMachine:
    plant = draw_plant(ILLUSTRATIVE_TWIN, np.random.default_rng(7))
    machine = Machine("p", plant, ILLUSTRATIVE_TWIN, offset_a=0.05, offset_b=-0.1)
    rng = np.random.default_rng(0)
    cal = Calibration.fit(
        [generate_run(machine, rng, duration=1200.0) for _ in range(2)], method="pooled"
    )
    return CalibratedMachine(machine, cal, seed=7)


def test_calibrated_machine_survives_a_pickle_round_trip(cm: CalibratedMachine) -> None:
    # our own object, written and read in memory (the dashboard caches it the same way on disk)
    again = pickle.loads(pickle.dumps(cm))  # noqa: S301
    assert again.calibration.stats["r_i"] == cm.calibration.stats["r_i"]
    assert again.calibration.mu_ab == cm.calibration.mu_ab and again.seed == 7


def test_simulate_diagnose_truncate_and_report(cm: CalibratedMachine) -> None:
    spec = fault_spec("offset", "temp_a", 4.0)
    run = simulate_slow_run(cm, spec, seed=3, onset=1000.0)
    again = simulate_slow_run(cm, spec, seed=3, onset=1000.0)
    np.testing.assert_array_equal(run.measured["temp_a"], again.measured["temp_a"])
    assert run.truth.onset_s == 1000.0 and run.t.size == 3600

    det = PersistentDetector(4.5, 30.0)
    early = diagnose_slow(run, cm.calibration, det, until=900.0)
    assert early.label == LABEL_HEALTHY and early.t_alarm is None
    late = diagnose_slow(run, cm.calibration, det, until=1500.0)
    assert late.t_alarm is not None and 1000.0 <= late.t_alarm <= 1100.0
    assert late.evidence["d_AB"] != "0"
    for key in ("étape 1 (qualité)", "étape 2 (paire de sondes)", "étape 3 (signature)"):
        assert key in late.evidence

    reports = residual_reports(prepare_slow_run(run, cm.calibration, until=1500.0), det)
    assert set(reports) == set(RESIDUAL_NAMES)
    assert reports["d_AB"].z.shape == (1501,) and reports["d_AB"].direction == +1
