"""The dashboard replays the slow-channel diagnosis package at its time cursor (synthetic runs,
plus one smoke test on a simulated, unfitted machine)."""

import pickle

import numpy as np
import pytest
from dashboard_synth import ALARM, FAULTS, ONSET, READ, make_view

from motor_twin.dashboard.pipeline import (
    K_SIGMA,
    SOURCE,
    T_P,
    CalibratedMachine,
    Scenario,
    fault_of,
    simulate,
)
from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.isolation import diagnose_slow
from motor_twin.diagnosis.residuals import Calibration, slow_residuals
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_SUSPECT,
    LABEL_UNDETERMINED,
    label_sensor_faulty,
)
from motor_twin.diagnosis.scenarios import Machine, generate_run
from motor_twin.models.plant import draw_plant
from motor_twin.models.twin import ILLUSTRATIVE_TWIN


@pytest.mark.parametrize("fault", list(FAULTS))
def test_the_replay_is_diagnose_slow_cut_at_the_cursor(fault: str) -> None:
    view = make_view(fault)
    detector = PersistentDetector(view.k, view.t_p)
    for t in (0.0, 600.0, ONSET, ALARM + 20.0, READ - 1.0, READ, 3600.0):
        expected = diagnose_slow(view.run, view.calibration, detector, until=max(t, 1.0))
        state = view.diagnosis_at(t)
        assert (state.label, state.t_alarm) == (expected.label, expected.t_alarm)
    assert view.diagnosis_at(3600.0).label == FAULTS[fault].label == view.truth


def test_step_three_waits_for_the_signature_to_settle() -> None:
    view = make_view("surcharge")
    assert view.diagnosis_at(ONSET).label == LABEL_HEALTHY
    waiting = view.diagnosis_at(ALARM + 20.0)
    assert waiting.label == LABEL_UNDETERMINED and waiting.settling
    assert waiting.t_alarm == ALARM and waiting.settle_until == READ
    assert waiting.observed == {"r_i": "+", "r_w": "-", "r_T": "0", "r_Ts": "0"}
    read = view.diagnosis_at(READ)
    assert read.label == LABEL_OVERLOAD and not read.settling
    assert read.quality_ok and read.pair_ok


def test_the_probe_pair_concludes_without_waiting() -> None:
    state = make_view("sonde_a").diagnosis_at(ALARM + 20.0)
    assert state.label == label_sensor_faulty("temp_a") and not state.settling
    assert not state.pair_ok and "T_A" in state.pair_detail
    other = make_view("sondes").diagnosis_at(3600.0)
    assert not other.pair_ok and "aucune des deux" in other.pair_detail


def test_the_quality_step_names_the_failed_check() -> None:
    view = make_view("blocage_vitesse")
    assert view.diagnosis_at(ONSET + 30.0).quality_ok
    state = view.diagnosis_at(ONSET + 120.0)
    assert state.label == LABEL_SENSOR_SUSPECT and not state.quality_ok
    assert state.failures == (("speed", "blocage", ONSET + 59.0),)
    assert state.pair_ok  # step 2 is not read once step 1 concluded


def test_residuals_and_alarms_come_from_the_package() -> None:
    view = make_view("refroidissement")
    raw = slow_residuals(view.run)
    for key, source in SOURCE.items():
        np.testing.assert_array_equal(view.residuals[key].r, raw[source])
    assert (view.residuals["r_T"].t_alarm, view.residuals["r_T"].direction) == (ALARM, 1)
    assert (view.residuals["r_i"].t_alarm, view.residuals["r_i"].direction) == (None, 0)
    assert (view.k, view.t_p) == (K_SIGMA, T_P) == (3.0, 10.0)


@pytest.mark.parametrize(
    ("scenario", "label", "size"),
    [
        (Scenario("machine", "friction", None, 2.0), LABEL_OVERLOAD, 2.0),
        (Scenario("machine", "cooling", None, 0.3), LABEL_COOLING, 0.3),
        (Scenario("capteur", "offset", "speed", -5.0), label_sensor_faulty("speed"), -5.0),
        (Scenario("capteur", "stuck", "temp_b", 3.0), LABEL_SENSOR_SUSPECT, None),
        (Scenario("capteur", "saturation", "current", 0.0), LABEL_SENSOR_SUSPECT, None),
    ],
)
def test_fault_of_uses_the_catalogue(scenario: Scenario, label: str, size: float | None) -> None:
    spec = fault_of(scenario)
    assert spec is not None and (spec.label, spec.size) == (label, size)
    assert fault_of(Scenario()) is None


def test_simulate_wires_a_simulated_machine() -> None:
    # Unfitted machine and short calibration runs: the real build takes 40 s (run by the app).
    plant = draw_plant(ILLUSTRATIVE_TWIN, np.random.default_rng(7))
    machine = Machine("p", plant, ILLUSTRATIVE_TWIN, offset_a=0.05, offset_b=-0.1)
    rng = np.random.default_rng(0)
    cal = Calibration.fit(
        [generate_run(machine, rng, duration=1200.0) for _ in range(2)], method="pooled"
    )
    view = simulate(
        CalibratedMachine(machine, cal, seed=7), Scenario("capteur", "offset", "temp_a", 4.0)
    )
    assert view.onset_s == 1200.0 and view.truth == label_sensor_faulty("temp_a")
    assert view.t.size == 3600 and view.twin is ILLUSTRATIVE_TWIN  # 0 to 3599 s
    assert view.channels["temp_b"].predicted is None
    # st.cache_data pickles the view: the copy replays the same diagnosis.
    again = pickle.loads(pickle.dumps(view))  # noqa: S301 (our own object, in memory)
    assert again.diagnosis_at(2400.0) == view.diagnosis_at(2400.0)
