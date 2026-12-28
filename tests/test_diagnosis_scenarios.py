"""Scenario generation: profiles, catalogue, ambient smoothing and a short simulated run."""

import numpy as np
import pytest

from motor_twin.acquisition.sensors import encoder_speed_resolution
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_OVERLOAD,
    LABEL_SENSOR_SUSPECT,
    GroundTruth,
    label_sensor_faulty,
)
from motor_twin.diagnosis.scenarios import (
    Machine,
    family_of,
    fault_catalogue,
    fault_spec,
    generate_run,
    random_profile,
    size_bin_of,
    smooth_ambient,
    voltage_profile,
)
from motor_twin.models.plant import draw_plant
from motor_twin.models.twin import ILLUSTRATIVE_TWIN


def test_voltage_profile_levels_ramps_and_corners() -> None:
    u, corners = voltage_profile((24, 16, 20), hold=600.0, ramp=30.0, t_end=1800.0)
    assert corners == [0.0, 600.0, 630.0, 1200.0, 1230.0, 1800.0]
    assert u(0.0) == 24.0 and u(600.0) == 24.0 and u(615.0) == pytest.approx(20.0)
    assert u(630.0) == 16.0 and u(1100.0) == 16.0 and u(1230.0) == 20.0 and u(5000.0) == 20.0


def test_random_profile_is_seeded_and_within_the_stated_ranges() -> None:
    u1, c1 = random_profile(np.random.default_rng(3))
    u2, c2 = random_profile(np.random.default_rng(3))
    assert c1 == c2 and u1(1234.5) == u2(1234.5)
    assert c1 != random_profile(np.random.default_rng(4))[1]
    volts = [u1(x) for x in np.arange(0.0, 3600.0, 10.0)]
    assert min(volts) >= 15.0 and max(volts) <= 26.0
    # level k starts at the sum of the previous holds, each hold 300 to 600 s
    starts = c1[1:-1:2]
    holds = np.diff([0.0, *starts])
    assert np.all((holds >= 300) & (holds <= 600))
    assert np.allclose(np.diff(c1[1:-1])[::2], 30.0)  # 30 s ramps


def test_catalogue_matches_the_brief() -> None:
    cat = fault_catalogue()
    assert len(cat) == 76
    assert len({(s.kind, s.channel, s.size) for s in cat}) == 76
    machine = [s for s in cat if s.channel is None]
    assert {(s.kind, s.size) for s in machine} >= {("overload", 0.1), ("friction", 4.0)}
    assert {s.label for s in machine} == {LABEL_OVERLOAD, LABEL_COOLING}
    cur = [s for s in cat if s.channel == "current" and s.kind in ("offset", "drift")]
    assert sorted({abs(s.size) for s in cur if s.size}) == [0.3, 0.6, 1.0]
    assert all(s.label == label_sensor_faulty("current") for s in cur)
    suspects = [s for s in cat if s.kind in ("stuck", "saturation", "noise")]
    assert {s.label for s in suspects} == {LABEL_SENSOR_SUSPECT}
    assert {s.channel for s in suspects if s.kind == "stuck"} == {
        "current",
        "speed",
        "temp_a",
        "temp_b",
        "t_amb",
    }
    assert not any(s.kind == "drift" and s.channel == "speed" for s in cat)


def test_fault_spec_validation_family_and_size_bin() -> None:
    spec = fault_spec("drift", "temp_b", -2.0)
    assert spec.label == label_sensor_faulty("temp_b") and spec.size_bin == 2
    assert fault_spec("overload", None, 0.4).size_bin == 3
    assert fault_spec("offset", "temp_a", 3.0).size_bin == 0  # not a catalogued size
    for bad in (
        lambda: fault_spec("overload", "current", 0.1),
        lambda: fault_spec("offset", "current", None),
        lambda: fault_spec("stuck", "speed", 1.0),
        lambda: fault_spec("offset", "voltage", 1.0),
        lambda: fault_spec("melt", None, 1.0),
    ):
        with pytest.raises(ValueError):
            bad()
    truth = GroundTruth("x", "offset", 100.0, -5.0, "speed")
    assert family_of(truth) == "décalage (vitesse)" and size_bin_of(truth) == 2
    assert family_of(GroundTruth("sain")) == "sain" and size_bin_of(GroundTruth("sain")) == 0


def test_smooth_ambient_is_a_causal_moving_average() -> None:
    x = np.arange(10.0)
    out = smooth_ambient(x, window=4)
    np.testing.assert_allclose(out[:4], [0.0, 0.5, 1.0, 1.5])  # expanding mean at the start
    np.testing.assert_allclose(out[4:], [2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    assert smooth_ambient(np.full(100, 25.0)).tolist() == [25.0] * 100


@pytest.fixture(scope="module")
def machine() -> Machine:
    plant = draw_plant(ILLUSTRATIVE_TWIN, np.random.default_rng(5))
    return Machine("t", plant, ILLUSTRATIVE_TWIN, offset_a=0.1, offset_b=-0.2)


def test_healthy_run_has_the_documented_channels_and_quantization(machine: Machine) -> None:
    run = generate_run(machine, np.random.default_rng(1), duration=900.0)
    assert run.truth.kind == "none" and run.t[-1] == 899.0
    q = encoder_speed_resolution(600, 1.0)
    speed = run.measured["speed"]
    assert np.allclose(speed / q - 0.5, np.round(speed / q - 0.5))  # on the mid-rise grid of step q
    # probes: step 0.03125 degC, offsets applied (A reads 0.3 degC above B plus noise)
    assert np.allclose(run.measured["temp_a"] / 0.03125 % 1.0, 0.5)
    assert abs(np.mean(run.measured["temp_a"] - run.measured["temp_b"]) - 0.3) < 0.02
    assert set(run.predicted) == {"current", "speed", "temperature", "temp_a_star", "temp_b_star"}
    assert np.array_equal(run.predicted["temp_a_star"], run.predicted["temp_b_star"])
    assert abs(float(np.mean(run.measured["t_amb"])) - 25.0) < 4.0
    assert run.measured["voltage"].min() >= 15.0 - 1e-9


def test_faults_are_injected_at_the_onset(machine: Machine) -> None:
    stuck = generate_run(
        machine,
        np.random.default_rng(2),
        fault_spec("stuck", "temp_a"),
        duration=900.0,
        onset=300.0,
    )
    assert stuck.truth.onset_s == 300.0 and stuck.truth.label == LABEL_SENSOR_SUSPECT
    assert np.ptp(stuck.measured["temp_a"][300:]) == 0.0 and np.ptp(stuck.measured["temp_a"]) > 0
    off = generate_run(
        machine,
        np.random.default_rng(2),
        fault_spec("offset", "current", 1.0),
        duration=900.0,
        onset=300.0,
    )
    ref = generate_run(machine, np.random.default_rng(2), duration=900.0)
    # same seed: the offset is the only difference (noise is added before the fault)
    np.testing.assert_allclose(
        (off.measured["current"] - ref.measured["current"])[300:], 1.0, atol=2e-3
    )
    np.testing.assert_array_equal(off.measured["current"][:300], ref.measured["current"][:300])
    over = generate_run(
        machine,
        np.random.default_rng(2),
        fault_spec("overload", None, 0.4),
        duration=900.0,
        onset=300.0,
    )
    assert np.mean(over.measured["current"][600:]) > np.mean(
        over.measured["current"][:300]
    ) + 0.2 or (np.mean(over.measured["speed"][600:]) < np.mean(over.measured["speed"][:300]))


def test_onset_is_drawn_uniformly_in_the_stated_range(machine: Machine) -> None:
    onsets = [
        generate_run(
            machine, np.random.default_rng(s), fault_spec("offset", "speed", 2.0), duration=300.0
        ).truth.onset_s
        for s in range(6)
    ]
    assert all(o is not None and 900.0 <= o <= 2100.0 for o in onsets)
    assert len(set(onsets)) == 6
