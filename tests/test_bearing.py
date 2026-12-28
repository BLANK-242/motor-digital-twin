import dataclasses
import math

import pytest

from motor_twin.signal.bearing import BearingGeometry, FaultFrequencies, fault_frequencies

# MADE-UP geometry for the tests (not a real bearing, not from any datasheet).
GEOM = BearingGeometry(n_balls=7, ball_diameter=8.0, pitch_diameter=40.0, contact_angle_deg=0.0)
FR = 25.0  # Hz


def test_hand_computed_values_at_zero_contact_angle():
    # d/D = 0.2, cos 0 = 1: BPFO = 3.5*25*0.8, BPFI = 3.5*25*1.2, FTF = 12.5*0.8,
    # BSF = (40/16)*25*(1 - 0.04).
    ff = fault_frequencies(GEOM, FR)
    assert ff.bpfo == pytest.approx(70.0)
    assert ff.bpfi == pytest.approx(105.0)
    assert ff.ftf == pytest.approx(10.0)
    assert ff.bsf == pytest.approx(60.0)


def test_bpfo_plus_bpfi_is_nb_fr():
    geom = BearingGeometry(9, 6.0, 30.0, 15.0)
    ff = fault_frequencies(geom, 29.95)
    assert ff.bpfo + ff.bpfi == pytest.approx(9 * 29.95, rel=1e-12)


def test_nb_times_ftf_is_bpfo():
    geom = BearingGeometry(9, 6.0, 30.0, 15.0)
    ff = fault_frequencies(geom, 29.95)
    assert 9 * ff.ftf == pytest.approx(ff.bpfo, rel=1e-12)


def test_contact_angle_is_in_degrees():
    # At phi = 90 degrees cos phi = 0 (to 6e-17 in radians): the d/D term vanishes.
    geom = BearingGeometry(8, 7.0, 35.0, 90.0)
    ff = fault_frequencies(geom, 20.0)
    assert ff.bpfo == pytest.approx(8 * 20.0 / 2, rel=1e-12)
    assert ff.bpfi == pytest.approx(8 * 20.0 / 2, rel=1e-12)
    assert ff.bsf == pytest.approx(35.0 / (2 * 7.0) * 20.0, rel=1e-12)


def test_scales_linearly_with_fr():
    a, b = fault_frequencies(GEOM, 10.0), fault_frequencies(GEOM, 30.0)
    assert b.bpfo == pytest.approx(3 * a.bpfo)
    assert b.bsf == pytest.approx(3 * a.bsf)


def test_dataclasses_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        GEOM.n_balls = 3  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        fault_frequencies(GEOM, FR).bpfo = 1.0  # type: ignore[misc]
    assert isinstance(fault_frequencies(GEOM, FR), FaultFrequencies)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_balls": 0, "ball_diameter": 8.0, "pitch_diameter": 40.0},
        {"n_balls": 7.0, "ball_diameter": 8.0, "pitch_diameter": 40.0},
        {"n_balls": True, "ball_diameter": 8.0, "pitch_diameter": 40.0},
        {"n_balls": 7, "ball_diameter": 0.0, "pitch_diameter": 40.0},
        {"n_balls": 7, "ball_diameter": 40.0, "pitch_diameter": 40.0},
        {"n_balls": 7, "ball_diameter": 8.0, "pitch_diameter": math.inf},
        {"n_balls": 7, "ball_diameter": 8.0, "pitch_diameter": 40.0, "contact_angle_deg": -1.0},
        {"n_balls": 7, "ball_diameter": 8.0, "pitch_diameter": 40.0, "contact_angle_deg": 91.0},
        {"n_balls": 7, "ball_diameter": 8.0, "pitch_diameter": 40.0, "contact_angle_deg": math.nan},
    ],
)
def test_rejects_bad_geometry(kwargs):
    with pytest.raises(ValueError):
        BearingGeometry(**kwargs)


@pytest.mark.parametrize("fr", [0.0, -5.0, math.nan, math.inf])
def test_rejects_bad_fr(fr):
    with pytest.raises(ValueError):
        fault_frequencies(GEOM, fr)
