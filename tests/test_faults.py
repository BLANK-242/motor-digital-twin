import numpy as np
import pytest

from motor_twin.acquisition.faults import (
    AddedNoise,
    Drift,
    Offset,
    Saturation,
    Stuck,
    apply_faults,
)


def test_drift_offset_and_window_boundaries():
    t = np.arange(6, dtype=float)
    x = np.arange(10, 16, dtype=float)
    # Drift adds rate·(t − start): 0 at t = start, 2 one second later, nothing from t = end.
    np.testing.assert_array_equal(
        Drift(start=2, end=4, rate=2).apply(t, x), [10, 11, 12, 15, 14, 15]
    )
    np.testing.assert_array_equal(
        Offset(start=2, end=4, offset=3).apply(t, x), [10, 11, 15, 16, 14, 15]
    )
    np.testing.assert_array_equal(
        Drift(start=2, end=4, rate=1).active(t), [False, False, True, True, False, False]
    )


def test_stuck_default_explicit_and_first_sample():
    t = np.arange(5, dtype=float)
    x = np.array([4.0, 5.0, 6.0, 7.0, 8.0])
    np.testing.assert_array_equal(Stuck(start=2).apply(t, x), [4, 5, 5, 5, 5])
    np.testing.assert_array_equal(Stuck(start=1, value=-2).apply(t, x), [4, -2, -2, -2, -2])
    np.testing.assert_array_equal(Stuck(start=0).apply(t, x), [4, 4, 4, 4, 4])


def test_saturation_and_fault_after_record():
    t = np.arange(5, dtype=float)
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    np.testing.assert_array_equal(
        Saturation(start=0, low=-1, high=1).apply(t, x), [-1, -1, 0, 1, 1]
    )
    np.testing.assert_array_equal(Offset(start=8, offset=4).apply(t, x), x)


def test_noise_statistics_and_seed_reproducibility():
    count, rms = 20_000, 0.4
    t = np.arange(count, dtype=float)
    x = np.zeros(count)
    fault = AddedNoise(start=0, rms=rms)
    first = fault.apply(t, x, 12)
    # Sampling variability of a Gaussian standard deviation is about 1/sqrt(2n), well below 5% here.
    assert np.std(first, ddof=1) == pytest.approx(rms, rel=0.05)
    # The mean of 20 000 draws has a standard error rms/sqrt(n) = 0.0028: 0.01 is 3.5 of them.
    assert np.mean(first) == pytest.approx(0.0, abs=0.01)
    np.testing.assert_array_equal(first, fault.apply(t, x, 12))
    assert not np.array_equal(first, fault.apply(t, x, 13))


def test_inputs_are_not_modified_and_output_is_new():
    t = np.arange(4, dtype=float)
    x = np.arange(4, dtype=float)
    t_before, x_before = t.copy(), x.copy()
    result = Offset(start=1, offset=2).apply(t, x)
    np.testing.assert_array_equal(t, t_before)
    np.testing.assert_array_equal(x, x_before)
    assert result is not x


def test_apply_faults_order_and_seeded_noise():
    t = np.arange(4, dtype=float)
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    offset = Offset(start=0, offset=1)
    saturation = Saturation(start=0, low=-1, high=1)
    first = apply_faults(t, x, [offset, saturation])
    second = apply_faults(t, x, [saturation, offset])
    assert not np.array_equal(first, second)
    faults = [AddedNoise(start=0, rms=0.2), Offset(start=0, offset=1)]
    np.testing.assert_array_equal(apply_faults(t, x, faults, 5), apply_faults(t, x, faults, 5))
    np.testing.assert_array_equal(apply_faults(t, x, [], 5), x)


def test_apply_faults_shares_one_generator_between_noise_faults():
    t = np.arange(1000, dtype=float)
    x = np.zeros(1000)
    noise = AddedNoise(start=0, rms=1.0)
    twice = apply_faults(t, x, [noise, noise], 3)
    # One shared Generator: the second fault draws new numbers, so the sum is not 2 x one draw.
    assert not np.allclose(twice, 2 * noise.apply(t, x, 3))
    # Two independent N(0, 1) draws add to a variance of 2; its estimate over 1000 samples has a
    # relative standard error sqrt(2/n) = 4.5 %, so 15 % is about 3 of them.
    assert np.var(twice) == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Offset(start=1, end=1, offset=0),
        lambda: Offset(start=float("nan"), offset=0),
        lambda: AddedNoise(start=0, rms=-1),
        lambda: Saturation(start=0, low=1, high=1),
        lambda: Saturation(start=0),
        lambda: Saturation(start=0, low=float("nan"), high=1),
        lambda: Drift(start=0, rate=float("inf")),
        lambda: Offset(start=0, offset=float("nan")),
        lambda: Stuck(start=0, value=float("inf")),
    ],
)
def test_invalid_fault_parameters(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    ("t", "x"),
    [
        ([0, 1], [0]),
        ([0, 1], [0, np.nan]),
        ([0, 0], [0, 1]),
        ([[0, 1]], [[0, 1]]),
    ],
)
def test_invalid_signals(t, x):
    with pytest.raises(ValueError):
        Offset(start=0, offset=1).apply(t, x)


def test_empty_signal_rejected():
    with pytest.raises(ValueError):
        Offset(start=0, offset=1).apply([], [])
