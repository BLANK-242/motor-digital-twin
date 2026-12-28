import numpy as np
import pytest

from motor_twin.acquisition.sampling import (
    alias_frequency,
    nyquist_ok,
    quantization_snr_db,
    quantization_step,
    quantize,
    saturation_mask,
    snr_db,
)


def test_nyquist_criterion():
    assert nyquist_ok(100.0, 250.0)
    assert not nyquist_ok(100.0, 200.0)


@pytest.mark.parametrize(
    ("f", "fs", "expected"),
    [(250, 1000, 250), (900, 1000, 100), (1600, 1000, 400), (1000, 1000, 0)],
)
def test_alias_frequency(f, fs, expected):
    assert alias_frequency(f, fs) == pytest.approx(expected)


def test_quantizer_levels_and_error_bound():
    n_bits, full_scale = 3, 1.0
    x = np.linspace(-1.0, 1.0, 10_001)
    xq = quantize(x, n_bits, full_scale)
    q = 2 * full_scale / 2**n_bits
    assert len(np.unique(xq)) == 2**n_bits
    assert np.max(np.abs(xq - x)) <= q / 2 + 1e-12


def test_quantization_snr_matches_theory():
    n_bits = 8
    t = np.arange(200_000) / 48_000.0
    x = np.sin(2 * np.pi * 997.0 * t)  # full-scale sine, frequency not locked to fs
    measured = snr_db(x, quantize(x, n_bits))
    assert quantization_snr_db(n_bits) == pytest.approx(49.93, abs=0.01)
    assert measured == pytest.approx(quantization_snr_db(n_bits), abs=0.5)


def test_snr_of_identical_signals_is_infinite():
    x = np.ones(10)
    assert snr_db(x, x) == float("inf")


def test_quantization_step_matches_bipolar_range():
    assert quantization_step(16, 5.0) == pytest.approx(10.0 / 2**16)


def test_alias_of_negative_frequency_is_its_absolute_value():
    assert alias_frequency(-900.0, 1000.0) == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("clean", "noisy"),
    [
        (np.ones(10), np.ones(11)),  # shape mismatch must not broadcast
        (np.ones(10), np.full(10, np.nan)),
        (np.ones((2, 5)), np.ones((2, 5))),
    ],
)
def test_snr_rejects_bad_inputs(clean, noisy):
    with pytest.raises(ValueError):
        snr_db(clean, noisy)


@pytest.mark.parametrize(
    "call",
    [
        lambda: quantize([0.1, np.inf], 8),
        lambda: quantize([0.1], 8, full_scale=float("nan")),
        lambda: alias_frequency(10.0, float("nan")),
        lambda: nyquist_ok(10.0, 0.0),
    ],
)
def test_rejects_non_finite_parameters(call):
    with pytest.raises(ValueError):
        call()


def test_saturation_mask_flags_exactly_the_samples_outside_the_range():
    x = np.array([-1.5, -1.0, -0.2, 0.0, 1.0, 1.0001, 3.0])
    assert saturation_mask(x, 1.0).tolist() == [True, False, False, False, False, True, True]
    assert saturation_mask(x).tolist() == saturation_mask(x, 1.0).tolist()


def test_saturation_mask_agrees_with_quantizer_error_bound():
    # Inside the range the quantizer error is <= q/2; outside it exceeds q/2 (saturation).
    x = np.linspace(-2.0, 2.0, 4001)
    q = quantization_step(6, 1.0)
    error = np.abs(quantize(x, 6, 1.0) - x)
    mask = saturation_mask(x, 1.0)
    assert np.all(error[~mask] <= q / 2 + 1e-12)
    assert np.all(error[mask] > q / 2)


def test_saturation_mask_does_not_modify_input_and_scales_with_full_scale():
    x = np.array([0.5, 2.5, -2.5])
    before = x.copy()
    assert saturation_mask(x, 2.0).tolist() == [False, True, True]
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize(
    "call",
    [
        lambda: saturation_mask([0.1, np.nan]),
        lambda: saturation_mask([0.1, np.inf]),
        lambda: saturation_mask([0.1], full_scale=0.0),
        lambda: saturation_mask([0.1], full_scale=float("nan")),
    ],
)
def test_saturation_mask_rejects_bad_inputs(call):
    with pytest.raises(ValueError):
        call()
