import numpy as np
import pytest

from motor_twin.signal.indicators import (
    crest_factor,
    harmonic_amplitudes,
    kurtosis,
    line_amplitude,
    peak,
    rms,
)

FS = 1000.0  # Hz
T = np.arange(1000) / FS  # exactly 1 s: df = 1 Hz
SINE = 2.0 * np.sin(2 * np.pi * 50.0 * T)  # integer number of cycles


def test_sine_rms_crest_and_kurtosis():
    assert rms(SINE) == pytest.approx(2.0 / np.sqrt(2.0), rel=1e-9)
    assert peak(SINE) == pytest.approx(2.0, rel=1e-9)
    assert crest_factor(SINE) == pytest.approx(np.sqrt(2.0), rel=1e-6)
    assert kurtosis(SINE) == pytest.approx(1.5, rel=1e-6)


def test_gaussian_kurtosis_is_three():
    x = np.random.default_rng(0).normal(size=100_000)
    # Sample kurtosis of Gaussian data has std sqrt(24/N) = 0.0155 for N = 1e5: 0.1 is > 6 std.
    assert kurtosis(x) == pytest.approx(3.0, abs=0.1)


def test_impulsive_signal_has_high_kurtosis_and_crest():
    x = np.zeros(1000)
    x[::100] = 1.0
    assert kurtosis(x) > 5.0
    assert crest_factor(x) > 3.0


def test_rms_is_not_peak_over_sqrt2_for_several_components():
    # Two lines of amplitude 1 and 0.5: RMS comes from the samples, sqrt((1 + 0.25)/2).
    x = np.sin(2 * np.pi * 50.0 * T) + 0.5 * np.sin(2 * np.pi * 120.0 * T)
    assert rms(x) == pytest.approx(np.sqrt(1.25 / 2.0), rel=1e-6)


def test_harmonics_of_synthetic_signal_are_recovered():
    x = (
        1.0 * np.sin(2 * np.pi * 25.0 * T)
        + 0.5 * np.sin(2 * np.pi * 50.0 * T + 0.3)
        + 0.25 * np.sin(2 * np.pi * 75.0 * T + 1.0)
        + 0.8 * np.sin(2 * np.pi * 70.0 * T)  # not a harmonic: must be ignored
    )
    amps = harmonic_amplitudes(x, FS, 25.0)
    assert set(amps) == {1, 2, 3}
    # On-bin lines with a Hann window: the main-lobe leakage of a line 25 Hz away is zero,
    # the others are < 1e-3 of their own amplitude; 1 % is ample.
    assert amps[1] == pytest.approx(1.0, rel=0.01)
    assert amps[2] == pytest.approx(0.5, rel=0.01)
    assert amps[3] == pytest.approx(0.25, rel=0.01)


def test_harmonic_tolerance_absorbs_off_bin_speed():
    x = np.sin(2 * np.pi * 25.4 * T)  # fr = 25.4 Hz is 0.4 bin off
    # Hann scalloping loses at most 1.42 dB (15 %) off-bin: the nearest bin keeps > 80 %.
    assert harmonic_amplitudes(x, FS, 25.4, orders=(1,), tol_bins=1)[1] > 0.8


def test_line_amplitude_picks_largest_within_tolerance():
    f = np.arange(0.0, 10.0)
    amp = np.array([0, 1, 5, 2, 0, 0, 0, 0, 9, 0], dtype=float)
    assert line_amplitude(f, amp, 3.0, 1.0) == 5.0
    assert line_amplitude(f, amp, 3.0, 0.0) == 2.0
    assert line_amplitude(f, amp, 7.5, 1.0) == 9.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: rms([]),
        lambda: rms([1.0, np.nan]),
        lambda: rms(np.ones((2, 2))),
        lambda: crest_factor(np.zeros(5)),
        lambda: kurtosis(np.ones(5)),
        lambda: line_amplitude([0.0, 1.0], [1.0, 2.0], 5.0, 0.5),
        lambda: line_amplitude([0.0, 1.0], [1.0], 0.0, 0.5),
        lambda: line_amplitude([0.0, 1.0], [1.0, 2.0], 0.0, -1.0),
        lambda: harmonic_amplitudes(SINE, FS, 0.0),
        lambda: harmonic_amplitudes(SINE, FS, 200.0, orders=(1, 3)),  # 600 Hz > fs/2
        lambda: harmonic_amplitudes(SINE, FS, 25.0, orders=(0,)),
        lambda: harmonic_amplitudes(SINE, FS, 25.0, orders=()),
        lambda: harmonic_amplitudes(SINE, FS, 25.0, tol_bins=-1),
    ],
)
def test_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()
