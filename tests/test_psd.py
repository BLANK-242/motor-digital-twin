import numpy as np
import pytest

from motor_twin.signal.psd import welch_psd

FS = 1000.0  # Hz


def test_white_noise_psd_integrates_to_variance():
    rng = np.random.default_rng(0)
    sigma = 2.0
    x = rng.normal(0.0, sigma, 2**16)
    f, psd = welch_psd(x, FS, nperseg=1024)
    power = float(np.sum(psd) * (f[1] - f[0]))
    # The estimate of the total power is the sample variance: relative std ~ sqrt(2/N) = 0.55 %
    # for N = 65536, a little more with the Hann window. 3 % is more than 5 standard deviations
    # (seeded, so also deterministic).
    assert power == pytest.approx(sigma**2, rel=0.03)
    # Flat spectrum: the density is sigma^2 / (fs/2) away from the edges.
    assert np.median(psd) == pytest.approx(sigma**2 / (FS / 2), rel=0.1)


def test_sine_carries_half_amplitude_squared():
    amp = 1.5
    t = np.arange(8000) / FS
    x = amp * np.sin(2 * np.pi * 100.0 * t)  # on-bin for nperseg = 1000 (df = 1 Hz)
    f, psd = welch_psd(x, FS, nperseg=1000)
    power = float(np.sum(psd) * (f[1] - f[0]))
    # Deterministic signal, on-bin: the only error is the Hann-window leakage cross-terms,
    # far below 1 %.
    assert power == pytest.approx(amp**2 / 2, rel=0.01)
    assert f[int(np.argmax(psd))] == pytest.approx(100.0)


def test_default_nperseg_and_does_not_mutate_input():
    x = np.random.default_rng(1).normal(size=100)
    before = x.copy()
    f, psd = welch_psd(x, FS)  # n < 256: segment = whole record
    assert f.size == psd.size == 51
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize(
    "x, fs, nperseg",
    [
        (np.ones((2, 10)), FS, None),
        (np.array([1.0, np.nan, 2.0]), FS, None),
        (np.array([1.0 + 1j, 2.0]), FS, None),
        ([1.0], FS, None),
        (np.ones(10), 0.0, None),
        (np.ones(10), float("inf"), None),
        (np.ones(10), FS, 11),
        (np.ones(10), FS, 1),
        (np.ones(10), FS, 4.5),
    ],
)
def test_rejects_bad_input(x, fs, nperseg):
    with pytest.raises(ValueError):
        welch_psd(x, fs, nperseg)
