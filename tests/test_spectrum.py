import numpy as np
import pytest

from motor_twin.signal.spectrum import dominant_frequency, single_sided_spectrum

FS = 1000.0  # Hz
T = np.arange(1000) / FS  # exactly 1 s, so the frequency resolution is 1 Hz


@pytest.mark.parametrize("window", ["hann", None])
def test_sine_peak_has_true_amplitude_and_frequency(window):
    x = 2.0 * np.sin(2 * np.pi * 50.0 * T)
    f, a = single_sided_spectrum(x, FS, window)
    peak = int(np.argmax(a))
    assert f[peak] == pytest.approx(50.0)
    assert a[peak] == pytest.approx(2.0, rel=1e-6)


def test_dc_component_is_not_doubled():
    x = 0.5 + np.sin(2 * np.pi * 50.0 * T)
    _, a = single_sided_spectrum(x, FS, None)
    assert a[0] == pytest.approx(0.5, rel=1e-9)


def test_dominant_frequency_ignores_dc():
    x = 3.0 + 0.2 * np.sin(2 * np.pi * 120.0 * T)
    assert dominant_frequency(x, FS) == pytest.approx(120.0)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        single_sided_spectrum([1.0], FS)
    with pytest.raises(ValueError):
        single_sided_spectrum([1.0, 2.0], 0.0)


@pytest.mark.parametrize(
    "bad",
    [np.ones((2, 10)), np.array([1.0, np.nan, 2.0]), np.array([1.0 + 1j, 2.0])],
)
def test_rejects_non_1d_non_finite_or_complex_input(bad):
    with pytest.raises(ValueError):
        single_sided_spectrum(bad, FS)


def test_rejects_non_finite_fs():
    with pytest.raises(ValueError):
        single_sided_spectrum(np.ones(10), float("nan"))


def test_dominant_frequency_rejects_complex_input():
    with pytest.raises(ValueError):
        dominant_frequency(np.exp(2j * np.pi * 50.0 * T), FS)
