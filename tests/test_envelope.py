import numpy as np
import pytest

from motor_twin.signal.envelope import envelope, envelope_spectrum

FS = 12_000.0  # Hz
T = np.arange(12_000) / FS  # exactly 1 s: df = 1 Hz
FC, FM, M = 3000.0, 50.0, 0.6  # carrier (Hz), modulation (Hz), modulation depth (-)
AM = (1.0 + M * np.cos(2 * np.pi * FM * T)) * np.cos(2 * np.pi * FC * T)


def test_am_signal_gives_line_at_fm_of_amplitude_m():
    f, amp = envelope_spectrum(AM, FS, (2000.0, 4000.0))
    peak = int(np.argmax(amp))
    assert f[peak] == pytest.approx(FM)
    # On-bin line; the band-pass (sidebands at 2950 / 3050 Hz, deep in the pass band) and the
    # Hann window leave only edge effects of the filter: 2 % as specified.
    assert amp[peak] == pytest.approx(M, rel=0.02)


def test_band_excluding_carrier_gives_almost_nothing():
    _, amp_in = envelope_spectrum(AM, FS, (2000.0, 4000.0))
    _, amp_out = envelope_spectrum(AM, FS, (500.0, 1000.0))
    # The doubled-order band-pass rejects 3 kHz by > 100 dB (136 dB computed), so only
    # numerical residue is left: measured 0.3 % of the in-band line, bound set at 1 %.
    assert np.max(amp_out) < 0.01 * np.max(amp_in)


def test_envelope_of_pure_carrier_is_its_amplitude():
    x = 2.0 * np.cos(2 * np.pi * FC * T)
    env = envelope(x, FS, (2000.0, 4000.0))
    # Ignore the first and last 50 ms (filter and Hilbert edge effects).
    core = env[600:-600]
    assert core.mean() == pytest.approx(2.0, rel=0.01)
    assert np.all(env >= 0)


def test_input_is_not_mutated_and_length_kept():
    x = AM.copy()
    env = envelope(x, FS, (2000.0, 4000.0))
    np.testing.assert_array_equal(x, AM)
    assert env.shape == x.shape


@pytest.mark.parametrize(
    "band",
    [
        (0.0, 1000.0),
        (-5.0, 1000.0),
        (2000.0, 1000.0),
        (1000.0, 1000.0),
        (1000.0, 6000.0),
        (1000.0, 7000.0),
        (float("nan"), 1000.0),
        (1000.0, float("inf")),
    ],
)
def test_rejects_bad_band(band):
    with pytest.raises(ValueError):
        envelope(AM, FS, band)


@pytest.mark.parametrize(
    "x, fs",
    [
        (np.ones((2, 100)), FS),
        (np.array([1.0, np.nan]), FS),
        (np.array([1.0 + 1j, 2.0]), FS),
        ([1.0], FS),
        (AM, 0.0),
    ],
)
def test_rejects_bad_signal(x, fs):
    with pytest.raises(ValueError):
        envelope_spectrum(x, fs, (2000.0, 4000.0))


def test_rejects_bad_order():
    with pytest.raises(ValueError):
        envelope(AM, FS, (2000.0, 4000.0), order=0)
