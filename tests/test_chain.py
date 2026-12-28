"""Simulated acquisition chain: filter, sampling, noise, ADC (software simulation)."""

from typing import cast

import numpy as np
import pytest
from scipy.signal import butter, freqs

from motor_twin.acquisition.chain import (
    AcquisitionChain,
    Adc,
    AntiAliasingFilter,
)
from motor_twin.acquisition.faults import Drift, Stuck
from motor_twin.acquisition.sampling import alias_frequency, quantization_snr_db, snr_db
from motor_twin.signal.spectrum import single_sided_spectrum

FS_ANALOG = 100_000.0
FE = 1_000.0
M = 100
T_SKIP = 0.5  # s of start-up discarded (filter time constants are a few ms)
T_WIN = 2.0  # s analysed: delta_f = 0.5 Hz, so 25, 50, 300 and 950 Hz are on bins


def _sine(freq, amp=1.0, duration=T_SKIP + T_WIN, fs=FS_ANALOG):
    t = np.arange(round(duration * fs)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def _line(res, f_target):
    """Peak amplitude of the spectrum line at f_target (Hann window, window after T_SKIP)."""
    x = res.x[res.t >= T_SKIP]
    f, a = single_sided_spectrum(x, FE, "hann")
    return float(a[int(np.argmin(np.abs(f - f_target)))])


def test_ideal_chain_aliases_950_hz_to_50_hz_with_full_amplitude():
    amp = 0.7
    x_analog = _sine(950.0, amp)
    res = AcquisitionChain(FE).acquire(x_analog, FS_ANALOG, t0=0.25)
    np.testing.assert_array_equal(res.x_sampled, x_analog[::M])
    np.testing.assert_array_equal(res.x, res.x_sampled)
    np.testing.assert_allclose(res.t, 0.25 + np.arange(x_analog.size // M) / FE, rtol=0, atol=1e-12)
    assert res.fe == FE
    assert not res.saturated.any()
    f, a = single_sided_spectrum(res.x[res.t >= 0.25 + T_SKIP], FE, "hann")
    assert f[int(np.argmax(a))] == pytest.approx(alias_frequency(950.0, FE))  # 50 Hz
    # On-bin Hann window: only floating-point rounding remains, hence 1e-6.
    assert a.max() == pytest.approx(amp, rel=1e-6)
    # One line only: a Hann window spreads an on-bin line over its 2 neighbour bins (half the
    # amplitude each); everything farther away must be ~0.
    assert not np.any((np.abs(f - 50.0) > 1.0) & (a > 1e-6 * amp))


@pytest.mark.parametrize("f_in", [25.0, 300.0, 950.0])
def test_filter_amplitude_matches_analog_gain(f_in):
    flt = AntiAliasingFilter(300.0, 4)
    res = AcquisitionChain(FE, aa_filter=flt).acquire(_sine(f_in), FS_ANALOG)
    expected = float(flt.analog_gain(f_in))
    # Bilinear transform error is 0.11 % at 950 Hz; 0.5 % bound leaves margin.
    assert _line(res, alias_frequency(f_in, FE)) == pytest.approx(expected, rel=0.005)


def test_filter_attenuates_950_hz_by_40_db_and_it_appears_at_50_hz():
    flt = AntiAliasingFilter(300.0, 4)
    res = AcquisitionChain(FE, aa_filter=flt).acquire(_sine(950.0), FS_ANALOG)
    f, a = single_sided_spectrum(res.x[res.t >= T_SKIP], FE, "hann")
    assert f[int(np.argmax(a))] == pytest.approx(50.0)
    assert a.max() == pytest.approx(0.00994, rel=0.01)  # 1/sqrt(1 + (950/300)^8) = 0.00994


def test_analog_gain_theory():
    flt = AntiAliasingFilter(300.0, 4)
    assert float(flt.analog_gain(0.0)) == 1.0
    assert float(flt.analog_gain(300.0)) == pytest.approx(1 / np.sqrt(2))
    assert float(flt.analog_gain(-300.0)) == pytest.approx(1 / np.sqrt(2))
    f = np.array([3_000.0, 10_000.0])
    # At f = 10 fc the neglected "1 +" changes the gain by 0.5 * 10^-8 relative.
    np.testing.assert_allclose(flt.analog_gain(f), (300.0 / f) ** 4, rtol=1e-6)


@pytest.mark.parametrize(("n_bits", "v_min", "v_max"), [(6, -1.0, 1.0), (8, 0.0, 100.0)])
def test_adc_error_bound_and_levels(n_bits, v_min, v_max):
    adc = Adc(n_bits, v_min, v_max)
    q = (v_max - v_min) / 2**n_bits
    assert adc.q == pytest.approx(q)
    x_analog = np.linspace(v_min, v_max, 50_001)  # fine ramp covering the range
    res = AcquisitionChain(FE, adc=adc).acquire(x_analog, FE)
    assert np.max(np.abs(res.x - res.x_sampled)) <= q / 2 + 1e-12
    levels = v_min + (np.arange(2**n_bits) + 0.5) * q
    k = np.rint((res.x - v_min) / q - 0.5)
    assert np.all((k >= 0) & (k <= 2**n_bits - 1))
    np.testing.assert_allclose(res.x, v_min + (k + 0.5) * q, rtol=0, atol=1e-9 * (v_max - v_min))
    assert set(np.unique(k).astype(int)) <= set(range(2**n_bits))
    assert np.isin(np.round(np.unique(res.x), 9), np.round(levels, 9)).all()
    assert not res.saturated.any()


def test_adc_midpoint_does_not_overflow_near_the_float_limit():
    adc = Adc(8, 1e308, 1.1e308)  # v_min + v_max would overflow to inf
    assert np.all(np.isfinite(adc.quantize([1.05e308, 1.0e308, 1.1e308])))


def test_adc_saturation_flags_and_clipping():
    adc = Adc(8, 0.0, 100.0)
    q = adc.q
    ramp = np.linspace(-30.0, 130.0, 1601)
    res = AcquisitionChain(FE, adc=adc).acquire(ramp, FE)
    np.testing.assert_array_equal(res.saturated, (ramp < 0.0) | (ramp > 100.0))
    assert res.x.min() == pytest.approx(0.0 + q / 2)
    assert res.x.max() == pytest.approx(100.0 - q / 2)
    assert res.saturated.sum() == np.count_nonzero((ramp < 0) | (ramp > 100))
    # Samples exactly at the ends are inside the range (not flagged).
    ends = AcquisitionChain(FE, adc=adc).acquire(np.array([0.0, 100.0]), FE)
    assert not ends.saturated.any()


@pytest.mark.parametrize("n_bits", [8, 12])
def test_sine_snr_matches_quantization_theory(n_bits):
    fe, n, fs_sig = 1_000.0, 100_000, 23.7  # 23.7 Hz is not locked to fe
    x = 0.999 * np.sin(2 * np.pi * fs_sig * np.arange(n) / fe)
    res = AcquisitionChain(fe, adc=Adc(n_bits, -1.0, 1.0)).acquire(x, fe)
    expected = quantization_snr_db(n_bits) + 20 * np.log10(0.999)
    # The error is only approximately uniform white noise: 0.5 dB is the project's usual bound.
    assert snr_db(res.x_sampled, res.x) == pytest.approx(expected, abs=0.5)


def test_noise_level_and_reproducibility():
    n = 50_000
    x = np.zeros(n)
    chain = AcquisitionChain(FE, noise_rms=0.2)
    res = chain.acquire(x, FE, rng=7)
    # The std estimate has a relative standard error 1/sqrt(2 n) = 0.3 %: 3 % is 10 sigma.
    assert np.std(res.x - res.x_sampled) == pytest.approx(0.2, rel=0.03)
    np.testing.assert_array_equal(res.x, chain.acquire(x, FE, rng=7).x)
    assert not np.array_equal(res.x, chain.acquire(x, FE, rng=8).x)


def test_constant_input_gives_constant_output_with_filter():
    flt = AntiAliasingFilter(300.0, 4)
    res = AcquisitionChain(FE, aa_filter=flt).acquire(np.full(20_000, 3.5), FS_ANALOG)
    # Steady-state start: no transient; 1e-9 only allows rounding in sosfilt.
    np.testing.assert_allclose(res.x, 3.5, rtol=0, atol=1e-9)


def _analog_response(f_hz, fc=300.0, order=4):
    """Independent reference: H(j*2*pi*f) of the analog Butterworth, from scipy.signal.freqs."""
    b, a = cast(tuple[np.ndarray, np.ndarray], butter(order, 2 * np.pi * fc, analog=True))
    w = 2 * np.pi * np.atleast_1d(np.asarray(f_hz, dtype=float))
    # scipy's stub types worN as int, but freqs also takes an array of angular frequencies.
    return freqs(b, a, worN=w)[1]  # pyright: ignore[reportArgumentType]


def test_group_delay_is_the_slope_of_the_analog_phase():
    flt = AntiAliasingFilter(300.0, 4)
    # Closed form at f = 0: 1 / (2*pi*fc*sin(pi/(2n))) = 1.386 ms for fc = 300 Hz, n = 4.
    expected_dc = 1.0 / (2 * np.pi * 300.0 * np.sin(np.pi / 8))
    assert float(flt.group_delay(0.0)) == pytest.approx(expected_dc, rel=1e-12)
    f = np.array([25.0, 150.0, 300.0, 600.0])
    df = 1e-3  # Hz: central difference of the phase; truncation error ~df^2, far below 1e-6
    phase_slope = np.angle(_analog_response(f + df) / _analog_response(f - df)) / (2 * df)
    np.testing.assert_allclose(flt.group_delay(f), -phase_slope / (2 * np.pi), rtol=1e-6)


def test_chain_shifts_a_tone_by_the_analog_phase():
    # Pins the timing the diagnosis relies on: at 25 Hz the filter lags by 12.47 degrees.
    flt = AntiAliasingFilter(300.0, 4)
    res = AcquisitionChain(FE, aa_filter=flt).acquire(_sine(25.0), FS_ANALOG)
    keep = res.t >= T_SKIP  # 2 s = 50 whole periods of 25 Hz
    t, y = res.t[keep], res.x[keep]
    c = 2 / y.size * np.sum(y * np.exp(-2j * np.pi * 25.0 * t))  # sin(wt + p) -> exp(j(p - pi/2))
    h = _analog_response(25.0)[0]
    # The bilinear error at 25 Hz on a 100 kHz grid is ~3e-5 relative: 0.05 degree is generous.
    assert np.angle(c) + np.pi / 2 == pytest.approx(np.angle(h), abs=np.deg2rad(0.05))
    assert abs(c) == pytest.approx(abs(h), rel=1e-4)


def test_noise_goes_in_before_the_adc():
    # A constant 0.98 on a ±1 ADC with noise sigma = 0.05: P(n > 0.02) = 1 - Phi(0.4) = 34.46 %
    # of the samples leave the range. Saturation must be judged on the noisy ADC input, and the
    # output must stay on the ADC levels (noise before quantization).
    adc = Adc(8, -1.0, 1.0)
    res = AcquisitionChain(FE, adc=adc, noise_rms=0.05).acquire(np.full(20_000, 0.98), FE, rng=3)
    k = (res.x - adc.v_min) / adc.q - 0.5
    np.testing.assert_allclose(k, np.round(k), rtol=0, atol=1e-9)
    # Binomial standard error sqrt(p(1 - p)/n) = 0.34 %: 2 % is about 6 standard errors.
    assert res.saturated.mean() == pytest.approx(0.3446, abs=0.02)


def test_faults_act_at_the_adc_input():
    adc = Adc(12, -2.0, 2.0)
    chain = AcquisitionChain(FE, adc=adc, noise_rms=0.01)
    x = np.zeros(10_000)  # 10 s at fe (no filter, M = 1)
    healthy = chain.acquire(x, FE, rng=5)
    drift = chain.acquire(x, FE, rng=5, faults=[Drift(start=2.0, rate=1.0)])
    before = drift.t < 2.0
    np.testing.assert_array_equal(drift.x[before], healthy.x[before])  # same draws before start
    np.testing.assert_array_equal(drift.x_sampled, healthy.x_sampled)  # fault-free reference
    # The drift reaches v_max = 2 at t = 4 s: the ADC clips and flags it. The 0.1 s margins are
    # 0.1 (signal unit), i.e. 10 noise sigmas, around the crossing.
    assert not drift.saturated[drift.t < 3.9].any()
    assert drift.saturated[drift.t > 4.1].all()
    assert drift.x.max() == pytest.approx(adc.v_max - adc.q / 2)
    stuck = chain.acquire(x, FE, rng=5, faults=[Stuck(start=5.0)])
    frozen = stuck.x[stuck.t >= 5.0]
    assert np.all(frozen == frozen[0])  # frozen reading: no noise left after the fault


def test_output_length_is_ceil_and_input_is_not_modified():
    x = np.arange(1005, dtype=float)
    before = x.copy()
    res = AcquisitionChain(FE).acquire(x, FS_ANALOG)
    assert res.x.size == int(np.ceil(1005 / M)) == 11
    np.testing.assert_array_equal(x, before)
    res.x_sampled[0] = 99.0
    assert x[0] == 0.0  # x_sampled is a copy, not a view
    assert res.x[0] == 0.0  # and the output x is a separate array, even with no noise and no ADC


def test_rng_generator_is_accepted():
    res = AcquisitionChain(FE, noise_rms=1.0).acquire(
        np.zeros(100), FE, rng=np.random.default_rng(1)
    )
    assert res.x.std() > 0


@pytest.mark.parametrize(
    "call",
    [
        lambda: AcquisitionChain(FE).acquire(np.zeros(100), 150_00.5),  # not a multiple of fe
        lambda: AcquisitionChain(FE).acquire(np.zeros(100), 500.0),  # M < 1
        lambda: AcquisitionChain(FE, aa_filter=AntiAliasingFilter(600.0)).acquire(
            np.zeros(100), 1_000.0
        ),  # cutoff >= fs_analog/2
        lambda: AcquisitionChain(FE, aa_filter=AntiAliasingFilter(300.0)).acquire(
            np.zeros(100), FE
        ),  # filter built on the coarse grid fs_analog = fe < 20*fc: a different filter
        lambda: AcquisitionChain(1e-300).acquire(np.zeros(4), 1e300),  # fs_analog/fe overflows
        lambda: AntiAliasingFilter(300.0, 0),
        lambda: AntiAliasingFilter(300.0, 13),
        lambda: AntiAliasingFilter(0.0),
        lambda: AntiAliasingFilter(float("nan")),
        lambda: Adc(0, -1.0, 1.0),
        lambda: Adc(33, -1.0, 1.0),
        lambda: Adc(8, 1.0, 1.0),
        lambda: Adc(8, 2.0, 1.0),
        lambda: Adc(8, -1.0, float("inf")),
        lambda: Adc(8, -1e308, 1e308),  # finite ends, but the span overflows
        lambda: AcquisitionChain(FE, noise_rms=-0.1),
        lambda: AcquisitionChain(FE, noise_rms=float("nan")),
        lambda: AcquisitionChain(0.0),
        lambda: AcquisitionChain(-5.0),
        lambda: AcquisitionChain(FE).acquire(np.array([0.0, np.nan]), FE),
        lambda: AcquisitionChain(FE).acquire(np.zeros((2, 50)), FE),
        lambda: AcquisitionChain(FE).acquire(np.array([]), FE),
        lambda: AcquisitionChain(FE).acquire(np.zeros(10), FE, t0=float("inf")),
        lambda: AntiAliasingFilter(300.0).analog_gain([100.0, np.nan]),
        lambda: Adc(8, -1.0, 1.0).quantize([np.nan]),
        lambda: Adc(8, -1.0, 1.0).saturated([np.inf]),
    ],
)
def test_invalid_inputs_raise_value_error(call):
    with pytest.raises(ValueError):
        call()
