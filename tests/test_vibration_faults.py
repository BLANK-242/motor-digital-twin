import numpy as np
import pytest

from motor_twin.models.vibration import (
    ILLUSTRATIVE_PARAMS,
    simulate_unbalance,
    steady_state_amplitude,
)
from motor_twin.models.vibration_faults import (
    bearing_impacts,
    misalignment_acceleration,
    unbalance_acceleration,
)
from motor_twin.signal.envelope import envelope_spectrum
from motor_twin.signal.indicators import harmonic_amplitudes, line_amplitude
from motor_twin.signal.spectrum import single_sided_spectrum

FS = 20_000.0  # Hz
T = np.arange(20_000) / FS  # exactly 1 s: df = 1 Hz
FR = 25.0  # Hz
F_FAULT, F_RES, ZETA = 87.0, 3000.0, 0.05  # illustrative values
BAND = (2000.0, 4000.0)


def test_misalignment_has_lines_at_2fr_and_3fr():
    x = misalignment_acceleration(T, FR, a2=0.4, a3=0.15, phase2=0.7, phase3=-1.2)
    amps = harmonic_amplitudes(x, FS, FR, orders=(1, 2, 3))
    # On-bin pure lines with a Hann window: 1e-3 relative; 1e-2 is ample.
    assert amps[2] == pytest.approx(0.4, rel=1e-2)
    assert amps[3] == pytest.approx(0.15, rel=1e-2)
    assert amps[1] < 1e-3  # no 1x component


def test_unbalance_amplitude_is_omega_squared_times_x():
    fr = 40.0
    x = unbalance_acceleration(T, ILLUSTRATIVE_PARAMS, fr)
    w = 2 * np.pi * fr
    expected = w**2 * steady_state_amplitude(ILLUSTRATIVE_PARAMS, fr)
    # Peak of the sampled sine: 500 samples per cycle, so the largest sample is within
    # 1 - cos(pi/500) = 2e-5 of the true peak.
    assert np.max(np.abs(x)) == pytest.approx(expected, rel=1e-4)
    _, amp = single_sided_spectrum(x, FS, "hann")
    assert amp[int(fr)] == pytest.approx(expected, rel=1e-6)


def test_unbalance_matches_ode_steady_state_with_phase():
    fr = 25.0
    t = np.arange(0.0, 1.5, 1e-4)
    sim = simulate_unbalance(ILLUSTRATIVE_PARAMS, t, fr, rtol=1e-9, atol=1e-13).acceleration
    ref = unbalance_acceleration(t, ILLUSTRATIVE_PARAMS, fr)
    late = t > 1.0  # the transient decays as exp(-zeta*omega_n*t) = exp(-31) after 1 s
    scale = np.max(np.abs(ref))
    # Solver tolerance (rtol 1e-9) and the transient leave < 1e-4 of the amplitude.
    assert np.max(np.abs(sim[late] - ref[late])) < 1e-4 * scale


def _envelope_line(x, fs=FS):
    f, amp = envelope_spectrum(x, fs, BAND)
    return f, amp


def test_impacts_envelope_spectrum_peaks_at_fault_frequency():
    x = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA)
    f, amp = _envelope_line(x)
    df = f[1] - f[0]
    # Largest line away from DC (> 5 Hz): the fundamental of the impact train. Harmonics are
    # smaller since an exponential-decay train has lines ~ 1/sqrt(1 + (n*w0*tau)^2).
    keep = f > 5.0
    peak_f = f[keep][int(np.argmax(amp[keep]))]
    assert abs(peak_f - F_FAULT) <= df
    # The harmonics are present too.
    assert line_amplitude(f, amp, 2 * F_FAULT, df) > 0.2 * line_amplitude(f, amp, F_FAULT, df)


def test_impacts_ring_at_resonance():
    x = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA)
    f, amp = single_sided_spectrum(x, FS, "hann")
    # Most of the energy sits around f_res. Below 1 kHz only the low-frequency tail of the
    # resonance response remains (computed ratio 41), so a ratio of 20 is a safe bound.
    near = np.sum(amp[(f > 2000) & (f < 4000)] ** 2)
    low = np.sum(amp[(f > 5) & (f < 1000)] ** 2)
    assert near > 20 * low


def test_modulation_creates_sidebands_at_fault_plus_minus_fr():
    m = 0.8
    plain = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA)
    mod = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, fr=FR, modulation=m)
    f, a_plain = _envelope_line(plain)
    _, a_mod = _envelope_line(mod)
    df = f[1] - f[0]
    centre = line_amplitude(f, a_mod, F_FAULT, df)
    for side in (F_FAULT - FR, F_FAULT + FR):
        # Amplitude modulation 1 + m cos(2 pi fr t): each sideband is m/2 of the centre line.
        # 20 % relative band: the envelope is a nonlinear function of the signal, and f_fault
        # is not an integer multiple of fr (the train is not periodic over the record).
        assert line_amplitude(f, a_mod, side, df) == pytest.approx(m / 2 * centre, rel=0.2)
        assert line_amplitude(f, a_plain, side, df) < 0.05 * centre


def test_jitter_is_seeded_and_changes_the_signal():
    a = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, jitter=0.02, rng=1)
    b = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, jitter=0.02, rng=1)
    c = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, jitter=0.02, rng=2)
    plain = bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    assert not np.allclose(a, plain)


def test_single_impact_matches_formula_and_does_not_mutate_t():
    t = np.arange(0.0, 0.0099, 1 / FS)  # one impact at t = 0 (period 1/87 = 11.5 ms)
    t_copy = t.copy()
    x = bearing_impacts(t, F_FAULT, 2.0, F_RES, ZETA)
    wr = 2 * np.pi * F_RES
    wd = wr * np.sqrt(1 - ZETA**2)
    expected = 2.0 * np.exp(-ZETA * wr * t) * np.sin(wd * t)
    # The previous impact (at -11.5 ms, 12 decay times earlier) still adds exp(-12) = 6e-6.
    np.testing.assert_allclose(x, expected, atol=2e-4)
    np.testing.assert_array_equal(t, t_copy)


@pytest.mark.parametrize(
    "call",
    [
        lambda: unbalance_acceleration(T, ILLUSTRATIVE_PARAMS, 0.0),
        lambda: unbalance_acceleration([], ILLUSTRATIVE_PARAMS, 25.0),
        lambda: unbalance_acceleration([0.0, np.nan], ILLUSTRATIVE_PARAMS, 25.0),
        lambda: misalignment_acceleration(T, -1.0, 1.0, 1.0),
        lambda: misalignment_acceleration(T, FR, np.nan, 1.0),
        lambda: misalignment_acceleration(T, FR, 1.0, 1.0, phase2=np.inf),
        lambda: bearing_impacts(T, 0.0, 1.0, F_RES, ZETA),
        lambda: bearing_impacts(T, F_FAULT, 1.0, 0.0, ZETA),
        lambda: bearing_impacts(T, F_FAULT, 1.0, F_RES, 1.0),
        lambda: bearing_impacts(T, F_FAULT, 1.0, F_RES, 0.0),
        lambda: bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, modulation=0.5),  # fr missing
        lambda: bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, fr=FR, modulation=1.5),
        lambda: bearing_impacts(T, F_FAULT, 1.0, F_RES, ZETA, jitter=0.5),
        lambda: bearing_impacts(T[::-1], F_FAULT, 1.0, F_RES, ZETA),
    ],
)
def test_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()
