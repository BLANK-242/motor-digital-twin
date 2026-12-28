"""Vibration indicators (indicateurs de vibration): software simulation tool.

Scalar indicators computed from the samples (RMS, peak, crest factor, kurtosis) and spectral
indicators read from a PEAK-amplitude spectrum (amplitude at k x fr, amplitude of one line).

Convention: spectral amplitudes are PEAK amplitudes (same unit as the signal). The RMS of a
whole signal is computed from the samples, never from a spectral peak.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .spectrum import single_sided_spectrum

__all__ = [
    "crest_factor",
    "harmonic_amplitudes",
    "kurtosis",
    "line_amplitude",
    "peak",
    "rms",
]


def _samples(x: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError("x must be real")
    samples = raw.astype(float)
    if samples.ndim != 1:
        raise ValueError(f"x must be 1-D (one channel); got shape {samples.shape}")
    if samples.size < 1:
        raise ValueError("need at least 1 sample")
    if not np.all(np.isfinite(samples)):
        raise ValueError("x contains NaN or inf")
    return samples


def rms(x: ArrayLike) -> float:
    """Root-mean-square value (valeur efficace) sqrt(mean(x^2)), in the unit of x.

    x: samples (unit). For one pure sine of peak amplitude A, rms = A / sqrt(2).
    """
    s = _samples(x)
    return float(np.sqrt(np.mean(s**2)))


def peak(x: ArrayLike) -> float:
    """Peak value (valeur crête) max(|x|), in the unit of x. x: samples (unit)."""
    return float(np.max(np.abs(_samples(x))))


def crest_factor(x: ArrayLike) -> float:
    """Crest factor (facteur de crête) peak / rms (dimensionless).

    A sine gives sqrt(2); impulsive signals give larger values. ValueError for an all-zero
    signal (rms = 0).
    """
    s = _samples(x)
    r = rms(s)
    if r == 0.0:
        raise ValueError("crest factor undefined for an all-zero signal (rms = 0)")
    return peak(s) / r


def kurtosis(x: ArrayLike) -> float:
    """Pearson kurtosis (kurtosis, dimensionless): mean((x - m)^4) / var^2.

    m: mean of x (unit); var = mean((x - m)^2): biased variance (unit^2). Gaussian noise
    gives 3, a sine gives 1.5, impulsive signals give more than 3. ValueError if the signal
    is constant (var = 0).
    """
    s = _samples(x)
    centred = s - s.mean()
    var = float(np.mean(centred**2))
    if var == 0.0:
        raise ValueError("kurtosis undefined for a constant signal (variance = 0)")
    return float(np.mean(centred**4) / var**2)


def line_amplitude(f: ArrayLike, amp: ArrayLike, f0: float, tol_hz: float) -> float:
    """Largest amplitude among the bins with |f - f0| <= tol_hz, same unit as amp (PEAK).

    Args:
        f: frequency axis (Hz), 1-D, finite.
        amp: PEAK amplitudes (unit), same length as f.
        f0: frequency of the line to read (Hz), finite.
        tol_hz: half-width of the search interval (Hz), finite and >= 0.

    ValueError if no bin falls inside the interval.
    """
    freqs = np.asarray(f, dtype=float)
    amps = np.asarray(amp, dtype=float)
    if freqs.ndim != 1 or amps.shape != freqs.shape:
        raise ValueError("f and amp must be 1-D arrays of the same length")
    if not (np.all(np.isfinite(freqs)) and np.all(np.isfinite(amps))):
        raise ValueError("f or amp contains NaN or inf")
    if not math.isfinite(f0):
        raise ValueError("f0 must be finite")
    if not math.isfinite(tol_hz) or tol_hz < 0:
        raise ValueError("tol_hz must be a finite number >= 0")
    # Relative slack: bins sit at multiples of df, so |f - f0| == tol_hz can be off by rounding.
    inside = np.abs(freqs - f0) <= tol_hz * (1.0 + 1e-9) + 1e-12
    if not np.any(inside):
        raise ValueError(f"no frequency bin within {tol_hz:g} Hz of {f0:g} Hz")
    return float(np.max(amps[inside]))


def harmonic_amplitudes(
    x: ArrayLike,
    fs: float,
    fr: float,
    orders: tuple[int, ...] = (1, 2, 3),
    window: str = "hann",
    tol_bins: int = 1,
) -> dict[int, float]:
    """PEAK amplitude at k x fr for each order k (same unit as x).

    The spectrum is ``single_sided_spectrum(x, fs, window)``; for each order k, the result
    is the largest bin within +/- tol_bins bins of k*fr (the tolerance absorbs a speed that
    is not exactly on a bin).

    Symbols and units: fs: sampling frequency fe (Hz); fr: rotation frequency (Hz);
    k: harmonic order (-); df = fs / N: bin width (Hz), N samples; tol_bins: half-width of
    the search in bins (-).

    Args:
        x: real samples (unit).
        fs: sampling frequency in Hz, positive and finite.
        fr: rotation frequency in Hz, positive and finite.
        orders: harmonic orders k (positive integers), each with k*fr < fs/2.
        window: scipy.signal window name.
        tol_bins: integer >= 0.

    Returns:
        {k: amplitude_peak} in the unit of x.
    """
    s = _samples(x)
    if not math.isfinite(fr) or fr <= 0:
        raise ValueError("fr must be a positive finite number")
    if isinstance(tol_bins, bool) or not isinstance(tol_bins, int | np.integer) or tol_bins < 0:
        raise ValueError(f"tol_bins must be an integer >= 0, got {tol_bins!r}")
    if len(orders) == 0:
        raise ValueError("orders must not be empty")
    f, amp = single_sided_spectrum(s, fs, window)  # validates fs and the signal length
    df = float(f[1] - f[0])
    result: dict[int, float] = {}
    for k in orders:
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
            raise ValueError(f"orders must be positive integers, got {k!r}")
        if k * fr >= fs / 2:
            raise ValueError(f"order {k}: k*fr = {k * fr:g} Hz is not below fs/2 = {fs / 2:g} Hz")
        result[int(k)] = line_amplitude(f, amp, k * fr, tol_bins * df)
    return result
