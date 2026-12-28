# Ported from s2i_lib.spectrum (S2I coursework helpers), with its tests.
# Input validation added for this project (real, finite, 1-D signals; finite positive fs).
"""Single-sided amplitude spectrum with correct amplitude scaling (spectre d'amplitude)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import get_window


def single_sided_spectrum(
    x: ArrayLike, fs: float, window: str | None = "hann"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (frequencies in Hz, amplitude) of the single-sided spectrum of a real signal.

    The amplitude is corrected for the window's coherent gain, so a sine of amplitude A
    whose frequency falls on an FFT bin shows a peak of height A.

    Convention: the result is a PEAK amplitude. For one sinusoidal line, the RMS value
    (valeur efficace) is peak / sqrt(2). The RMS of a whole signal must be computed from
    the samples, sqrt(mean(x**2)), never from a single peak.

    Args:
        x: real samples.
        fs: sampling frequency in Hz (fréquence d'échantillonnage).
        window: any scipy.signal window name, or None for a rectangular window.
    """
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError("x must be real")
    samples = raw.astype(float)
    if samples.ndim != 1:
        raise ValueError(f"x must be 1-D (one channel); got shape {samples.shape}")
    n = samples.size
    if n < 2:
        raise ValueError("need at least 2 samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("x contains NaN or inf")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite number")
    w = np.asarray(get_window(window, n), dtype=float) if window else np.ones(n)
    coherent_gain = float(np.sum(w)) / n
    weighted = (samples * w).astype(float)
    amplitude = np.abs(np.fft.rfft(weighted)) / (n * coherent_gain)
    if n % 2 == 0:
        amplitude[1:-1] *= 2.0  # DC and Nyquist bins are not mirrored
    else:
        amplitude[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, amplitude


def dominant_frequency(x: ArrayLike, fs: float, window: str | None = "hann") -> float:
    """Frequency in Hz of the largest spectral peak.

    The mean (DC component) is removed first: with a window, a large DC level leaks into
    the first bins and would otherwise hide the real peak.
    """
    samples = np.asarray(x)  # no float cast here: single_sided_spectrum rejects complex input
    freqs, amplitude = single_sided_spectrum(samples - samples.mean(), fs, window)
    return float(freqs[1 + int(np.argmax(amplitude[1:]))])
