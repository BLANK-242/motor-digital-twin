"""Welch power spectral density (densité spectrale de puissance, DSP): software simulation tool.

One-sided PSD in unit^2/Hz. Unlike ``single_sided_spectrum`` (a PEAK amplitude, unit), the PSD
is a power density: its integral over frequency is the variance of the signal (unit^2).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import welch

__all__ = ["welch_psd"]

_DEFAULT_NPERSEG = 256  # scipy's default segment length (samples)


def welch_psd(
    x: ArrayLike,
    fs: float,
    nperseg: int | None = None,
    window: str = "hann",
    detrend: str = "constant",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (frequencies in Hz, one-sided PSD in unit^2/Hz) of a real signal (Welch's method).

    The signal is cut into segments of ``nperseg`` samples with 50 % overlap, each one
    detrended and windowed, and the periodograms are averaged
    (``scipy.signal.welch(scaling="density")``). The one-sided PSD obeys
    ``sum(psd) * df = variance`` (+ mean^2 if no detrending), with
    ``df = fs / nperseg``.

    Symbols and units:
        x: samples (unit); fs: sampling frequency fe (Hz); nperseg: segment length (samples);
        df: frequency resolution (Hz); psd: power spectral density (unit^2/Hz).

    Args:
        x: real samples, 1-D, finite.
        fs: sampling frequency in Hz (fréquence d'échantillonnage), positive and finite.
        nperseg: segment length in samples; None means min(256, len(x)).
        window: any scipy.signal window name (default Hann).
        detrend: "constant" (remove the segment mean), or "linear" (scipy detrend names).

    Returns:
        (f, psd), both 1-D arrays of length nperseg // 2 + 1. The input is not modified.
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
    if nperseg is None:
        nperseg = min(_DEFAULT_NPERSEG, n)
    if isinstance(nperseg, bool) or not isinstance(nperseg, int | np.integer):
        raise ValueError(f"nperseg must be an integer, got {nperseg!r}")
    if not 2 <= nperseg <= n:
        raise ValueError(f"nperseg must be in 2..len(x) = {n}, got {nperseg}")
    f, psd = welch(
        samples,
        fs=fs,
        window=window,
        nperseg=int(nperseg),
        detrend=detrend,
        scaling="density",
    )
    return np.asarray(f, dtype=float), np.asarray(psd, dtype=float)
