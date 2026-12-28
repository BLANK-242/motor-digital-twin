"""Envelope analysis (analyse d'enveloppe) for bearing faults: software simulation tool.

Chain: zero-phase Butterworth band-pass around a structural resonance -> analytic signal
(Hilbert transform) -> magnitude (the envelope, enveloppe) -> spectrum of the envelope.

A localized bearing defect hits the race at BPFO, BPFI or BSF; each impact rings a structural
resonance of frequency f_res. The band-pass keeps that resonance, the envelope demodulates it,
and the envelope spectrum shows a line at the impact rate.

Convention: ``envelope_spectrum`` returns PEAK amplitudes, in the unit of the signal.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import butter, hilbert, sosfiltfilt

from .spectrum import single_sided_spectrum

__all__ = ["envelope", "envelope_spectrum"]


def _validate(
    x: ArrayLike, fs: float, band: tuple[float, float], order: int
) -> NDArray[np.float64]:
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError("x must be real")
    samples = raw.astype(float)
    if samples.ndim != 1:
        raise ValueError(f"x must be 1-D (one channel); got shape {samples.shape}")
    if samples.size < 2:
        raise ValueError("need at least 2 samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("x contains NaN or inf")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite number")
    if len(band) != 2:
        raise ValueError("band must be (f_lo, f_hi)")
    f_lo, f_hi = band
    if not (math.isfinite(f_lo) and math.isfinite(f_hi) and 0 < f_lo < f_hi < fs / 2):
        raise ValueError(f"band must satisfy 0 < f_lo < f_hi < fs/2 = {fs / 2:g} Hz, got {band}")
    if isinstance(order, bool) or not isinstance(order, int | np.integer) or order < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}")
    return samples


def envelope(
    x: ArrayLike, fs: float, band: tuple[float, float], order: int = 4
) -> NDArray[np.float64]:
    """Envelope (enveloppe) of the band-passed signal: abs(hilbert(sosfiltfilt(x))).

    The band-pass is a Butterworth of order ``order`` run forward and backward
    (``sosfiltfilt``): zero phase, so the envelope is not delayed, and the effective order is
    doubled. Edge effects of the filter and of the Hilbert transform (computed on the whole
    record, as if periodic) affect the first and last milliseconds.

    Symbols and units: x: samples (unit); fs: sampling frequency fe (Hz); band = (f_lo, f_hi):
    pass band edges (Hz), 0 < f_lo < f_hi < fs/2; order: Butterworth order of one pass (-).

    Returns:
        The envelope, same length and unit as x, >= 0. The input is not modified.
    """
    samples = _validate(x, fs, band, order)
    sos = butter(int(order), band, btype="bandpass", output="sos", fs=fs)
    filtered = sosfiltfilt(sos, samples)
    return np.asarray(np.abs(np.asarray(hilbert(filtered))), dtype=float)


def envelope_spectrum(
    x: ArrayLike,
    fs: float,
    band: tuple[float, float],
    window: str = "hann",
    order: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Single-sided spectrum of (envelope - mean): (frequencies in Hz, amp_peak in unit).

    The envelope mean (DC) is removed first so that the zero-frequency bin does not leak into
    the low-frequency lines. ``amp_peak`` is a PEAK amplitude (see ``single_sided_spectrum``):
    for an amplitude-modulated carrier (1 + m cos(2 pi f_m t)) cos(2 pi f_c t) with unit
    carrier amplitude, the line at f_m has height m.

    Args:
        x: real samples (unit).
        fs: sampling frequency fe in Hz.
        band: band-pass edges (f_lo, f_hi) in Hz.
        window: scipy.signal window name for the spectrum of the envelope.
        order: Butterworth order of the band-pass.
    """
    env = envelope(x, fs, band, order)
    return single_sided_spectrum(env - env.mean(), fs, window)
