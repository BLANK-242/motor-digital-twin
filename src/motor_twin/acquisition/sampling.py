# Ported from s2i_lib.sampling (S2I coursework helpers), with its tests.
# Input validation added for this project (finite values, real 1-D signals, matching shapes).
"""Sampling and quantization helpers (échantillonnage et quantification)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _positive_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _real_finite_1d(x: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real")
    arr = arr.astype(float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one channel); got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def nyquist_ok(f_max: float, fs: float) -> bool:
    """True if fs is strictly greater than twice the highest signal frequency (Shannon-Nyquist)."""
    _positive_finite(fs, "fs")
    if not math.isfinite(f_max) or f_max < 0:
        raise ValueError("f_max must be a non-negative finite number")
    return fs > 2.0 * f_max


def alias_frequency(f: float, fs: float) -> float:
    """Apparent frequency (Hz) of a sine at f once sampled at fs, folded into [0, fs/2].

    A negative frequency is treated as its absolute value (a real sine at -f is a sine at f).
    """
    fs = _positive_finite(fs, "fs")
    if not math.isfinite(f):
        raise ValueError("f must be finite")
    f = abs(f)
    return float(abs(f - fs * round(f / fs)))


def quantization_step(n_bits: int, full_scale: float = 1.0) -> float:
    """Step q (same unit as full_scale) of a bipolar ADC over [-full_scale, +full_scale]:
    q = (V_max - V_min) / 2**n_bits = 2 * full_scale / 2**n_bits."""
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    return 2.0 * _positive_finite(full_scale, "full_scale") / 2**n_bits


def quantize(x: ArrayLike, n_bits: int, full_scale: float = 1.0) -> NDArray[np.float64]:
    """Uniform mid-rise quantizer over [-full_scale, +full_scale] with 2**n_bits levels.

    Step q = 2 * full_scale / 2**n_bits (see quantization_step). Values outside the range
    saturate at the extreme levels, as on a real ADC (convertisseur analogique-numérique).
    NaN or inf samples are rejected.
    """
    q = quantization_step(n_bits, full_scale)
    samples = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(samples)):
        raise ValueError("x contains NaN or inf")
    index = np.clip(np.floor(samples / q), -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1)
    return (index + 0.5) * q


def quantization_snr_db(n_bits: int) -> float:
    """Theoretical SNR (dB) of a full-scale sine quantized on n_bits: about 6.02 N + 1.76."""
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    return float(20.0 * n_bits * np.log10(2.0) + 10.0 * np.log10(1.5))


def snr_db(clean: ArrayLike, noisy: ArrayLike) -> float:
    """SNR (dB) of `noisy` relative to the reference `clean` signal.

    Both must be real, finite, 1-D and of the same length (no silent broadcasting).
    Returns inf only when the two signals are identical.
    """
    reference = _real_finite_1d(clean, "clean")
    observed = _real_finite_1d(noisy, "noisy")
    if reference.shape != observed.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {observed.shape}")
    error = observed - reference
    noise_power = float(np.sum(error**2))
    if noise_power == 0.0:
        return float("inf")
    return float(10.0 * np.log10(np.sum(reference**2) / noise_power))


def saturation_mask(x: ArrayLike, full_scale: float = 1.0) -> NDArray[np.bool_]:
    """True where |x| > full_scale: there quantize() saturates and its error exceeds q/2.

    Samples exactly at +/- full_scale are not flagged (they are still inside the range).
    NaN or inf samples are rejected, like quantize().
    """
    limit = _positive_finite(full_scale, "full_scale")
    samples = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(samples)):
        raise ValueError("x contains NaN or inf")
    return np.abs(samples) > limit
