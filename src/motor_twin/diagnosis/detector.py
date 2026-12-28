"""Persistent two-sided residual detector (spec §7.6): software tool, no physics.

A residual ``r`` (unit of its quantity) is normalised by statistics learned on healthy training
data, ``z = (r - mu_r) / sigma_r`` (dimensionless), and an alarm is raised when ``|z| > k``
holds for ``T_p`` seconds, i.e. for ``M = ceil(T_p * fe)`` consecutive samples (at least 1),
with ``fe`` the sampling rate of the residual (Hz). The comparison is two-sided, so faults in
both directions are caught; the persistence rule stops isolated noisy samples from raising
alarms.

Symbols and units: r: residual (unit of the quantity); mu_r, sigma_r: mean and standard
deviation of r on healthy training data (same unit); z: normalised residual (-); k: threshold
in units of sigma_r (-), 3 to 5 in the plan; T_p: persistence (s); fe: sampling rate (Hz).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["PersistentDetector", "ResidualStats", "alarm_onsets", "sampling_rate"]


def _finite_1d(name: str, values: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def sampling_rate(t: ArrayLike) -> float:
    """Sampling rate fe (Hz) of strictly increasing instants ``t`` (s): 1 / median step."""
    times = _finite_1d("t", t)
    if times.size < 2:
        raise ValueError("t needs at least 2 instants to give a sampling rate")
    steps = np.diff(times)
    if np.any(steps <= 0):
        raise ValueError("t must be strictly increasing")
    return float(1.0 / np.median(steps))


@dataclass(frozen=True)
class ResidualStats:
    """Mean ``mu`` and standard deviation ``sigma`` of a residual on healthy data (its unit)."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mu):
            raise ValueError(f"mu must be finite, got {self.mu}")
        if not (math.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError(f"sigma must be finite and > 0, got {self.sigma}")

    @classmethod
    def fit(cls, healthy: ArrayLike) -> ResidualStats:
        """Estimate (mu, sigma) from pooled healthy residual samples (sigma with ddof = 1)."""
        samples = _finite_1d("healthy", healthy)
        if samples.size < 2:
            raise ValueError("need at least 2 healthy samples")
        sigma = float(np.std(samples, ddof=1))
        if sigma == 0.0:
            raise ValueError("healthy residual is constant (sigma = 0)")
        return cls(float(np.mean(samples)), sigma)

    def z(self, r: ArrayLike) -> NDArray[np.float64]:
        """Normalised residual (r - mu) / sigma (-). NaN samples stay NaN (no alarm there)."""
        return (np.asarray(r, dtype=float) - self.mu) / self.sigma


def alarm_onsets(alarm: ArrayLike) -> NDArray[np.intp]:
    """Indices where a boolean alarm series switches on (False -> True, or True at index 0)."""
    flags = np.asarray(alarm, dtype=bool)
    if flags.ndim != 1:
        raise ValueError("alarm must be 1-D")
    previous = np.concatenate(([False], flags[:-1]))
    return np.flatnonzero(flags & ~previous)


@dataclass(frozen=True)
class PersistentDetector:
    """Alarm when ``|z| > k`` for ``T_p`` seconds (two-sided, persistent).

    Attributes:
        k: threshold in units of sigma (-), finite and > 0.
        t_p: persistence T_p (s), finite and >= 0; 0 means a single sample is enough.
    """

    k: float
    t_p: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k) and self.k > 0):
            raise ValueError(f"k must be finite and > 0, got {self.k}")
        if not (math.isfinite(self.t_p) and self.t_p >= 0):
            raise ValueError(f"t_p must be finite and >= 0, got {self.t_p}")

    def n_persist(self, fe: float) -> int:
        """M = ceil(T_p * fe) consecutive samples, at least 1 (fe in Hz)."""
        if not (math.isfinite(fe) and fe > 0):
            raise ValueError(f"fe must be finite and > 0, got {fe}")
        return max(1, math.ceil(self.t_p * fe - 1e-9))

    def exceed(self, z: ArrayLike) -> NDArray[np.bool_]:
        """|z| > k sample by sample; NaN gives False."""
        values = np.asarray(z, dtype=float)
        if values.ndim != 1:
            raise ValueError("z must be 1-D")
        with np.errstate(invalid="ignore"):
            return np.abs(values) > self.k

    def alarm(self, z: ArrayLike, fe: float) -> NDArray[np.bool_]:
        """True at sample n when |z| > k held on the last M samples, n-M+1 .. n."""
        over = self.exceed(z)
        m = self.n_persist(fe)
        idx = np.arange(over.size)
        last_reset = np.maximum.accumulate(np.where(over, -1, idx))
        run_length = idx - last_reset  # consecutive exceedances ending at n (0 if none)
        return run_length >= m

    def first_alarm(self, t: ArrayLike, z: ArrayLike, after: float | None = None) -> float | None:
        """Instant (s) of the first alarm at or after ``after`` (default: anywhere), or None.

        ``t`` and ``z`` have the same length; fe is taken from ``t`` (``sampling_rate``).
        """
        times = _finite_1d("t", t)
        values = np.asarray(z, dtype=float)
        if values.shape != times.shape:
            raise ValueError(f"z has shape {values.shape}, t has {times.shape}")
        alarm = self.alarm(values, sampling_rate(times))
        if after is not None:
            alarm &= times >= after
        hits = np.flatnonzero(alarm)
        return float(times[hits[0]]) if hits.size else None

    def direction(self, t: ArrayLike, z: ArrayLike, at: float) -> int:
        """Sign (+1 or -1) of the mean of z over the M samples that ended in the alarm at ``at``.

        Used to read the signature table (+ high, - low). ``at`` is an alarm instant of t.
        """
        times = _finite_1d("t", t)
        values = np.asarray(z, dtype=float)
        if values.shape != times.shape:
            raise ValueError(f"z has shape {values.shape}, t has {times.shape}")
        n = int(np.searchsorted(times, at))
        if n >= times.size or times[n] != at:
            raise ValueError(f"at = {at} is not an instant of t")
        m = self.n_persist(sampling_rate(times))
        window = values[max(0, n - m + 1) : n + 1]
        return 1 if float(np.nanmean(window)) >= 0 else -1
