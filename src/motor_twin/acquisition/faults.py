"""Sensor fault injectors (pannes de capteur) for software simulation.

Usual use: pass the faults to ``AcquisitionChain.acquire(..., faults=[...])``. They then act at
the ADC input, after the anti-aliasing filter and the chain's noise, on the sample instants:
the ADC quantizes the faulty signal and flags the saturation it causes, as on a real sensor
chain, and the magnitudes are those seen in the measurement. ``apply_faults(t, x, faults)``
also works on any sampled signal, but applied to the chain's output it bypasses the ADC (the
values leave its grid and its range is not enforced).

Random draws (AddedNoise): an int seed restarts the same stream, so two channels given the
same int seed get identical noise; share one ``np.random.Generator`` for redundant channels.
Magnitudes are illustrative, not datasheet values.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .sampling import _real_finite_1d

__all__ = [
    "AddedNoise",
    "Drift",
    "Offset",
    "Saturation",
    "SensorFault",
    "Stuck",
    "apply_faults",
]


@dataclass(frozen=True, kw_only=True)
class SensorFault(ABC):
    """Base for a fault active on [start, end) (défaut capteur)."""

    start: float
    end: float | None = None
    label: ClassVar[str] = "défaut capteur"

    def __post_init__(self) -> None:
        if not np.isfinite(self.start):
            raise ValueError("start must be finite")
        if self.end is not None and (not np.isfinite(self.end) or self.end <= self.start):
            raise ValueError("end must be finite and greater than start")

    def active(self, t: ArrayLike) -> NDArray[np.bool_]:
        """Return the active-window mask; start is inclusive and end exclusive."""
        times = _real_finite_1d(t, "t")
        mask = times >= self.start
        if self.end is not None:
            mask &= times < self.end
        return mask

    def apply(
        self,
        t: ArrayLike,
        x: ArrayLike,
        rng: np.random.Generator | int | None = None,
    ) -> NDArray[np.float64]:
        """Apply this fault and return a new float64 signal without changing inputs.

        rng: seed or Generator (used by AddedNoise); an int seed restarts the same stream.
        """
        times, signal = _validated_pair(t, x)
        output = signal.copy()
        mask = self.active(times)
        if np.any(mask):
            generator = np.random.default_rng(rng)
            output[mask] = self._apply_active(times[mask], signal, mask, generator)
        return output

    @abstractmethod
    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Compute values for active samples."""


def _validated_pair(t: ArrayLike, x: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    times = _real_finite_1d(t, "t")
    signal = _real_finite_1d(x, "x")
    if times.shape != signal.shape:
        raise ValueError(f"t and x shape mismatch: {times.shape} vs {signal.shape}")
    if times.size == 0:
        raise ValueError("t and x must contain at least one sample")
    if np.any(np.diff(times) <= 0):
        raise ValueError("t must be strictly increasing")
    return times, signal


@dataclass(frozen=True, kw_only=True)
class Drift(SensorFault):
    """Add a linear drift (dérive) at rate per second."""

    rate: float
    label: ClassVar[str] = "dérive"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite(self.rate):
            raise ValueError("rate must be finite")

    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        return x[mask] + self.rate * (t_active - self.start)


@dataclass(frozen=True, kw_only=True)
class Offset(SensorFault):
    """Add a constant offset (décalage)."""

    offset: float
    label: ClassVar[str] = "décalage"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite(self.offset):
            raise ValueError("offset must be finite")

    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        return x[mask] + self.offset


@dataclass(frozen=True, kw_only=True)
class Stuck(SensorFault):
    """Freeze the reading at the value observed before the fault (blocage)."""

    value: float | None = None
    label: ClassVar[str] = "blocage"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.value is not None and not np.isfinite(self.value):
            raise ValueError("value must be finite")

    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        if self.value is not None:
            value = self.value
        else:
            first = int(np.flatnonzero(mask)[0])
            value = x[max(0, first - 1)]
        return np.full(t_active.shape, value, dtype=np.float64)


@dataclass(frozen=True, kw_only=True)
class Saturation(SensorFault):
    """Clip readings to finite sensor bounds (saturation)."""

    low: float = -np.inf
    high: float = np.inf
    label: ClassVar[str] = "saturation"

    def __post_init__(self) -> None:
        super().__post_init__()
        if np.isnan(self.low) or np.isnan(self.high):
            raise ValueError("saturation bounds cannot be NaN")
        if self.low >= self.high:
            raise ValueError("low must be less than high")
        if not np.isfinite(self.low) and not np.isfinite(self.high):
            raise ValueError("at least one saturation bound must be finite")

    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        return np.clip(x[mask], self.low, self.high)


@dataclass(frozen=True, kw_only=True)
class AddedNoise(SensorFault):
    """Add white Gaussian noise (bruit anormal) with RMS value rms."""

    rms: float
    label: ClassVar[str] = "bruit anormal"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite(self.rms) or self.rms < 0:
            raise ValueError("rms must be finite and >= 0")

    def _apply_active(
        self,
        t_active: NDArray[np.float64],
        x: NDArray[np.float64],
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        return x[mask] + rng.normal(0.0, self.rms, size=t_active.size)


def apply_faults(
    t: ArrayLike,
    x: ArrayLike,
    faults: Sequence[SensorFault],
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.float64]:
    """Apply faults in order, sharing one random generator; empty faults copy x."""
    times, signal = _validated_pair(t, x)
    generator = np.random.default_rng(rng)
    output = signal.copy()
    for fault in faults:
        output = fault.apply(times, output, generator)
    return output
