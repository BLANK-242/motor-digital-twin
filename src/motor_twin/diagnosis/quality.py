"""Step 1 of the diagnosis (spec §7.6): sensor quality checks, per channel (software tool).

A channel that fails a check is « capteur suspect ». The checks use the channel alone (no twin):

* ``saturation``: the ADC saturation flags of the run;
* ``blocage`` (stuck): zero change between consecutive samples for at least ``STUCK_SAMPLES``
  (60) samples in a row;
* ``bruit`` (abnormal noise): the rolling noise measure over ``NOISE_WINDOW_S`` (60 s) exceeds
  ``NOISE_FACTOR`` (4) times its healthy calibration value (the largest value met on the healthy
  calibration runs);
* ``plage`` (range): a sample outside the plausible range of the channel.

Noise measure (deviation from the brief, which says "rolling std of first differences"): a
robust version, the rolling MEDIAN of the absolute SECOND differences scaled to the same
quantity (the standard deviation of the first differences of white noise). It ignores a linear
trend and a few spikes: the 30 s voltage ramps (a change of slope, not noise) and a genuine step
at a fault onset (which must be diagnosed by the residuals, not called noise) do not trigger it.

Symbols: x channel samples (its unit); fe sampling rate (Hz); σ noise standard deviation (unit).
Plausible ranges are illustrative constants (not datasheet values).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from motor_twin.diagnosis.detector import sampling_rate
from motor_twin.diagnosis.runs import SlowRun

__all__ = [
    "CHECKED_CHANNELS",
    "PLAUSIBLE_RANGE",
    "QualityBaseline",
    "QualityFailure",
    "check_quality",
    "noise_measure",
]

CHECKED_CHANNELS = ("current", "speed", "temp_a", "temp_b", "t_amb")
STUCK_SAMPLES = 60  # consecutive samples without any change
NOISE_WINDOW_S = 60.0  # s
NOISE_FACTOR = 4.0  # times the healthy calibration value
PLAUSIBLE_RANGE: Mapping[str, tuple[float, float]] = {  # illustrative
    "current": (-20.0, 20.0),  # A, range of the sensor preset
    "speed": (-10.0, 350.0),  # rad/s
    "temp_a": (-20.0, 150.0),  # °C
    "temp_b": (-20.0, 150.0),  # °C
    "t_amb": (-20.0, 60.0),  # °C
}


def noise_measure(
    x: NDArray[np.float64], fe: float, window_s: float = NOISE_WINDOW_S
) -> NDArray[np.float64]:
    """Rolling noise measure (unit of x), NaN until the first full window.

    At sample n: median of |second differences| over the last ``window_s``·fe samples, divided
    by 0.6745·√3. For white noise of standard deviation σ the second difference is Gaussian of
    standard deviation √6·σ, whose median absolute value is 0.6745·√6·σ, so the measure
    estimates σ·√2, the standard deviation of the first differences. The median ignores the few
    spikes caused by a genuine step (a fault onset) or by the corners of a ramp.
    """
    w = max(4, round(window_s * fe))
    out = np.full(x.size, np.nan)
    if x.size < w:
        return out
    d2 = np.abs(np.diff(np.asarray(x, dtype=float), n=2))  # d2[j] uses x[j], x[j+1], x[j+2]
    # window ending at n covers second differences j = n-w+1 .. n-2 (w-2 values)
    windows = np.lib.stride_tricks.sliding_window_view(d2, w - 2)
    out[w - 1 :] = np.median(windows, axis=1) / (0.6745 * np.sqrt(3.0))
    return out


@dataclass(frozen=True)
class QualityFailure:
    """A failed check: channel, check name (French) and the first instant it failed (s)."""

    channel: str
    check: str
    t: float


@dataclass(frozen=True)
class QualityBaseline:
    """Healthy reference of the noise measure per channel (unit of the channel)."""

    noise: Mapping[str, float]

    @classmethod
    def fit(cls, runs: Sequence[SlowRun]) -> QualityBaseline:
        """Largest noise measure met on healthy calibration runs, per channel."""
        if not runs:
            raise ValueError("need at least one healthy calibration run")
        worst: dict[str, float] = dict.fromkeys(CHECKED_CHANNELS, 0.0)
        for run in runs:
            if run.truth.kind != "none":
                raise ValueError("the quality baseline must be fitted on healthy runs")
            fe = sampling_rate(run.t)
            for ch in CHECKED_CHANNELS:
                series = noise_measure(run.measured[ch], fe)
                if np.any(np.isfinite(series)):
                    worst[ch] = max(worst[ch], float(np.nanmax(series)))
        return cls(noise=worst)


def _first_true(t: NDArray[np.float64], flags: NDArray[np.bool_]) -> float | None:
    hits = np.flatnonzero(flags)
    return float(t[hits[0]]) if hits.size else None


def check_quality(run: SlowRun, baseline: QualityBaseline) -> list[QualityFailure]:
    """All failed checks of a (possibly truncated) run, one entry per channel and check."""
    t = np.asarray(run.t, dtype=float)
    fe = sampling_rate(t)
    out: list[QualityFailure] = []
    for ch in CHECKED_CHANNELS:
        x = np.asarray(run.measured[ch], dtype=float)
        found: list[tuple[str, float | None]] = [
            ("saturation", _first_true(t, np.asarray(run.saturated[ch], dtype=bool)))
        ]
        same = np.concatenate(([False], np.diff(x) == 0.0))
        idx = np.arange(same.size)
        run_len = idx - np.maximum.accumulate(np.where(same, -1, idx))
        found.append(("blocage", _first_true(t, run_len >= STUCK_SAMPLES)))
        limit = NOISE_FACTOR * baseline.noise[ch]
        with np.errstate(invalid="ignore"):
            found.append(("bruit", _first_true(t, noise_measure(x, fe) > limit)))
        lo, hi = PLAUSIBLE_RANGE[ch]
        found.append(("plage", _first_true(t, (x < lo) | (x > hi))))
        out += [QualityFailure(ch, name, when) for name, when in found if when is not None]
    return out
