"""Simulated acquisition chain (chaîne d'acquisition simulée): software simulation.

Chain::

    "analog" signal on a fine grid, fs_analog = M*fe (integer M >= 1), stands in for continuous time
     -> optional simulated anti-aliasing low-pass (Butterworth, order n, cutoff fc)
     -> sampling at fe (keep every M-th fine-grid sample, starting with the first)
     -> white Gaussian noise at the ADC input (noise_rms, same unit as the signal)
     -> optional sensor faults (motor_twin.acquisition.faults), also at the ADC input
     -> optional ADC: n_bits over [v_min, v_max], uniform mid-rise, q = (v_max - v_min)/2^n_bits,
        saturating at the extreme levels; samples outside [v_min, v_max] are flagged

Symbols and units:
    fe         sampling frequency / fréquence d'échantillonnage (Hz)
    fs_analog  fine-grid frequency standing for continuous time (Hz), M = fs_analog/fe
    fc         -3 dB cutoff of the anti-aliasing filter (Hz); n is its order
    q          ADC step / pas de quantification (signal unit)
    noise_rms  RMS of the white Gaussian noise (signal unit)

Modelling choices:

* Filter approximation. The analog Butterworth (filtre anti-repliement) is simulated by its
  bilinear-transform (Tustin) equivalent on the fine grid: ``scipy.signal.butter(order, cutoff,
  btype="low", output="sos", fs=fs_analog)`` (cutoff pre-warped), run causally with ``sosfilt``.
  Below fc its frequency axis is off by about -(pi*fc/fs_analog)^2/3 (relative): -0.8 % at
  fs_analog = 20*fc, the coarsest grid accepted, and -0.003 % at 333*fc (the aliasing demo). The
  error grows towards fs_analog/2: -0.11 % in magnitude at 950 Hz for fc = 300 Hz, n = 4,
  fs_analog = 100 kHz (measured 2026-12-02). It is a software simulation, not a physical front end.
* The filter is causal: like a real analog filter it delays the signal. Its group delay at low
  frequency is 1/(2*pi*fc*sin(pi/(2n))), i.e. 1.39 ms for fc = 300 Hz, n = 4 (see
  ``AntiAliasingFilter.group_delay``). Anything compared with the output (e.g. the twin's
  prediction, in the diagnosis) must go through the same filter on the same fine grid (a chain
  with no noise and no ADC), or be delay-compensated.
* The filter starts in steady state for the first input value (``zi = sosfilt_zi(sos) * x[0]``),
  as if the input had been constant before t0: a constant input gives a constant output, with no
  start-up transient.
* Noise is added before quantization, at the ADC input, so the output always lies on the ADC grid
  like a real converter's codes. (spec §7.4 first listed "quantize, then add noise";
  ``scripts/demo_balourd.py`` already adds the noise first, and so do we.)
* Sensor faults act at the ADC input too, after the filter and the noise: the ADC quantizes the
  faulty signal and flags the saturation it causes, while ``x_sampled`` stays fault-free.
* Random draws: an int seed restarts the same stream, so two channels acquired with the same int
  seed get identical noise. For redundant channels, share one ``np.random.Generator`` across the
  scenario, or spawn one seed per channel with ``np.random.SeedSequence(seed).spawn(n)``.
* Sampling picks fine-grid samples, so the fine grid must resolve the highest frequency present
  in the input (it stands for continuous time). Components above fe/2 alias (repliement
  spectral) unless the filter removes them first.

All parameter values used with this module in demos are illustrative, not datasheet values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import butter, sosfilt, sosfilt_zi

from .faults import SensorFault, apply_faults
from .sampling import _positive_finite, _real_finite_1d, quantize

__all__ = [
    "AcquisitionChain",
    "AcquisitionResult",
    "Adc",
    "AntiAliasingFilter",
]

_MAX_ORDER = 12
_MAX_BITS = 32
_MIN_GRID_TO_CUTOFF = 20  # fs_analog >= 20*fc keeps the simulated filter close to the analog one


def _is_int(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


@dataclass(frozen=True)
class AntiAliasingFilter:
    """Simulated analog Butterworth low-pass (filtre anti-repliement).

    Attributes:
        cutoff: -3 dB cutoff frequency fc (Hz), positive and finite.
        order: filter order n, integer 1..12.
    """

    cutoff: float
    order: int = 4

    def __post_init__(self) -> None:
        _positive_finite(self.cutoff, "cutoff")
        if not _is_int(self.order) or not 1 <= self.order <= _MAX_ORDER:
            raise ValueError(f"order must be an integer in 1..{_MAX_ORDER}, got {self.order!r}")

    def analog_gain(self, f: ArrayLike) -> NDArray[np.float64]:
        """Theory: |H(f)| = 1/sqrt(1 + (|f|/fc)^(2n)) of the analog prototype.

        f: frequency (Hz); fc: cutoff (Hz); n: order. Returns a dimensionless gain.
        """
        freq = np.abs(np.asarray(f, dtype=float))
        if not np.all(np.isfinite(freq)):
            raise ValueError("f contains NaN or inf")
        return 1.0 / np.sqrt(1.0 + (freq / self.cutoff) ** (2 * self.order))

    def group_delay(self, f: ArrayLike) -> NDArray[np.float64]:
        """Theory: group delay tau(f) = -d(phase)/d(omega) of the analog prototype (s).

        The Butterworth poles are p_k = wc*exp(j*(pi/2 + phi_k)), phi_k = (2k - 1)*pi/(2n),
        k = 1..n, wc = 2*pi*fc: real part sigma_k = -wc*sin(phi_k), imaginary part
        beta_k = wc*cos(phi_k). With omega = 2*pi*f,
        tau = sum_k -sigma_k / (sigma_k^2 + (omega - beta_k)^2). At f = 0 this is
        1/(2*pi*fc*sin(pi/(2n))): the delay a slow signal (e.g. 1x fr) gets through the filter.
        """
        freq = np.asarray(f, dtype=float)
        if not np.all(np.isfinite(freq)):
            raise ValueError("f contains NaN or inf")
        wc = 2.0 * np.pi * self.cutoff
        phi = (2.0 * np.arange(1, self.order + 1) - 1.0) * np.pi / (2.0 * self.order)
        sigma, beta = -wc * np.sin(phi), wc * np.cos(phi)
        omega = 2.0 * np.pi * freq[..., np.newaxis]
        return np.sum(-sigma / (sigma**2 + (omega - beta) ** 2), axis=-1)

    def sos(self, fs_analog: float) -> NDArray[np.float64]:
        """Second-order sections on a grid at fs_analog (Hz).

        ValueError if fs_analog < 20*fc: on a coarser grid the bilinear equivalent drifts away
        from the analog filter (a filter built at fs_analog = fe is a different filter).
        """
        fs = _positive_finite(fs_analog, "fs_analog")
        if fs < _MIN_GRID_TO_CUTOFF * self.cutoff:
            raise ValueError(
                f"fs_analog ({fs:g} Hz) must be at least {_MIN_GRID_TO_CUTOFF}*cutoff "
                f"({_MIN_GRID_TO_CUTOFF * self.cutoff:g} Hz) to simulate the analog filter: "
                "give the analog signal on a finer grid"
            )
        return np.asarray(
            butter(self.order, self.cutoff, btype="low", output="sos", fs=fs), dtype=float
        )


@dataclass(frozen=True)
class Adc:
    """Analog-to-digital converter (convertisseur analogique-numérique, CAN).

    Attributes:
        n_bits: resolution N (bits), integer 1..32.
        v_min: lower end of the input range (signal unit), finite.
        v_max: upper end of the input range (signal unit), finite, > v_min.
    """

    n_bits: int
    v_min: float
    v_max: float

    def __post_init__(self) -> None:
        if not _is_int(self.n_bits) or not 1 <= self.n_bits <= _MAX_BITS:
            raise ValueError(f"n_bits must be an integer in 1..{_MAX_BITS}, got {self.n_bits!r}")
        if not (math.isfinite(self.v_min) and math.isfinite(self.v_max)):
            raise ValueError("v_min and v_max must be finite")
        if not self.v_min < self.v_max:
            raise ValueError(f"v_min must be < v_max, got {self.v_min} and {self.v_max}")
        if not math.isfinite(self.v_max - self.v_min):
            raise ValueError("the ADC range v_max - v_min overflows (must be finite)")

    @property
    def q(self) -> float:
        """Quantization step q = (v_max - v_min) / 2**n_bits (signal unit)."""
        return (self.v_max - self.v_min) / 2**self.n_bits

    @property
    def _center(self) -> float:
        return 0.5 * self.v_min + 0.5 * self.v_max  # no overflow near the float limit

    @property
    def _half_range(self) -> float:
        return 0.5 * (self.v_max - self.v_min)

    def quantize(self, x: ArrayLike) -> NDArray[np.float64]:
        """Mid-rise levels v_min + (k + 1/2)*q, k = 0 .. 2^n_bits - 1, saturating."""
        shifted = np.asarray(x, dtype=float) - self._center
        return quantize(shifted, self.n_bits, self._half_range) + self._center

    def saturated(self, x: ArrayLike) -> NDArray[np.bool_]:
        """(x < v_min) | (x > v_max): there the quantization error exceeds q/2."""
        samples = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(samples)):
            raise ValueError("x contains NaN or inf")
        # Direct comparison: no rounding at the range ends (unlike |x - center| > half_range).
        return (samples < self.v_min) | (samples > self.v_max)


@dataclass(frozen=True)
class AcquisitionResult:
    """Output of the chain (software simulation).

    Attributes:
        t: sample instants t_k = t0 + k/fe (s).
        x: chain output (signal unit).
        x_sampled: filtered and sampled, before noise, faults and quantization: the fault-free
            reference (signal unit).
        saturated: ADC input (after noise and faults) outside [v_min, v_max]; all False without
            an ADC.
        fe: sampling frequency (Hz).
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    x_sampled: NDArray[np.float64]
    saturated: NDArray[np.bool_]
    fe: float


@dataclass(frozen=True)
class AcquisitionChain:
    """Filter, sampling, noise, sensor faults and ADC, in that order (chaîne d'acquisition).

    Attributes:
        fe: sampling frequency fe (Hz), positive and finite.
        aa_filter: anti-aliasing filter, or None for no filter.
        adc: ADC, or None for ideal (unquantized) samples.
        noise_rms: RMS of the white Gaussian noise added at the ADC input (signal unit), >= 0.
    """

    fe: float
    aa_filter: AntiAliasingFilter | None = None
    adc: Adc | None = None
    noise_rms: float = 0.0

    def __post_init__(self) -> None:
        _positive_finite(self.fe, "fe")
        if not math.isfinite(self.noise_rms) or self.noise_rms < 0:
            raise ValueError("noise_rms must be a finite number >= 0")

    def acquire(
        self,
        x_analog: ArrayLike,
        fs_analog: float,
        *,
        t0: float = 0.0,
        rng: np.random.Generator | int | None = None,
        faults: Sequence[SensorFault] = (),
    ) -> AcquisitionResult:
        """Run the chain on an "analog" signal given on a fine grid at fs_analog (Hz).

        fs_analog must be an integer multiple M of fe. The output has ceil(len/M) samples.
        rng: seed or Generator for the noise of the chain and of the faults. An int seed
            restarts the same stream: give redundant channels one shared Generator (or seeds
            from np.random.SeedSequence(seed).spawn(n)) so that their noise differs.
        faults: sensor faults applied in order at the ADC input, on the sample instants t.
        """
        x_fine = _real_finite_1d(x_analog, "x_analog")
        if x_fine.size == 0:
            raise ValueError("x_analog must have at least 1 sample")
        fs = _positive_finite(fs_analog, "fs_analog")
        if not math.isfinite(t0):
            raise ValueError("t0 must be finite")
        ratio = fs / self.fe
        m = round(ratio) if math.isfinite(ratio) else 0
        if m < 1 or abs(ratio - m) > 1e-9 * m:
            raise ValueError(
                f"fs_analog must be an integer multiple of fe (fs_analog/fe = {ratio:g})"
            )
        generator = np.random.default_rng(rng)

        filtered = x_fine
        if self.aa_filter is not None:
            sos = self.aa_filter.sos(fs)
            filtered = sosfilt(sos, x_fine, zi=sosfilt_zi(sos) * x_fine[0])[0]
        x_sampled = np.array(filtered[::m], dtype=float)  # copy: never a view of the input
        t = t0 + np.arange(x_sampled.size) / self.fe

        adc_input = x_sampled.copy()  # x must never alias x_sampled (in-place edits of one result)
        if self.noise_rms > 0:
            adc_input += generator.normal(0.0, self.noise_rms, x_sampled.size)
        if faults:
            adc_input = apply_faults(t, adc_input, faults, rng=generator)

        if self.adc is None:
            out = adc_input
            flags = np.zeros(adc_input.size, dtype=bool)
        else:
            out = self.adc.quantize(adc_input)
            flags = self.adc.saturated(adc_input)
        return AcquisitionResult(t=t, x=out, x_sampled=x_sampled, saturated=flags, fe=self.fe)
