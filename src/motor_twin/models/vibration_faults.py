"""Machine-fault vibration components in ACCELERATION (m/s^2), software simulation.

Composantes de vibration de défauts machine, en accélération (as an accelerometer measures).
The 1-DOF model of ``vibration.py`` covers radial unbalance only (spec §7.3); misalignment
and bearing faults are injected here as separate signal components.

All amplitudes and resonance parameters passed to these functions are illustrative values
chosen by the caller, not datasheet values.

Symbols and units:
    t       time instants (s)
    fr      rotation frequency (Hz); Omega = 2*pi*fr is the angular frequency (rad/s)
    a2, a3  peak accelerations of the 2x and 3x components (m/s^2)
    f_fault impact rate: BPFO, BPFI or BSF (Hz)
    f_res   structural resonance excited by the impacts (Hz); omega_r = 2*pi*f_res (rad/s)
    zeta    damping ratio of that resonance (-); omega_d = omega_r*sqrt(1 - zeta^2) (rad/s)
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .vibration import RotorParams, steady_state_amplitude

__all__ = ["bearing_impacts", "misalignment_acceleration", "unbalance_acceleration"]

_RING_TIME_CONSTANTS = 15.0  # impulse response truncated after 15 decay times (exp(-15) = 3e-7)


def _time(t: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(t, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"t must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("t contains NaN or inf")
    return arr


def _positive(name: str, value: float) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return float(value)


def _finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return float(value)


def unbalance_acceleration(t: ArrayLike, params: RotorParams, fr: float) -> NDArray[np.float64]:
    """Steady-state 1x acceleration (m/s^2) of the 1-DOF rotor under unbalance.

    From ``m x'' + c x' + k x = m_u e Omega^2 cos(Omega t)`` the steady state is
    ``x = X cos(Omega t - delta)`` with ``delta = atan2(c Omega, k - m Omega^2)``, so
    ``a = x'' = -Omega^2 X cos(Omega t - delta)``: amplitude Omega^2 * X(Omega).

    Symbols and units: X: displacement amplitude (m), from ``steady_state_amplitude``;
    Omega = 2 pi fr (rad/s); delta: phase lag of the response (rad); m, c, k: mass (kg),
    damping (N s/m), stiffness (N/m).
    """
    times = _time(t)
    fr = _positive("fr", fr)
    w = 2.0 * np.pi * fr
    delta = math.atan2(params.c * w, params.k - params.m * w**2)
    return -(w**2) * steady_state_amplitude(params, fr) * np.cos(w * times - delta)


def misalignment_acceleration(
    t: ArrayLike,
    fr: float,
    a2: float,
    a3: float,
    phase2: float = 0.0,
    phase3: float = 0.0,
) -> NDArray[np.float64]:
    """Misalignment (désalignement) as 2x and 3x components (m/s^2).

    ``a(t) = a2 cos(2 Omega t + phase2) + a3 cos(3 Omega t + phase3)``, Omega = 2 pi fr.

    Symbols and units: a2, a3: peak accelerations (m/s^2); phase2, phase3: phases (rad);
    fr: rotation frequency (Hz).
    """
    times = _time(t)
    fr = _positive("fr", fr)
    w = 2.0 * np.pi * fr
    a2 = _finite("a2", a2)
    a3 = _finite("a3", a3)
    return a2 * np.cos(2.0 * w * times + _finite("phase2", phase2)) + a3 * np.cos(
        3.0 * w * times + _finite("phase3", phase3)
    )


def bearing_impacts(
    t: ArrayLike,
    f_fault: float,
    amplitude: float,
    f_res: float,
    damping_ratio: float,
    *,
    fr: float | None = None,
    modulation: float = 0.0,
    jitter: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> NDArray[np.float64]:
    """Train of structural-resonance impulse responses at the fault rate (m/s^2).

    Each impact at time t_k (s) rings one structural mode::

        a(t) = sum_k A_k * exp(-zeta*omega_r*(t - t_k)) * sin(omega_d*(t - t_k)),  t >= t_k

    Impacts nominally repeat every 1/f_fault. Each response is truncated after 15 decay times
    1/(zeta*omega_r) (relative error 3e-7), and impacts that occurred before t[0] are
    included.

    Optional features:
        modulation: A_k = amplitude * (1 + modulation * cos(2 pi fr t_k)), the load-zone
            modulation of an inner-race fault (needs fr). Sidebands appear at f_fault +/- fr.
        jitter: random slip (glissement): each t_k is shifted by a Gaussian draw of standard
            deviation jitter / f_fault (jitter is a fraction of the period, 0 <= jitter < 0.5).
            Draws are independent per impact and seeded through rng.

    Symbols and units: A_k: impact amplitude (m/s^2); amplitude: nominal amplitude (m/s^2);
    f_fault (Hz); f_res (Hz); damping_ratio zeta (-), 0 < zeta < 1; fr (Hz); modulation (-),
    0 <= modulation <= 1; jitter (-).

    Args:
        t: time instants (s), increasing, finite, 1-D.
        rng: seed or Generator for the jitter (unused if jitter = 0).
    """
    times = _time(t)
    f_fault = _positive("f_fault", f_fault)
    amplitude = _finite("amplitude", amplitude)
    f_res = _positive("f_res", f_res)
    if not (math.isfinite(damping_ratio) and 0.0 < damping_ratio < 1.0):
        raise ValueError(f"damping_ratio must be in (0, 1), got {damping_ratio}")
    if not (math.isfinite(modulation) and 0.0 <= modulation <= 1.0):
        raise ValueError(f"modulation must be in [0, 1], got {modulation}")
    if modulation > 0.0:
        if fr is None:
            raise ValueError("fr is required when modulation > 0")
        fr = _positive("fr", fr)
    if not (math.isfinite(jitter) and 0.0 <= jitter < 0.5):
        raise ValueError(f"jitter must be in [0, 0.5), got {jitter}")
    if times.size > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("t must be strictly increasing")

    period = 1.0 / f_fault
    omega_r = 2.0 * np.pi * f_res
    omega_d = omega_r * math.sqrt(1.0 - damping_ratio**2)
    decay = damping_ratio * omega_r  # 1/s
    ring = _RING_TIME_CONSTANTS / decay  # s, duration kept after each impact

    # Impact indices: from before t[0] (responses still ringing) to the last sample.
    k_first = math.floor((times[0] - ring) / period) - 1
    k_last = math.ceil(times[-1] / period)
    k = np.arange(k_first, k_last + 1)
    t_impact = k * period
    if jitter > 0.0:
        t_impact = t_impact + np.random.default_rng(rng).normal(0.0, jitter * period, k.size)
    a_k = np.full(k.size, amplitude)
    if modulation > 0.0 and fr is not None:
        a_k = a_k * (1.0 + modulation * np.cos(2.0 * np.pi * fr * t_impact))

    out = np.zeros_like(times)
    starts = np.searchsorted(times, t_impact, side="left")
    stops = np.searchsorted(times, t_impact + ring, side="right")
    for t_k, amp_k, i0, i1 in zip(t_impact, a_k, starts, stops, strict=True):
        if i1 > i0:
            tau = times[i0:i1] - t_k
            out[i0:i1] += amp_k * np.exp(-decay * tau) * np.sin(omega_d * tau)
    return out
