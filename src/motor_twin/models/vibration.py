"""1-DOF rotor excited by mass unbalance (software simulation).

Modele a un degre de liberte d'un rotor soumis a un balourd (simulation
logicielle). Radial unbalance only; other faults are injected elsewhere.

Equation::

    m*x'' + c*x' + k*x = m_u*e*W^2*cos(W*t),      W = 2*pi*fr

Symbols and units:
    x       displacement / deplacement (m)
    x', x'' velocity (m/s), acceleration (m/s^2)
    m       total vibrating mass (kg)
    c       viscous damping / amortissement (N*s/m)
    k       stiffness / raideur (N/m)
    m_u     unbalance mass / masse de balourd (kg)
    e       eccentricity of the unbalance mass (m)
    fr      rotation frequency (Hz); W = 2*pi*fr is the angular frequency (rad/s)
    f_n     natural frequency = sqrt(k/m)/(2*pi) (Hz)
    zeta    damping ratio / taux d'amortissement = c/(2*sqrt(k*m)) (-)

Steady-state amplitude (regime permanent), peak value::

    X = m_u*e*W^2 / sqrt((k - m*W^2)^2 + (c*W)^2)        (m)

For this unbalance forcing, the displacement amplitude peaks at
``fr = f_n / sqrt(1 - 2*zeta^2)`` (slightly above f_n), valid for zeta < 1/sqrt(2).
The acceleration amplitude at steady state is ``W^2 * X`` (m/s^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._integrate import integrate_piecewise, validate_finite, validate_time

__all__ = [
    "ILLUSTRATIVE_PARAMS",
    "RotorParams",
    "VibrationResult",
    "rotor_derivatives",
    "simulate_unbalance",
    "steady_state_amplitude",
]


@dataclass(frozen=True)
class RotorParams:
    """Parameters of the 1-DOF rotor.

    Attributes:
        m: mass m (kg), > 0.
        c: damping c (N*s/m), > 0.
        k: stiffness k (N/m), > 0.
        m_u: unbalance mass m_u (kg), >= 0.
        e: eccentricity e (m), >= 0.
    """

    m: float
    c: float
    k: float
    m_u: float
    e: float

    def __post_init__(self) -> None:
        for name in ("m", "c", "k"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        for name in ("m_u", "e"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be >= 0 and finite, got {value}")

    @property
    def f_n(self) -> float:
        """Natural frequency f_n = sqrt(k/m) / (2*pi) (Hz)."""
        return float(np.sqrt(self.k / self.m) / (2.0 * np.pi))

    @property
    def zeta(self) -> float:
        """Damping ratio zeta = c / (2*sqrt(k*m)) (dimensionless)."""
        return float(self.c / (2.0 * np.sqrt(self.k * self.m)))


@dataclass(frozen=True)
class VibrationResult:
    """Simulation result: time (s), displacement (m), velocity (m/s), acceleration (m/s^2)."""

    t: NDArray[np.float64]
    displacement: NDArray[np.float64]
    velocity: NDArray[np.float64]
    acceleration: NDArray[np.float64]


# --- ILLUSTRATIVE values: chosen for illustration, not datasheet values. ---
# f_n = sqrt(4e6/10)/(2*pi) ~ 100.7 Hz, zeta = 0.05.
ILLUSTRATIVE_PARAMS = RotorParams(m=10.0, c=632.455532, k=4.0e6, m_u=0.01, e=0.05)
# ---------------------------------------------------------------------------


def steady_state_amplitude(params: RotorParams, fr: float) -> float:
    """Steady-state displacement amplitude X (m, peak) at rotation frequency fr (Hz)."""
    w = 2.0 * np.pi * fr
    num = params.m_u * params.e * w**2
    den = np.hypot(params.k - params.m * w**2, params.c * w)
    return float(num / den)


def rotor_derivatives(
    params: RotorParams,
    x: float | NDArray[np.float64],
    v: float | NDArray[np.float64],
    t: float | NDArray[np.float64],
    fr: float,
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Right-hand side (dx/dt (m/s), dv/dt (m/s^2)); works on scalars or arrays.

    Args:
        params: rotor parameters.
        x: displacement (m).
        v: velocity (m/s).
        t: time (s).
        fr: rotation frequency (Hz).
    """
    p = params
    w = 2.0 * np.pi * fr
    force = p.m_u * p.e * w**2 * np.cos(w * t)
    return v, (force - p.c * v - p.k * x) / p.m


def simulate_unbalance(
    params: RotorParams,
    t: ArrayLike,
    fr: float,
    x0: tuple[float, float] = (0.0, 0.0),
    *,
    rtol: float = 1e-5,
    atol: float = 1e-10,
    max_step: float | None = None,
) -> VibrationResult:
    """Simulate the response to unbalance at constant rotation frequency fr (Hz).

    Args:
        params: rotor parameters.
        t: strictly increasing, finite time instants (s), at least 2 points.
        fr: rotation frequency (Hz), > 0.
        x0: initial state (displacement (m), velocity (m/s)), finite.
        rtol: relative tolerance of the solver.
        atol: absolute tolerance of the solver (m).
        max_step: maximum solver step (s); None = solver default.

    Returns:
        VibrationResult with displacement, velocity and acceleration (software
        simulation).
    """
    if not (np.isfinite(fr) and fr > 0):
        raise ValueError(f"fr must be positive and finite, got {fr}")
    t_arr = validate_time(t)
    validate_finite("x0", x0)

    def rhs(time: float, y: NDArray[np.float64]) -> list[float]:
        dx, dv = rotor_derivatives(params, float(y[0]), float(y[1]), time, fr)
        return [float(dx), float(dv)]

    states = integrate_piecewise(
        rhs, t_arr, [x0[0], x0[1]], (), rtol=rtol, atol=atol, max_step=max_step
    )
    x, v = states[:, 0], states[:, 1]
    accel = np.asarray(rotor_derivatives(params, x, v, t_arr, fr)[1], dtype=np.float64)
    return VibrationResult(t=t_arr, displacement=x, velocity=v, acceleration=accel)
