"""DC motor electrical + mechanical model (software simulation).

Modele electromecanique d'un moteur a courant continu (simulation logicielle).

Equations::

    L * di/dt = U - R*i - K*w
    J * dw/dt = K*i - b*w - C_load

Symbols and units:
    U       armature voltage / tension d'induit (V)
    i       armature current / courant (A)
    w       angular speed / vitesse angulaire (rad/s)
    R       armature resistance / resistance d'induit (ohm)
    L       armature inductance / inductance (H)
    K       torque and back-EMF constant (N*m/A = V*s/rad)
    J       rotor inertia / inertie (kg*m^2)
    b       viscous friction / frottement visqueux (N*m*s/rad)
    C_load  load torque / couple de charge (N*m)
    K*i     motor torque / couple moteur (N*m)

Time constants: electrical ``L/R`` (milliseconds) and mechanical (~ J*R/(R*b+K^2)),
so the system is stiff: a stiff-capable solver (LSODA) is used.

Steady state (regime permanent), from the 2x2 linear system obtained with
di/dt = dw/dt = 0::

    [ R   K ] [i]   [ U      ]
    [ K  -b ] [w] = [ C_load ]

(row 1: U = R*i + K*w; row 2: K*i - b*w = C_load), whose solution is::

    w_ss = (K*U - R*C_load) / (R*b + K^2)
    i_ss = (b*w_ss + C_load) / K

At no load: ``w_ss = K*U/(R*b + K^2)`` and ``i_ss = b*w_ss/K``.

Callable inputs (``u``, ``load_torque``) must be smooth between ``breakpoints``;
give the instants of any jump (voltage or load step) in ``breakpoints``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._integrate import integrate_piecewise, validate_finite, validate_time

__all__ = [
    "ILLUSTRATIVE_PARAMS",
    "DCMotorParams",
    "DCMotorResult",
    "dc_motor_derivatives",
    "simulate_dc_motor",
    "steady_state",
]


@dataclass(frozen=True)
class DCMotorParams:
    """Parameters of the DC motor.

    Attributes:
        r: armature resistance R (ohm), > 0.
        l: armature inductance L (H), > 0.
        k: torque / back-EMF constant K (N*m/A = V*s/rad), > 0.
        j: rotor inertia J (kg*m^2), > 0.
        b: viscous friction b (N*m*s/rad), >= 0.
    """

    r: float
    l: float  # noqa: E741
    k: float
    j: float
    b: float

    def __post_init__(self) -> None:
        for name in ("r", "l", "k", "j"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if not (np.isfinite(self.b) and self.b >= 0):
            raise ValueError(f"b must be >= 0 and finite, got {self.b}")


@dataclass(frozen=True)
class DCMotorResult:
    """Simulation result: time (s), current (A), speed (rad/s)."""

    t: NDArray[np.float64]
    current: NDArray[np.float64]
    speed: NDArray[np.float64]


# --- ILLUSTRATIVE values: chosen for illustration, not datasheet values. ---
ILLUSTRATIVE_PARAMS = DCMotorParams(r=1.0, l=0.005, k=0.1, j=0.01, b=1e-3)
# ---------------------------------------------------------------------------


def steady_state(params: DCMotorParams, u: float, load_torque: float = 0.0) -> tuple[float, float]:
    """Steady-state (i_ss (A), w_ss (rad/s)) for constant U (V) and C_load (N*m).

    w_ss = (K*U - R*C_load) / (R*b + K^2),  i_ss = (b*w_ss + C_load) / K.
    """
    validate_finite("u", u)
    validate_finite("load_torque", load_torque)
    p = params
    w_ss = (p.k * u - p.r * load_torque) / (p.r * p.b + p.k**2)
    i_ss = (p.b * w_ss + load_torque) / p.k
    return float(i_ss), float(w_ss)


def dc_motor_derivatives(
    params: DCMotorParams, i: float, w: float, u: float, load: float
) -> tuple[float, float]:
    """Right-hand side (di/dt (A/s), dw/dt (rad/s^2)).

    Args:
        params: motor parameters.
        i: current (A).
        w: speed (rad/s).
        u: voltage U (V).
        load: load torque C_load (N*m).
    """
    p = params
    return (u - p.r * i - p.k * w) / p.l, (p.k * i - p.b * w - load) / p.j


def simulate_dc_motor(
    params: DCMotorParams,
    t: ArrayLike,
    u: float | Callable[[float], float],
    load_torque: float | Callable[[float], float] = 0.0,
    x0: tuple[float, float] = (0.0, 0.0),
    *,
    breakpoints: Sequence[float] = (),
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: float | None = None,
) -> DCMotorResult:
    """Simulate i(t) and w(t), software simulation.

    Args:
        params: motor parameters.
        t: strictly increasing, finite time instants (s), at least 2 points.
        u: voltage U (V), constant or callable u(t).
        load_torque: C_load (N*m), constant or callable of t.
        x0: initial state (i (A), w (rad/s)), finite.
        breakpoints: instants (s) where ``u`` or ``load_torque`` jump; the solver
            restarts there. Callables must be smooth between breakpoints.
        rtol: relative tolerance of the solver.
        atol: absolute tolerance of the solver.
        max_step: maximum solver step (s); None = solver default.
    """
    t_arr = validate_time(t)
    validate_finite("x0", x0)

    def rhs(time: float, x: NDArray[np.float64]) -> list[float]:
        volt = float(u(time)) if callable(u) else float(u)
        torque = float(load_torque(time)) if callable(load_torque) else float(load_torque)
        di, dw = dc_motor_derivatives(params, float(x[0]), float(x[1]), volt, torque)
        return [di, dw]

    states = integrate_piecewise(
        rhs, t_arr, [x0[0], x0[1]], breakpoints, rtol=rtol, atol=atol, max_step=max_step
    )
    return DCMotorResult(t=t_arr, current=states[:, 0], speed=states[:, 1])
