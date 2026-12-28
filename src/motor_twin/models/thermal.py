"""First-order thermal model of a motor winding (software simulation).

Modele thermique du premier ordre (simulation logicielle, no physical data).

Equation::

    C_th * dT/dt = P_loss - (T - T_amb) / R_th        tau = R_th * C_th

Symbols and units:
    T        temperature of the winding / temperature (degC)
    T_amb    ambient temperature / temperature ambiante (degC)
    P_loss   power dissipated as heat / pertes (W), Joule losses only in the
             first version (P_loss ~ R * i^2), iron and mechanical losses neglected
    C_th     thermal capacity / capacite thermique (J/K)
    R_th     thermal resistance to ambient / resistance thermique (K/W)
    tau      time constant / constante de temps (s)
    t        time / temps (s)

Steady state (regime permanent): ``T_ss = T_amb + P_loss * R_th``.
At ``t = tau`` (from T(0) = T_amb) the rise reaches ``1 - exp(-1)`` = 63.2 % of
``T_ss - T_amb``.

A degraded cooling (e.g. clogged fan) is simulated with a time-varying R_th.
Callable inputs (``p_loss``, ``r_th``) must be smooth between ``breakpoints``;
give the instants of any jump in ``breakpoints``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._integrate import integrate_piecewise, validate_finite, validate_time

__all__ = [
    "ILLUSTRATIVE_PARAMS",
    "ThermalParams",
    "ThermalResult",
    "simulate_thermal",
    "steady_state_temperature",
    "thermal_derivative",
]


@dataclass(frozen=True)
class ThermalParams:
    """Parameters of the first-order thermal model.

    Attributes:
        c_th: thermal capacity C_th (J/K), > 0.
        r_th: thermal resistance R_th (K/W), > 0.
        t_amb: ambient temperature T_amb (degC).
    """

    c_th: float
    r_th: float
    t_amb: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.c_th) and self.c_th > 0):
            raise ValueError(f"c_th must be positive and finite, got {self.c_th}")
        if not (np.isfinite(self.r_th) and self.r_th > 0):
            raise ValueError(f"r_th must be positive and finite, got {self.r_th}")
        if not np.isfinite(self.t_amb):
            raise ValueError(f"t_amb must be finite, got {self.t_amb}")

    @property
    def tau(self) -> float:
        """Time constant tau = R_th * C_th (s)."""
        return self.r_th * self.c_th


@dataclass(frozen=True)
class ThermalResult:
    """Simulation result: time t (s) and temperature (degC)."""

    t: NDArray[np.float64]
    temperature: NDArray[np.float64]


# --- ILLUSTRATIVE values: chosen for illustration, not datasheet values. ---
# Taken from the project plan's prototype figures (tau = 0.5 * 2400 = 1200 s).
ILLUSTRATIVE_PARAMS = ThermalParams(c_th=2400.0, r_th=0.5, t_amb=25.0)
# ---------------------------------------------------------------------------


def steady_state_temperature(params: ThermalParams, p_loss: float) -> float:
    """Steady-state temperature T_amb + P_loss * R_th (degC).

    Args:
        params: thermal parameters.
        p_loss: constant heat power P_loss (W), finite and >= 0.
    """
    if not (np.isfinite(p_loss) and p_loss >= 0):
        raise ValueError(f"p_loss must be finite and >= 0, got {p_loss}")
    return params.t_amb + p_loss * params.r_th


def thermal_derivative(
    params: ThermalParams, temp: float, p_loss: float, r_th: float | None = None
) -> float:
    """Right-hand side dT/dt (K/s) for temperature ``temp`` (degC).

    Args:
        params: thermal parameters.
        temp: temperature T (degC).
        p_loss: heat power P_loss (W).
        r_th: optional thermal resistance (K/W) overriding ``params.r_th``.
    """
    r = params.r_th if r_th is None else r_th
    return (p_loss - (temp - params.t_amb) / r) / params.c_th


def simulate_thermal(
    params: ThermalParams,
    t: ArrayLike,
    p_loss: float | Callable[[float], float],
    temp0: float | None = None,
    r_th: Callable[[float], float] | None = None,
    *,
    breakpoints: Sequence[float] = (),
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_step: float | None = None,
) -> ThermalResult:
    """Simulate the temperature T(t) (degC), software simulation.

    Args:
        params: thermal parameters.
        t: strictly increasing, finite time instants (s), at least 2 points.
        p_loss: constant power (W) or callable p(t) in W.
        temp0: initial temperature T(t[0]) (degC); defaults to ``params.t_amb``.
        r_th: optional callable R_th(t) (K/W) overriding ``params.r_th``
            (degraded cooling); must return positive finite values.
        breakpoints: instants (s) where ``p_loss`` or ``r_th`` jump; the solver
            restarts there. Callables must be smooth between breakpoints.
        rtol: relative tolerance of the solver.
        atol: absolute tolerance of the solver (K).
        max_step: maximum solver step (s); None = solver default.
    """
    t_arr = validate_time(t)
    start = params.t_amb if temp0 is None else float(temp0)
    validate_finite("temp0", start)

    def resistance(time: float) -> float:
        if r_th is None:
            return params.r_th
        value = float(r_th(time))
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"r_th(t) must be positive and finite, got {value} at t={time}")
        return value

    def rhs(time: float, y: NDArray[np.float64]) -> list[float]:
        power = float(p_loss(time)) if callable(p_loss) else float(p_loss)
        return [thermal_derivative(params, float(y[0]), power, resistance(time))]

    states = integrate_piecewise(
        rhs, t_arr, [start], breakpoints, rtol=rtol, atol=atol, max_step=max_step
    )
    return ThermalResult(t=t_arr, temperature=states[:, 0])
