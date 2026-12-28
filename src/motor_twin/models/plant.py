"""Simulated machine ("plant") that generates level A's measurements (software simulation).

Machine simulee distincte du jumeau (simulation logicielle). spec §7.0, D1: the plant uses
the twin's equations with "true" parameters drawn 5 to 10 % away from the twin's nominal
values, plus effects the twin does not model. One coupled ODE with state ``[i, w, T]``::

    L * di/dt = U - R(T)*i - K*w
    J * dw/dt = K*i - b*w - c_L * w*|w| * (1 + rho*sin(2*pi*f_r*t))
    C_th * dT/dt = R(T)*i^2 + k_fe*w^2 + b*w^2 - (T - T_amb(t)) / R_th(w)

    R(T)    = R20 * (1 + alpha_Cu*(T - 20))
    R_th(w) = r_th / (1 + cooling*(|w| / w_ref)^n)
    T_amb(t) = T_amb0 + swing * sin(2*pi*t / period)

Symbols and units:
    R20         resistance at 20 degC (ohm); alpha_Cu its temperature coefficient (1/K)
    T           winding temperature (degC); T_amb ambient temperature (degC)
    k_fe        iron-loss coefficient, ``p_fe = k_fe*w^2`` (W*s^2/rad^2, illustrative)
    b*w^2       friction heating (W)
    rho, f_r    relative ripple of the load torque (-) and its frequency (Hz)
    cooling     speed-dependent cooling (-), w_ref reference speed (rad/s): self-ventilated motor;
                n = ``cooling_exponent`` (-), 1 by default (the twin models n = 0.8)
    r_th        thermal resistance at standstill (K/W)
    swing, period  amplitude (degC) and period (s) of the slow ambient drift
    others      as in ``motor_twin.models.twin``

The ambient probe (own noise, small offset) is NOT part of the plant: ``PlantRun.t_amb`` is the
true ambient, the probe is simulated by the caller with the acquisition chain.

Faults (``MachineFault``) are relative steps of ``c_L`` (overload), ``b`` (friction) or ``r_th``
(cooling), from ``start`` (and back to nominal at ``end``). All values are illustrative.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._integrate import integrate_piecewise, validate_finite, validate_time
from .dc_motor import DCMotorParams
from .thermal import ThermalParams
from .twin import ALPHA_CU, TimeInput, TwinParams, as_time_function, fan_steady_state
from .vibration import RotorParams

__all__ = [
    "MachineFault",
    "PlantParams",
    "PlantRun",
    "draw_plant",
    "plant_from_twin",
    "simulate_plant",
    "without_effects",
]

# --- ILLUSTRATIVE values of the D1 effects: chosen, not datasheet values. ---
K_FE = 3.0e-4  # W*s^2/rad^2: about 7 W of iron losses at 157 rad/s
COOLING = 0.3  # R_th(w_ref) = r_th / 1.3
OMEGA_REF = 157.0  # rad/s
LOAD_RIPPLE = 0.05  # relative; slow so that LSODA stays cheap (20 s period)
RIPPLE_FREQ = 0.05  # Hz
AMBIENT_SWING = 2.0  # degC
AMBIENT_PERIOD = 3600.0  # s
# ----------------------------------------------------------------------------

FaultKind = Literal["overload", "friction", "cooling"]


@dataclass(frozen=True)
class PlantParams:
    """True parameters of the simulated machine.

    Attributes:
        motor: true motor; ``motor.r`` is R20, the resistance at 20 degC (ohm).
        c_load: true fan coefficient c_L (N*m*s^2/rad^2), >= 0.
        thermal: true C_th (J/K), r_th (K/W, at standstill) and mean ambient ``t_amb`` (degC).
        rotor: true rotor (the unbalance m_u*e differs from the twin's).
        alpha_cu: copper temperature coefficient (1/K), >= 0.
        k_fe: iron-loss coefficient (W*s^2/rad^2), >= 0.
        cooling: speed-dependent cooling (-), >= 0.
        omega_ref: reference speed of the cooling law (rad/s), > 0.
        cooling_exponent: exponent n of the cooling law (-), > 0.
        load_ripple: relative ripple of the load torque (-), in [0, 1).
        ripple_freq: ripple frequency (Hz), >= 0.
        ambient_swing: amplitude of the ambient drift (degC), >= 0.
        ambient_period: period of the ambient drift (s), > 0.
        friction_heating: whether ``b*w^2`` heats the winding (the D1 friction-loss effect).
    """

    motor: DCMotorParams
    c_load: float
    thermal: ThermalParams
    rotor: RotorParams
    alpha_cu: float = ALPHA_CU
    k_fe: float = K_FE
    cooling: float = COOLING
    omega_ref: float = OMEGA_REF
    load_ripple: float = LOAD_RIPPLE
    ripple_freq: float = RIPPLE_FREQ
    ambient_swing: float = AMBIENT_SWING
    ambient_period: float = AMBIENT_PERIOD
    friction_heating: bool = True
    cooling_exponent: float = 1.0

    def __post_init__(self) -> None:
        for name in ("c_load", "alpha_cu", "k_fe", "cooling", "ripple_freq", "ambient_swing"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be >= 0 and finite, got {value}")
        for name in ("omega_ref", "ambient_period", "cooling_exponent"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be > 0 and finite, got {value}")
        if not (np.isfinite(self.load_ripple) and 0 <= self.load_ripple < 1):
            raise ValueError(f"load_ripple must be in [0, 1), got {self.load_ripple}")

    def resistance(self, temp: float) -> float:
        """R(T) = R20 * (1 + alpha_Cu*(T - 20)) (ohm), T in degC."""
        return self.motor.r * (1.0 + self.alpha_cu * (temp - 20.0))

    def effective_r_th(self, omega: float) -> float:
        """R_th(w) = r_th / (1 + cooling*(|w|/w_ref)^n) (K/W), w in rad/s."""
        return self.thermal.r_th / (self._cooling_factor(omega))

    def _cooling_factor(self, omega: float) -> float:
        """1 + cooling*(|w|/w_ref)^n (-); computed as before when n = 1."""
        if self.cooling_exponent == 1.0:
            return 1.0 + self.cooling * abs(omega) / self.omega_ref
        return 1.0 + self.cooling * (abs(omega) / self.omega_ref) ** self.cooling_exponent

    def ambient(self, time: float) -> float:
        """True ambient temperature T_amb(t) (degC)."""
        return self.thermal.t_amb + self.ambient_swing * math.sin(
            2.0 * math.pi * time / self.ambient_period
        )


@dataclass(frozen=True)
class MachineFault:
    """Relative step change of a machine parameter (the fault of the plant).

    Attributes:
        kind: "overload" (c_L), "friction" (b) or "cooling" (r_th).
        start: onset time (s), finite.
        magnitude: relative change, e.g. 0.3 = +30 %; must be > -1.
        end: time (s) when the parameter returns to nominal, or None (stays).
    """

    kind: FaultKind
    start: float
    magnitude: float
    end: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("overload", "friction", "cooling"):
            raise ValueError(f"unknown fault kind {self.kind!r}")
        validate_finite("start", self.start)
        if not (np.isfinite(self.magnitude) and self.magnitude > -1.0):
            raise ValueError(f"magnitude must be finite and > -1, got {self.magnitude}")
        if self.end is not None and not (np.isfinite(self.end) and self.end > self.start):
            raise ValueError(f"end must be finite and > start, got {self.end}")


@dataclass(frozen=True)
class PlantRun:
    """Plant run at the instants ``t``: voltage (V), current (A), speed (rad/s), winding
    temperature (degC) and TRUE ambient temperature (degC); no sensor noise yet."""

    t: NDArray[np.float64]
    voltage: NDArray[np.float64]
    current: NDArray[np.float64]
    speed: NDArray[np.float64]
    temperature: NDArray[np.float64]
    t_amb: NDArray[np.float64]


def without_effects(params: PlantParams) -> PlantParams:
    """Copy of ``params`` with every D1 effect switched off (constant R, no iron or friction
    heating, speed-independent cooling, no ripple, constant ambient)."""
    return replace(
        params,
        alpha_cu=0.0,
        k_fe=0.0,
        cooling=0.0,
        load_ripple=0.0,
        ambient_swing=0.0,
        friction_heating=False,
    )


def plant_from_twin(twin: TwinParams) -> PlantParams:
    """Plant with the twin's own parameters and every D1 effect off (check of equivalence).

    The twin models R(T) and the speed cooling G(w), so the plant mirrors ``alpha_cu``,
    ``cooling``, ``omega_ref`` and ``cooling_exponent`` of the twin, and the twin's lumped loss
    ``k_w*w^2`` is the plant's single w^2 heat term ``k_fe`` (``friction_heating`` stays off).
    """
    return replace(
        without_effects(
            PlantParams(
                motor=twin.motor, c_load=twin.c_load, thermal=twin.thermal, rotor=twin.rotor
            )
        ),
        alpha_cu=twin.alpha_r,
        cooling=twin.cooling,
        omega_ref=twin.omega_ref,
        cooling_exponent=twin.cooling_exponent,
        k_fe=twin.k_w,
    )


def draw_plant(
    twin: TwinParams,
    rng: np.random.Generator,
    spread: tuple[float, float] = (0.05, 0.10),
) -> PlantParams:
    """Draw the true machine around the twin's nominal values (D1).

    R, K, J, b, c_L, C_th, R_th and m_u*e are each multiplied by ``1 + s*m`` with ``m`` uniform
    in ``spread`` (a fraction, e.g. 0.05 to 0.10) and ``s`` = +1 or -1 at random. L, the rotor's
    m, c, k and the mean ambient are kept. The D1 effects take their illustrative defaults.
    """
    lo, hi = spread
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo <= hi < 1):
        raise ValueError(f"spread must satisfy 0 <= lo <= hi < 1, got {spread}")

    def factor() -> float:
        return 1.0 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(lo, hi))

    m, th, ro = twin.motor, twin.thermal, twin.rotor
    motor = DCMotorParams(
        r=m.r * factor(), l=m.l, k=m.k * factor(), j=m.j * factor(), b=m.b * factor()
    )
    c_load = twin.c_load * factor()
    thermal = ThermalParams(c_th=th.c_th * factor(), r_th=th.r_th * factor(), t_amb=th.t_amb)
    rotor = replace(ro, m_u=ro.m_u * factor())
    return PlantParams(motor=motor, c_load=c_load, thermal=thermal, rotor=rotor)


def _initial_state(
    p: PlantParams, u0: float, tamb0: float, temp0: float | None
) -> tuple[float, float, float]:
    """Steady state (i, w, T) at t0: fixed-point iteration on T (R(T) and R_th(w) couple them).

    The ripple is ignored (its mean is zero). With ``temp0`` given, only (i, w) are
    computed, at that temperature.
    """
    m = p.motor
    temp = tamb0 if temp0 is None else float(temp0)
    i = w = 0.0
    for _ in range(200):
        i, w = fan_steady_state(p.resistance(temp), m.k, m.b, p.c_load, u0)
        if temp0 is not None:
            break
        heat = (
            p.resistance(temp) * i * i
            + p.k_fe * w * w
            + (m.b * w * w if p.friction_heating else 0.0)
        )
        new = tamb0 + heat * p.effective_r_th(w)
        done = abs(new - temp) < 1e-10
        temp = new
        if done:
            break
    return i, w, temp


def simulate_plant(
    params: PlantParams,
    t: ArrayLike,
    u: TimeInput,
    *,
    breakpoints: Sequence[float] = (),
    faults: Sequence[MachineFault] = (),
    temp0: float | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-9,
) -> PlantRun:
    """Simulate the machine (simulation logicielle), LSODA through ``integrate_piecewise``.

    Args:
        params: true machine.
        t: strictly increasing, finite instants (s), at least 2 points.
        u: supply voltage U (V): scalar, callable of t or array sampled at ``t``.
        breakpoints: instants (s) where a callable ``u`` jumps or has a kink.
        faults: machine faults; their start / end times are solver breakpoints.
        temp0: initial winding temperature (degC); default steady state at t[0] (the
            current and speed are always started in steady state).
        rtol: relative tolerance of the solver.
        atol: absolute tolerance of the solver.
    """
    p = params
    t_arr = validate_time(t)
    u_fn = as_time_function("u", u, t_arr)
    t0, t_end = float(t_arr[0]), float(t_arr[-1])
    i0, w0, T0 = _initial_state(p, u_fn(t0), p.ambient(t0), temp0)

    events = sorted(
        {e for f in faults for e in (f.start, f.end) if e is not None and t0 < e < t_end}
    )
    edges = [t0, *events, t_end]
    states = np.empty((t_arr.size, 3))
    state = [i0, w0, T0]
    omega_el = 2.0 * math.pi * p.ripple_freq
    m = p.motor

    for n, (a, c) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mid = 0.5 * (a + c)
        mult = {"overload": 1.0, "friction": 1.0, "cooling": 1.0}
        for f in faults:
            if f.start <= mid and (f.end is None or mid < f.end):
                mult[f.kind] *= 1.0 + f.magnitude
        b_eff, c_eff, rth0 = (
            m.b * mult["friction"],
            p.c_load * mult["overload"],
            p.thermal.r_th * mult["cooling"],
        )
        heat_b = 1.0 if p.friction_heating else 0.0

        def rhs(
            time: float,
            y: NDArray[np.float64],
            b_eff: float = b_eff,
            c_eff: float = c_eff,
            rth0: float = rth0,
            heat_b: float = heat_b,
        ) -> list[float]:
            cur, om, temp = float(y[0]), float(y[1]), float(y[2])
            res = p.motor.r * (1.0 + p.alpha_cu * (temp - 20.0))
            ripple = 1.0 + p.load_ripple * math.sin(omega_el * time)
            r_th = rth0 / p._cooling_factor(om)
            di = (u_fn(time) - res * cur - m.k * om) / m.l
            dw = (m.k * cur - b_eff * om - c_eff * om * abs(om) * ripple) / m.j
            heat = res * cur * cur + (p.k_fe + heat_b * b_eff) * om * om
            dtemp = (heat - (temp - p.ambient(time)) / r_th) / p.thermal.c_th
            return [di, dw, dtemp]

        mask = (t_arr >= a) & (t_arr <= c) if n == 0 else (t_arr > a) & (t_arr <= c)
        pts = t_arr[mask]
        seg_t = np.unique(np.concatenate(([a], pts, [c])))
        seg = integrate_piecewise(rhs, seg_t, state, breakpoints, rtol=rtol, atol=atol)
        states[mask] = seg[np.searchsorted(seg_t, pts)]
        state = list(seg[-1])

    voltage = np.array([u_fn(float(x)) for x in t_arr])
    t_amb = np.array([p.ambient(float(x)) for x in t_arr])
    return PlantRun(
        t=t_arr,
        voltage=voltage,
        current=states[:, 0],
        speed=states[:, 1],
        temperature=states[:, 2],
        t_amb=t_amb,
    )
