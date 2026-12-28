"""Coupled digital twin of the motor + fan (software simulation).

Jumeau numerique couple : moteur a courant continu + charge de type ventilateur +
thermique + vibration (simulation logicielle).

Inputs known in operation (spec §7.0, D2): the supply voltage ``U(t)``, the ambient
temperature ``T_amb(t)`` and, for the vibration part only, the measured speed. The load
follows the fan / pump law, so no torque sensor is needed::

    L * di/dt = U - R(T)*i - K*w
    J * dw/dt = K*i - b*w - c_L * w*|w|
    C_th * dT/dt = R(T)*i^2 + k_w*w^2 - G(w) * (T - T_amb)
    R(T) = R20 * (1 + alpha_r*(T - 20))
    G(w) = (1 + c*(|w|/w_ref)^n) / R_th0

Symbols and units:
    U       armature voltage / tension d'induit (V)
    i       armature current / courant (A)
    w       angular speed / vitesse angulaire (rad/s)
    T       winding temperature / temperature de l'enroulement (degC)
    T_amb   ambient temperature / temperature ambiante (degC)
    R, L    armature resistance (ohm) and inductance (H); R(T) is the resistance at the
            winding temperature T, R20 = ``motor.r`` its value at 20 degC (ohm)
    alpha_r temperature coefficient of the copper resistance (1/K), 3.93e-3 for annealed
            copper (``ALPHA_CU``); ``alpha_r = 0`` gives a constant R = R20
    K       torque and back-EMF constant (N*m/A = V*s/rad)
    J, b    rotor inertia (kg*m^2) and viscous friction (N*m*s/rad)
    c_L     fan load coefficient (N*m*s^2/rad^2): C_load = c_L * w * |w| (N*m)
    C_th    thermal capacity (J/K)
    G(w)    thermal conductance to ambient (W/K); R_th(w) = 1/G(w) (K/W)
    R_th0   thermal resistance at standstill (K/W) = ``thermal.r_th``
    k_w     lumped iron + mechanical (friction) loss coefficient (W*s^2/rad^2): P_w = k_w*w^2 (W)
            heats the winding (standard motor loss breakdown; illustrative, fitted). The
            thermal model has ONE lumped node, so every loss heats the same mass and k_w
            is an effective coefficient (a two-node winding/core network would split them)
    c, w_ref, n  speed-cooling coefficient (-), reference speed (rad/s) and exponent (-):
            ``cooling``, ``omega_ref``, ``cooling_exponent`` of ``TwinParams``. n = 0.8 is a
            MODELLING CHOICE (forced convection: heat-transfer coefficient ~ Re^0.8 with the air
            speed ~ w; to cite in the report); it deliberately differs from the plant's n = 1.

The temperature is driven by the *predicted* current (P = R*i_hat^2) in ``predict`` and
by a *measured* current in ``predict_temperature`` (the r_T* residual of spec §7.0, D3). R(T)
always uses the twin's OWN temperature state (the measured winding temperature only in
``predict_electromechanical``, which has no thermal state: it is the fit's input).
Decision of 2026-12-20 (changes spec §7.0 D1): R(T) is modelled, because the unmodelled
R(T) gave the healthy thermal residual a run-level offset (false alarms). Decision of
2026-12-21: the speed-dependent cooling G(w) is modelled too, because the residual's run offset
then tracked the run's mean speed (a self-ventilated motor cools better when it turns faster).
G(w) uses the twin's own speed state in ``predict`` and a given speed in ``predict_temperature``.

Steady state (regime permanent) at constant U >= 0 and a given R (R(T) at the temperature T):
with ``i = (U - K*w)/R`` the torque balance ``K*i = b*w + c_L*w^2`` is the quadratic
``c_L*w^2 + B*w - q = 0`` with
``B = b + K^2/R`` and ``q = K*U/R``, whose positive root is::

    w_ss = 2*q / (B + sqrt(B^2 + 4*c_L*q)),    i_ss = (U - K*w_ss)/R

(odd in U: ``w_ss(-U) = -w_ss(U)``). With ``alpha_r > 0`` the winding steady state is the fixed
point ``T = T_amb + (R(T)*i_ss(R(T))^2 + k_w*w_ss^2)/G(w_ss)``, found by iteration in
``predict``.

Assumptions: linear electrical model; the winding is heated by the Joule losses R(T)*i^2 and by
the lumped speed-dependent losses k_w*w^2 (iron + friction, in the thermal model only; the
mechanical equation is not changed); constant parameters except R(T) and G(w); radial unbalance
only for the vibration.

Illustrative operating point of ``ILLUSTRATIVE_TWIN`` (all values CHOSEN, none from a
datasheet): at the nominal voltage U = 24 V the motor turns at about 157 rad/s
(fr = 25 Hz, the vibration demos' value at constant R) with i of about 10.3 A. With R(T) and the
fan cooling (k_w = 0, c = 0.3), the winding steady state at 24 V and T_amb = 25 degC is
T = 46.2 degC (+21 K): w = 154 rad/s, i = 9.99 A, copper losses 55 W, R_th(w) = 0.386 K/W;
tau_th = R_th0*C_th = 1200 s at standstill (about 1000 s at this speed,
C_th/(G(w) - R20*alpha_r*i^2): the R(T) loop slows the response);
tau_e = L/R = 4 ms.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

from ._integrate import integrate_piecewise, validate_finite, validate_time
from .dc_motor import DCMotorParams
from .thermal import ThermalParams
from .vibration import ILLUSTRATIVE_PARAMS as _ILLUSTRATIVE_ROTOR
from .vibration import RotorParams, steady_state_amplitude

__all__ = [
    "ALPHA_CU",
    "ILLUSTRATIVE_TWIN",
    "U_NOMINAL",
    "TwinParams",
    "TwinPrediction",
    "fan_steady_state",
    "predict",
    "predict_1x_velocity",
    "predict_electromechanical",
    "predict_temperature",
    "steady_state",
]

ALPHA_CU = 3.93e-3  # 1/K, annealed copper at 20 degC (to cite in the report)

OMEGA_REF = 157.0  # rad/s, reference speed of the cooling law (nominal speed, illustrative)
COOLING_EXPONENT = 0.8  # -, forced convection (modelling choice, to cite in the report)

TimeInput = float | Callable[[float], float] | ArrayLike


@dataclass(frozen=True)
class TwinParams:
    """Parameters of the coupled twin.

    Attributes:
        motor: DC motor parameters (R, L, K, J, b).
        c_load: fan load coefficient c_L (N*m*s^2/rad^2), finite and >= 0.
        thermal: thermal parameters (C_th, R_th; ``t_amb`` is only a nominal value, the
            ambient temperature is an input of ``predict``). ``r_th`` is R_th0, the thermal
            resistance at standstill.
        rotor: 1-DOF rotor parameters (m, c, k, m_u, e).
        alpha_r: temperature coefficient of the resistance (1/K), finite and >= 0. With
            ``alpha_r > 0``, ``motor.r`` is R20, the resistance at 20 degC (ohm); with 0 it is
            the constant resistance.
        cooling: speed-cooling coefficient c (-), finite and >= 0; 0 = speed-independent R_th0.
        omega_ref: reference speed w_ref of the cooling law (rad/s), finite and > 0.
        cooling_exponent: exponent n of the cooling law (-), finite and > 0; 0.8 by default
            (modelling choice, forced convection).
        k_w: lumped iron + friction loss coefficient (W*s^2/rad^2), finite and >= 0: the heat
            P_w = k_w*w^2 (W) warms the winding; 0 by default (the fit estimates it).
    """

    motor: DCMotorParams
    c_load: float
    thermal: ThermalParams
    rotor: RotorParams
    alpha_r: float = 0.0
    cooling: float = 0.0
    omega_ref: float = OMEGA_REF
    cooling_exponent: float = COOLING_EXPONENT
    k_w: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.motor, DCMotorParams):
            raise TypeError("motor must be a DCMotorParams")
        if not isinstance(self.thermal, ThermalParams):
            raise TypeError("thermal must be a ThermalParams")
        if not isinstance(self.rotor, RotorParams):
            raise TypeError("rotor must be a RotorParams")
        if not (np.isfinite(self.c_load) and self.c_load >= 0):
            raise ValueError(f"c_load must be >= 0 and finite, got {self.c_load}")
        if not (np.isfinite(self.alpha_r) and self.alpha_r >= 0):
            raise ValueError(f"alpha_r must be >= 0 and finite, got {self.alpha_r}")
        if not (np.isfinite(self.cooling) and self.cooling >= 0):
            raise ValueError(f"cooling must be >= 0 and finite, got {self.cooling}")
        if not (np.isfinite(self.k_w) and self.k_w >= 0):
            raise ValueError(f"k_w must be >= 0 and finite, got {self.k_w}")
        for name in ("omega_ref", "cooling_exponent"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be > 0 and finite, got {value}")

    def resistance(self, temp: float) -> float:
        """R(T) = R20*(1 + alpha_r*(T - 20)) (ohm), T in degC; ``motor.r`` if alpha_r = 0."""
        if self.alpha_r == 0.0:
            return self.motor.r
        return self.motor.r * (1.0 + self.alpha_r * (temp - 20.0))

    def conductance(self, omega: float) -> float:
        """G(w) = (1 + c*(|w|/w_ref)^n)/R_th0 (W/K), w in rad/s; 1/R_th0 if cooling = 0."""
        if self.cooling == 0.0:
            return 1.0 / self.thermal.r_th
        ratio = abs(omega) / self.omega_ref
        return (1.0 + self.cooling * ratio**self.cooling_exponent) / self.thermal.r_th


@dataclass(frozen=True)
class TwinPrediction:
    """Twin outputs at the instants ``t``: current (A), speed (rad/s), temperature (degC)."""

    t: NDArray[np.float64]
    current: NDArray[np.float64]
    speed: NDArray[np.float64]
    temperature: NDArray[np.float64]


# --- ILLUSTRATIVE values: chosen for illustration, not datasheet values. ---
# Own DC-motor values (dc_motor.ILLUSTRATIVE_PARAMS is left untouched). With K = 0.12,
# R = 0.5 and c_L = 4.4e-5, U = 24 V gives w = 157 rad/s (see the module docstring).
U_NOMINAL = 24.0  # V, nominal supply voltage
ILLUSTRATIVE_TWIN = TwinParams(
    motor=DCMotorParams(r=0.5, l=0.002, k=0.12, j=0.02, b=1.0e-3),
    c_load=4.4e-5,
    thermal=ThermalParams(c_th=2400.0, r_th=0.5, t_amb=25.0),
    rotor=_ILLUSTRATIVE_ROTOR,
    cooling=0.3,  # illustrative; the plant uses the same nominal value (with n = 1)
    omega_ref=OMEGA_REF,
    alpha_r=ALPHA_CU,  # motor.r = 0.5 ohm is R20 (the plant draws its R20 around it)
)
# ---------------------------------------------------------------------------


def fan_steady_state(r: float, k: float, b: float, c_load: float, u: float) -> tuple[float, float]:
    """Steady state (i (A), w (rad/s)) of a DC motor with the fan law, analytic.

    Solves ``K*i = b*w + c_L*w*|w|`` with ``i = (U - K*w)/R`` (see the module docstring).

    Args:
        r: resistance R (ohm), > 0.
        k: constant K (N*m/A), > 0.
        b: viscous friction b (N*m*s/rad), >= 0.
        c_load: fan coefficient c_L (N*m*s^2/rad^2), >= 0.
        u: constant voltage U (V).

    Raises:
        RuntimeError: if the root does not satisfy the torque balance (self-check).
    """
    validate_finite("u", u)
    q = k * abs(u) / r
    big_b = b + k * k / r
    w = float(np.copysign(2.0 * q / (big_b + np.sqrt(big_b * big_b + 4.0 * c_load * q)), u))
    i = (u - k * w) / r
    residual = k * i - b * w - c_load * w * abs(w)
    scale = max(abs(k * i), abs(b * w), 1e-12)
    if abs(residual) > 1e-9 * scale:
        raise RuntimeError(f"steady state does not satisfy the torque balance: {residual:.3e}")
    return float(i), w


def steady_state(params: TwinParams, u: float, temp: float | None = None) -> tuple[float, float]:
    """Steady-state (i_ss (A), w_ss (rad/s)) of the twin at constant voltage U (V).

    The resistance is R(temp) if ``alpha_r > 0`` and ``temp`` (winding temperature, degC) is
    given, else ``motor.r``.
    """
    m = params.motor
    r = params.resistance(temp) if (params.alpha_r > 0 and temp is not None) else m.r
    return fan_steady_state(r, m.k, m.b, params.c_load, u)


def as_time_function(
    name: str, value: TimeInput, t: NDArray[np.float64]
) -> Callable[[float], float]:
    """Turn a scalar, a callable of t or a 1-D array sampled at ``t`` into a function of t.

    Arrays are interpolated between the samples by a shape-preserving cubic Hermite curve
    (PCHIP) and held constant outside [t0, t_end]; the input is copied, never modified.
    """
    if callable(value):
        func = value
        return lambda time: float(func(time))
    arr = np.array(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if arr.ndim == 0:
        const = float(arr)
        return lambda time: const
    if arr.shape != t.shape:
        raise ValueError(f"{name} must have the same length as t ({t.size}), got {arr.shape}")
    # Shape-preserving cubic Hermite (PCHIP): C1, so no kink at every sample (a piecewise-linear
    # input makes LSODA restart at each sample and is ~40x slower). Evaluated in plain Python
    # because a scalar call of the scipy object costs 25 us and the solver calls it 1e5 times.
    knots = t.tolist()
    values = arr.tolist()
    slopes = PchipInterpolator(t, arr)(t, 1).tolist()  # derivative at the knots

    def interpolate(time: float) -> float:
        k = min(max(bisect_right(knots, time) - 1, 0), len(knots) - 2)
        h = knots[k + 1] - knots[k]
        s = min(max((time - knots[k]) / h, 0.0), 1.0)  # clamped: constant outside [t0, t_end]
        s2, s3 = s * s, s * s * s
        return (
            (2 * s3 - 3 * s2 + 1) * values[k]
            + (s3 - 2 * s2 + s) * h * slopes[k]
            + (-2 * s3 + 3 * s2) * values[k + 1]
            + (s3 - s2) * h * slopes[k + 1]
        )

    return interpolate


def _sample_at(name: str, value: TimeInput, t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Values of an input at the instants ``t`` (the array itself, validated, if it is sampled
    at ``t``: the interpolant passes through its samples, so this skips the PCHIP set-up)."""
    if not callable(value):
        arr = np.array(value, dtype=float)
        if arr.shape == t.shape:
            validate_finite(name, arr)
            return arr
    func = as_time_function(name, value, t)
    return np.array([func(float(x)) for x in t])


def _simulate(
    params: TwinParams,
    t: NDArray[np.float64],
    u_fn: Callable[[float], float],
    tamb_fn: Callable[[float], float],
    temp_fn: Callable[[float], float] | None,
    breakpoints: Sequence[float],
    temp0: float | None,
    with_thermal: bool,
    rtol: float,
    atol: float,
) -> NDArray[np.float64]:
    """State ``[i, w(, T)]``; R(T) uses the predicted T (thermal) or ``temp_fn`` (measured T)."""
    motor, c_load = params.motor, params.c_load
    c_th, r_th = params.thermal.c_th, params.thermal.r_th
    constant_g = params.cooling == 0.0
    t0 = float(t[0])
    u0 = u_fn(t0)
    if with_thermal and temp0 is None:
        start = _winding_fixed_point(params, u0, tamb_fn(t0))
    elif with_thermal:
        start = float(temp0)  # type: ignore[arg-type]
    else:
        start = None if temp_fn is None else temp_fn(t0)
    i0, w0 = steady_state(params, u0, start)  # at R(T0)
    y0 = [i0, w0]
    if with_thermal:
        y0.append(float(start))  # type: ignore[arg-type]

    def rhs(time: float, y: NDArray[np.float64]) -> list[float]:
        if with_thermal:
            res = params.resistance(float(y[2]))
        else:
            res = params.resistance(temp_fn(time)) if temp_fn is not None else motor.r
        cur, om = float(y[0]), float(y[1])
        di = (u_fn(time) - res * cur - motor.k * om) / motor.l
        dw = (motor.k * cur - motor.b * om - c_load * y[1] * abs(y[1])) / motor.j
        if not with_thermal:
            return [di, dw]
        if constant_g:
            loss = (y[2] - tamb_fn(time)) / r_th
        else:
            loss = params.conductance(y[1]) * (y[2] - tamb_fn(time))
        dt = (res * y[0] * y[0] + params.k_w * y[1] * y[1] - loss) / c_th
        return [di, dw, dt]

    return integrate_piecewise(rhs, t, y0, breakpoints, rtol=rtol, atol=atol)


def _winding_fixed_point(params: TwinParams, u: float, tamb: float) -> float:
    """Steady winding temperature T = T_amb + (R(T)*i_ss^2 + k_w*w_ss^2)/G(w_ss) (degC), with
    i_ss and w_ss taken at R(T).

    Fixed-point iteration starting at T_amb (at most 200 steps, stop when the change is
    < 1e-10 K). With ``alpha_r = 0`` i_ss and w_ss do not depend on T and one pass is exact.

    Raises:
        RuntimeError: if the iteration has not converged to 1e-9 K after the loop.
    """
    temp = tamb
    for _ in range(200):
        i, w = steady_state(params, u, temp)
        new = tamb + (params.resistance(temp) * i * i + params.k_w * w * w) / params.conductance(w)
        done = abs(new - temp) < 1e-10 or params.alpha_r == 0.0
        temp = new
        if done:
            break
    i, w = steady_state(params, u, temp)
    check = tamb + (params.resistance(temp) * i * i + params.k_w * w * w) / params.conductance(w)
    if not abs(check - temp) < 1e-9:
        raise RuntimeError(
            f"winding steady state did not converge (|T_new - T| = {abs(check - temp):.2e} K)"
        )
    return temp


def predict_electromechanical(
    params: TwinParams,
    t: ArrayLike,
    u: TimeInput,
    *,
    temperature: TimeInput | None = None,
    breakpoints: Sequence[float] = (),
    rtol: float = 1e-8,
    atol: float = 1e-9,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predicted (current (A), speed (rad/s)) only, starting in steady state at t[0].

    Same as ``predict`` without the thermal state (cheaper, used by the fit). With
    ``alpha_r > 0`` the resistance is R(T(t)) with the winding temperature ``temperature``
    (degC; the fit passes the MEASURED one, same forms as ``u``); the start is the steady state
    at R(T(t0)).

    Raises:
        ValueError: if ``params.alpha_r > 0`` and ``temperature`` is None.
    """
    if params.alpha_r > 0 and temperature is None:
        raise ValueError("temperature is required when alpha_r > 0 (R depends on T)")
    t_arr = validate_time(t)
    temp_fn = (
        as_time_function("temperature", temperature, t_arr)
        if (params.alpha_r > 0 and temperature is not None)
        else None
    )
    states = _simulate(
        params,
        t_arr,
        as_time_function("u", u, t_arr),
        lambda _: 0.0,
        temp_fn,
        breakpoints,
        None,
        False,
        rtol,
        atol,
    )
    return states[:, 0], states[:, 1]


def predict(
    params: TwinParams,
    t: ArrayLike,
    u: TimeInput,
    t_amb: TimeInput,
    *,
    breakpoints: Sequence[float] = (),
    temp0: float | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-9,
) -> TwinPrediction:
    """Predict current, speed and temperature (simulation logicielle).

    State ``[i, w, T]``; the load is ``c_L*w*|w|`` and the heat is ``R(T)*i_hat^2 + k_w*w^2`` with
    the predicted current and speed and the twin's own temperature state. The state starts in
    steady state at ``t[0]`` unless ``temp0`` is given (it then only sets T; i and w are in steady
    state at R(T0)). The default T0 is the fixed point
    ``T0 = T_amb + (R(T0)*i_ss^2 + k_w*w_ss^2)/G(w_ss)``, solved by iteration
    (``_winding_fixed_point``).

    Args:
        params: twin parameters.
        t: strictly increasing, finite instants (s), at least 2 points.
        u: supply voltage U (V): scalar, callable of t, or array sampled at ``t``
            (interpolated by PCHIP, see ``as_time_function``).
        t_amb: ambient temperature T_amb (degC), same forms as ``u``.
        breakpoints: instants (s) where a callable input jumps (solver restarts there).
        temp0: initial winding temperature (degC); default the fixed point above.
        rtol: relative tolerance of the solver.
        atol: absolute tolerance of the solver.
    """
    t_arr = validate_time(t)
    if temp0 is not None:
        validate_finite("temp0", temp0)
    states = _simulate(
        params,
        t_arr,
        as_time_function("u", u, t_arr),
        as_time_function("t_amb", t_amb, t_arr),
        None,
        breakpoints,
        temp0,
        True,
        rtol,
        atol,
    )
    return TwinPrediction(
        t=t_arr, current=states[:, 0], speed=states[:, 1], temperature=states[:, 2]
    )


def predict_temperature(
    params: TwinParams,
    t: ArrayLike,
    current: ArrayLike,
    t_amb: TimeInput,
    *,
    speed: TimeInput | None = None,
    temp0: float | None = None,
) -> NDArray[np.float64]:
    """Thermal model driven by a GIVEN current (heat R(T)*i^2 + k_w*w^2, cooling G(w)).

    ``C_th dT/dt = R(T)*i^2 + k_w*w^2 - G(w)*(T - T_amb)``.

    Used with the measured current for the r_T* residual. No ODE solver is used (a noisy measured
    current makes LSODA 20x slower for no gain); T is the model's own state. The speed ``w`` that
    drives G(w) is an input: pass the twin's PREDICTED speed (a speed-sensor fault then stays out
    of r_T*).

    With ``alpha_r = 0``, ``cooling = 0`` and ``k_w = 0`` (R, G constant, no speed term) the exact
    solution is used: the
    forcing ``f = T_amb + R_th*R*i^2`` (degC) is piecewise linear between the samples, and on an
    interval of length h with slope s = (f1 - f0)/h::

        T(t0 + h) = f1 - tau*s + (T0 - f0 + tau*s) * exp(-h/tau),     tau = R_th*C_th

    (tau: time constant (s); T0: temperature at the start of the interval (degC)).

    Otherwise the ODE stays linear in T with time-varying coefficients::

        dT/dt = -a(t)*T + g(t),   a = (G(w) - R20*alpha_r*i^2)/C_th      (1/s),
        g = (G(w)*T_amb + R20*(1 - 20*alpha_r)*i^2 + k_w*w^2)/C_th       (K/s)

    On each interval i^2, T_amb and G(w) are taken from their endpoint values; a and g are frozen
    at their MIDPOINT (mean of the two endpoints) and the interval is advanced by the exact
    exponential ``T1 = T_eq + (T0 - T_eq)*exp(-a_m*h)``, ``T_eq = g_m/a_m``. This is second-order
    accurate in h (local error O(h^3)); with h = 1 s << tau ~ 1200 s the gap to a tight
    ``solve_ivp`` is of the order of 1e-3 degC (see the tests). The default T0 is g/a at t[0].
    Stability needs ``a > 0`` (thermal runaway otherwise).

    Args:
        params: twin parameters (R20 = motor.r, alpha_r, C_th, R_th0, cooling... are used).
        t: strictly increasing, finite instants (s), at least 2 points.
        current: current i (A) sampled at ``t``.
        t_amb: ambient temperature (degC): scalar, callable or array sampled at ``t``.
        speed: speed w (rad/s): scalar, callable or array sampled at ``t``; required when
            ``params.cooling > 0`` or ``params.k_w > 0``, ignored otherwise.
        temp0: initial temperature (degC); default the steady value g/a at t[0].

    Returns:
        Temperature T (degC) at ``t``.

    Raises:
        ValueError: if (``cooling > 0`` or ``k_w > 0``) and ``speed`` is None, or if ``a <= 0``
            at a sample (no thermal steady state).
    """
    t_arr = validate_time(t)
    cur = np.array(current, dtype=float)
    if cur.shape != t_arr.shape:
        raise ValueError(f"current must have the same length as t ({t_arr.size}), got {cur.shape}")
    validate_finite("current", cur)
    needs_speed = params.cooling > 0 or params.k_w > 0
    if needs_speed and speed is None:
        raise ValueError("speed is required when cooling > 0 or k_w > 0 (G and P_w depend on it)")
    tamb = _sample_at("t_amb", t_amb, t_arr)
    r20, alpha, r_th = params.motor.r, params.alpha_r, params.thermal.r_th
    c_th, tau = params.thermal.c_th, params.thermal.tau
    h = np.diff(t_arr)
    out = np.empty(t_arr.size)

    if alpha == 0.0 and not needs_speed:
        forcing = tamb + r_th * r20 * cur**2
        start = float(forcing[0]) if temp0 is None else float(temp0)
        validate_finite("temp0", start)
        out[0] = temp = start
        decay = np.exp(-h / tau)
        slope = np.diff(forcing) / h
        for k in range(t_arr.size - 1):
            temp = forcing[k + 1] - tau * slope[k] + (temp - forcing[k] + tau * slope[k]) * decay[k]
            out[k + 1] = temp
        return out

    i2 = cur**2
    conductance = np.full(t_arr.size, 1.0 / r_th)
    wloss = np.zeros(t_arr.size)
    if needs_speed:
        w = _sample_at("speed", speed, t_arr)  # type: ignore[arg-type]
        if params.cooling > 0:
            conductance = (
                1.0 + params.cooling * (np.abs(w) / params.omega_ref) ** params.cooling_exponent
            ) / r_th
        wloss = params.k_w * w**2
    a_s = (conductance - r20 * alpha * i2) / c_th  # 1/s
    if np.any(a_s <= 0.0):
        raise ValueError(
            f"G(w) - R20*alpha_r*i^2 <= 0 at a sample (min {float(a_s.min() * c_th):.3e} W/K): "
            "no thermal steady state"
        )
    g_s = (conductance * tamb + r20 * (1.0 - 20.0 * alpha) * i2 + wloss) / c_th  # K/s
    a_m = 0.5 * (a_s[:-1] + a_s[1:])
    g_m = 0.5 * (g_s[:-1] + g_s[1:])
    # Same exact exponential written as T1 = T0 + (g - a*T0)*h*phi(a*h), phi(x) = (1 - e^-x)/x,
    # with phi computed by expm1: no cancellation of large T_eq = g/a terms when a*h is small
    # (phi -> 1, i.e. T1 -> T0 + g*h, as a -> 0).
    x = a_m * h
    small = x < 1e-8
    phi = np.where(small, 1.0 - 0.5 * x, -np.expm1(-x) / np.where(small, 1.0, x))
    step = h * phi
    start = float(g_s[0] / a_s[0]) if temp0 is None else float(temp0)
    validate_finite("temp0", start)
    out[0] = temp = start
    for k in range(t_arr.size - 1):
        temp = temp + (g_m[k] - a_m[k] * temp) * step[k]
        out[k + 1] = temp
    return out


def predict_1x_velocity(params: TwinParams, speed: ArrayLike) -> NDArray[np.float64]:
    """1x vibration velocity amplitude (mm/s, peak) at shaft speed ``speed`` (rad/s).

    ``v = 1e3 * W * X(W)`` with ``W = |speed|`` the excitation frequency (rad/s) and ``X`` the
    steady-state displacement amplitude of the 1-DOF rotor (m, peak).
    """
    w = np.asarray(speed, dtype=float)
    validate_finite("speed", w)
    flat = [
        1e3 * abs(x) * steady_state_amplitude(params.rotor, abs(x) / (2.0 * np.pi))
        for x in w.ravel()
    ]
    return np.asarray(flat, dtype=np.float64).reshape(w.shape)
