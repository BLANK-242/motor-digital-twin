"""Parameter fitting of the twin on healthy data (software simulation).

Recalage du jumeau par moindres carres sur essais sains (spec §7.0 D1).

Sequential least squares (``scipy.optimize.least_squares``, bounded, parameters as log ratios
to the nominal value so that their scales do not matter):

(a) electromechanical part: R20, K, b, c_L (and J if the run has transients) from the
    normalised current and speed residuals of ``twin.predict_electromechanical``, which uses
    R(T) = R20*(1 + alpha_r*(T - 20)) with the MEASURED winding temperature (the fitted
    ``motor.r`` is R20, the resistance at 20 degC; alpha_r is kept from ``nominal``)::

        r_i = (i_mes - i_hat) / s_i,     r_w = (w_mes - w_hat) / s_w

    with ``s_i`` and ``s_w`` the RMS of the measured channels (A, rad/s), so both channels
    weigh the same. L stays at its nominal value: ``tau_e = L/R`` is in milliseconds and the
    data are sampled at about 1 Hz, so L is NOT identifiable from them.
(b) thermal part: the thermal resistance at the reference speed R_th_ref = R_th(w_ref), C_th, the
    speed-cooling coefficient c, the lumped speed-dependent loss k_w (P_w = k_w*w^2, iron +
    friction) and the initial temperature T0 from the temperature residual
    ``r_T* = T_mes - T_hat(i_mes)`` of ``twin.predict_temperature`` driven by the MEASURED
    current and the PREDICTED speed of the stage-(a) twin (as in operation), with R20 from
    stage (a) and R(T) on its own predicted T (T in degC). The twin stores R_th0 (standstill)
    = R_th_ref*(1 + c); the exponent n of G(w) is not fitted (kept from ``nominal``).
    c and k_w are nearly collinear (copper loss ~ w^4 under the fan load, k_w*w^2 ~ w^2, G(w) ~
    w^0.8), so the stage follows a FROZEN rule (decision of 2026-12-21):

    (i) joint fit of [log R_th_ref ratio, log C_th ratio, c, k_w, T0 offset], c in [0, 2] starting
        at ``nominal.cooling``, k_w in [0, 0.02] W*s^2/rad^2 starting at the stage-(a) fitted b
        (the friction power b*w^2 is known from stage (a); iron losses are not). Variant "joint".
        It is FLAGGED if c or k_w ends at a bound (``active_mask != 0``) or if |corr(c, k_w)| >
        0.95, with the correlation taken from (J^T J)^-1.
    (i-b) if the joint fit's ONLY issue is k_w at its lower bound 0 (a physical estimate, "no
        speed loss", not a failure) with c interior: refit [R_th_ref, C_th, c, T0] with
        k_w = 0. Variant "joint_no_loss", kept if it converges with c interior and a
        well-conditioned Jacobian; otherwise (ii).
    (ii) if flagged: c = ``nominal.cooling`` fixed, refit [R_th_ref, C_th, k_w, T0]. Variant
        "c_fixed". It is flagged if it does not converge or k_w ends at its UPPER bound.
    (iii) if still flagged: c = ``nominal.cooling``, k_w = 0, fit [R_th_ref, C_th, T0]. Variant
        "c_fixed_no_loss".

    Refined after a code review (2026-12-21; it changes none of the
    12 machines' fits): "flagged" in (i) means not converged (``least_squares`` status
    <= 0), c within 0.1 % of its box width from either bound, k_w within 0.1 % of its UPPER
    bound (search limit), |corr(c, k_w)| > 0.95, or a column-normalised Jacobian with a
    condition number above 1e8. ``active_mask`` alone fires only within ~1e-12 of a bound,
    hence the explicit tolerance. A last variant that does not converge is kept with
    ``thermal_converged = False`` and a RuntimeWarning. Assumption to state with the results:
    the simulated plant's cooling coefficient equals the twin's nominal one (0.3), so a
    fallback to c = nominal uses the true value; an exploratory robustness evaluation draws it.

    The standard errors (``cooling_se``, ``k_w_se``) come from (J^T J)^-1 times the residual
    variance, and are None when the parameter is not fitted or sits at a bound.

Both stages use the sampled data as the twin's inputs (U and T_amb interpolated by PCHIP between
the samples, see ``twin.as_time_function``).
Only the structure of the model is fitted: effects the twin does not model (spec §7.0 D1)
are absorbed in the fitted values, which is the purpose of a residual-based twin.

Unbalance: ``fit_unbalance`` finds m_u*e from 1x vibration amplitudes at several speeds.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter1d
from scipy.optimize import OptimizeResult, least_squares

from ._integrate import validate_finite, validate_time
from .twin import (
    TwinParams,
    as_time_function,
    predict,
    predict_electromechanical,
    predict_temperature,
)
from .vibration import RotorParams, steady_state_amplitude

__all__ = ["FitResult", "fit_twin", "fit_unbalance"]

_LOG_BOUND = float(np.log(5.0))  # each parameter stays within [nominal/5, 5*nominal]
_DIFF_STEP = 1e-3  # relative step of the finite-difference Jacobian (log scale)
_SIM_RTOL = 1e-7  # LSODA at 1e-9 is 40x slower (7 s per run vs 0.2 s) for no gain here
_TEMP_SMOOTH_S = 60.0  # s, moving-average window of the temperature that feeds R(T) in stage (a)
_COOLING_MAX = 2.0  # upper bound of the fitted cooling coefficient c (-)
_KW_UNIT = 1.0e-3  # W*s^2/rad^2: k_w is fitted in these units (so the relative step is sensible)
_KW_MAX = 20.0  # in _KW_UNIT, i.e. k_w <= 0.02 W*s^2/rad^2
_CORR_MAX = 0.95  # |corr(c, k_w)| above this flags the joint fit
_BOUND_TOL = 1e-3  # within 0.1 % of its box width from a bound counts as at it
_COND_MIN = 1e-8  # 1/condition number of the column-normalised Jacobian
_THERMAL_MAX_NFEV = 80  # least-squares evaluations allowed per thermal fit
_TRANSIENT_FRACTION = 0.01  # the run "has transients" if speed varies by > 1 % of its mean


@dataclass(frozen=True)
class _ThermalFit:
    """One stage-(b) least-squares solution: parameter names, solver result, twin, T0 (degC)."""

    names: list[str]
    sol: OptimizeResult
    params: TwinParams
    t0: float
    low: list[float]  # bounds of each fitted parameter, in ``names`` order
    high: list[float]

    @property
    def converged(self) -> bool:
        """The solver reported convergence (``least_squares`` status > 0)."""
        return bool(self.sol.success)

    def _near(self, name: str, side: int) -> bool:
        """``name`` ended at its lower (side -1) or upper (side +1) bound, or within
        _BOUND_TOL of its box width from it (``active_mask`` fires only within ~1e-12)."""
        k = self.names.index(name)
        if int(self.sol.active_mask[k]) == side:
            return True
        lo, hi = self.low[k], self.high[k]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return False
        tol = _BOUND_TOL * (hi - lo)
        x = float(self.sol.x[k])
        return (x - lo <= tol) if side < 0 else (hi - x <= tol)

    def at_lower(self, name: str) -> bool:
        return self._near(name, -1)

    def at_upper(self, name: str) -> bool:
        return self._near(name, +1)

    def at_bound(self, name: str) -> bool:
        """At (or within _BOUND_TOL of) either bound."""
        return self.at_lower(name) or self.at_upper(name)

    def _cov(self) -> NDArray[np.float64] | None:
        """(J^T J)^-1 times the residual variance; None if the column-normalised Jacobian is
        ill-conditioned (condition number > 1/_COND_MIN). The residuals are autocorrelated, so
        the standard errors derived from it are optimistic (indicative only)."""
        jac = np.asarray(self.sol.jac, dtype=float)
        norms = np.linalg.norm(jac, axis=0)
        if np.any(norms == 0.0):
            return None
        sv = np.linalg.svd(jac / norms, compute_uv=False)
        if sv[-1] < _COND_MIN * sv[0]:  # condition number above 1/_COND_MIN
            return None
        dof = max(self.sol.fun.size - len(self.names), 1)
        return np.linalg.inv(jac.T @ jac) * float(np.sum(self.sol.fun**2)) / dof

    def se(self, name: str) -> float | None:
        """Approximate standard error of ``name`` (None at a bound or if J^T J is singular)."""
        cov = self._cov()
        if cov is None or name not in self.names or self.at_bound(name):
            return None
        return float(np.sqrt(max(cov[self.names.index(name), self.names.index(name)], 0.0)))

    def corr_c_kw(self) -> float | None:
        """Correlation of the estimates of c and k_w (None if singular)."""
        cov = self._cov()
        if cov is None:
            return None
        i, j = self.names.index("c"), self.names.index("kw")
        denom = float(np.sqrt(cov[i, i] * cov[j, j]))
        return float(cov[i, j] / denom) if denom > 0 else None

    def kw_zero_only(self) -> bool:
        """Joint fit whose ONLY issue is k_w at its lower bound 0 (a physical estimate: no
        speed loss): every other check of ``flagged_joint`` passes (convergence, c interior,
        correlation, conditioning). Rule (i-b) then refits with k_w = 0 and c free."""
        return self.at_lower("kw") and not self.flagged_joint()

    def c_usable(self) -> bool:
        """Converged, c off both bounds, well-conditioned (for the "joint_no_loss" refit)."""
        return self.converged and not self.at_bound("c") and self._cov() is not None

    def flagged_kw(self) -> bool:
        """Not converged, or k_w at (or within _BOUND_TOL of) its UPPER bound (search limit);
        k_w at 0 is a physical estimate and is not flagged."""
        return not self.converged or self.at_upper("kw")

    def flagged_joint(self) -> bool:
        """Not converged, c at either bound, k_w at its upper bound, |corr(c, k_w)| > 0.95,
        or an ill-conditioned Jacobian (no covariance)."""
        corr = self.corr_c_kw()
        return (
            not self.converged
            or self.at_bound("c")
            or self.at_upper("kw")
            or corr is None
            or abs(corr) > _CORR_MAX
        )


@dataclass(frozen=True)
class FitResult:
    """Result of ``fit_twin``.

    Attributes:
        params: fitted twin.
        rms: residual RMS on the fitting run: ``current`` (A), ``speed`` (rad/s),
            ``temperature`` (degC, r_T* with measured current) and ``temperature_pred``
            (degC, r_T with the predicted current).
        cooling_se: approximate standard error of the fitted cooling coefficient c (-), from
            (J^T J)^-1 * residual variance of stage (b); None unless c was fitted ("joint" or
            "joint_no_loss") and is not at a bound. Indicative only: the residuals are
            autocorrelated, so this standard error is optimistic.
        thermal_variant: "joint" (c and k_w fitted), "joint_no_loss" (c fitted, k_w = 0),
            "c_fixed" (c = nominal, k_w fitted) or "c_fixed_no_loss" (c = nominal, k_w = 0), see
            the module docstring.
        thermal_converged: whether the chosen thermal fit converged (a RuntimeWarning is raised
            when it did not).
        k_w_se: approximate standard error of k_w (W*s^2/rad^2); None when k_w was not fitted or
            is at a bound.
        corr_c_kw: correlation of the estimates of c and k_w ("joint" only, else None).
        cost: cost of stage (a) (normalised residuals) plus cost of stage (b) (degC^2),
            each ``0.5*sum(r^2)``.
    """

    params: TwinParams
    rms: dict[str, float]
    cost: float
    cooling_se: float | None = None
    thermal_variant: str = "joint"
    k_w_se: float | None = None
    corr_c_kw: float | None = None
    thermal_converged: bool = True


def _channel(name: str, values: ArrayLike, n: int) -> NDArray[np.float64]:
    arr = np.array(values, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be 1-D with {n} samples, got shape {arr.shape}")
    validate_finite(name, arr)
    return arr


def _rms(x: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(x**2)))


def fit_twin(
    t: ArrayLike,
    voltage: ArrayLike,
    current: ArrayLike,
    speed: ArrayLike,
    temperature: ArrayLike,
    t_amb: ArrayLike,
    nominal: TwinParams,
    *,
    fit_inertia: bool | None = None,
) -> FitResult:
    """Fit the twin on one healthy run (recalage), sequentially: electromechanics, then thermal.

    Args:
        t: sample instants (s), strictly increasing.
        voltage: supply voltage U (V) at ``t``.
        current: measured current (A) at ``t``.
        speed: measured speed (rad/s) at ``t``.
        temperature: measured winding temperature (degC) at ``t``.
        t_amb: measured ambient temperature (degC) at ``t``.
        nominal: starting point and source of the parameters that are not fitted (L, rotor).
            ``motor.b`` must be > 0 (log-ratio parametrisation), as must ``c_load``.
        fit_inertia: fit J too. Default (None): only if the speed varies by more than 1 % of
            its mean (a run with transients); J is weakly identified at 1 Hz sampling.

    Returns:
        ``FitResult`` with the fitted parameters and the residual RMS on this run.
    """
    t_arr = validate_time(t)
    n = t_arr.size
    u = _channel("voltage", voltage, n)
    i_mes = _channel("current", current, n)
    w_mes = _channel("speed", speed, n)
    temp_mes = _channel("temperature", temperature, n)
    tamb = _channel("t_amb", t_amb, n)
    if nominal.motor.b <= 0 or nominal.c_load <= 0:
        raise ValueError("nominal motor.b and c_load must be > 0 to be fitted")
    if fit_inertia is None:
        fit_inertia = float(np.ptp(w_mes)) > _TRANSIENT_FRACTION * float(np.mean(np.abs(w_mes)))

    # --- stage (a): R20, K, b, c_L (+ J) -------------------------------------------------
    # R(T) is driven by the measured winding temperature. Feeding it sample by sample (sensor noise,
    # a kink of the interpolant at each of the 7200 samples) slows LSODA ~50x (9 s per run instead
    # of 0.2 s). T is therefore smoothed by a 60 s moving average and re-sampled every 60 s (PCHIP
    # between these knots): the winding (tau ~ 1200 s) has no content at that scale, and a run
    # then costs 0.35 s.
    width = max(1, round(_TEMP_SMOOTH_S / float(np.median(np.diff(t_arr)))))
    smooth = uniform_filter1d(temp_mes, size=width, mode="nearest")
    knots = np.unique(np.r_[np.arange(0, n, width), n - 1])
    temp_smooth = as_time_function("temperature", smooth[knots], t_arr[knots])
    s_i, s_w = max(_rms(i_mes), 1e-12), max(_rms(w_mes), 1e-12)

    def build_a(x: NDArray[np.float64]) -> TwinParams:
        f = np.exp(x)
        m = nominal.motor
        motor = replace(
            m,
            r=m.r * f[0],
            k=m.k * f[1],
            b=m.b * f[2],
            j=m.j * f[4] if fit_inertia else m.j,
        )
        return replace(nominal, motor=motor, c_load=nominal.c_load * f[3])

    def resid_a(x: NDArray[np.float64]) -> NDArray[np.float64]:
        i_hat, w_hat = predict_electromechanical(
            build_a(x), t_arr, u, temperature=temp_smooth, rtol=_SIM_RTOL
        )
        return np.concatenate(((i_mes - i_hat) / s_i, (w_mes - w_hat) / s_w))

    sol_a = least_squares(
        resid_a,
        np.zeros(5 if fit_inertia else 4),
        bounds=(-_LOG_BOUND, _LOG_BOUND),
        diff_step=_DIFF_STEP,
        x_scale="jac",
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
        max_nfev=80,
    )
    fitted_a = build_a(sol_a.x)

    # --- stage (b): thermal part, with the FROZEN fallback rule of the module docstring ----------
    # Speed driving G(w) and P_w: the twin's PREDICTED speed (stage-(a) twin), not the measured one.
    _, w_pred = predict_electromechanical(fitted_a, t_arr, u, temperature=temp_smooth)
    th = nominal.thermal
    r_ref_nominal = th.r_th / (1.0 + nominal.cooling)  # R_th at w_ref
    kw_start = min(max(fitted_a.motor.b / _KW_UNIT, 0.0), _KW_MAX)  # friction power b*w^2 is known

    def run_b(fit_c: bool, fit_kw: bool) -> _ThermalFit:
        names = ["r", "cth"] + (["c"] if fit_c else []) + (["kw"] if fit_kw else []) + ["t0"]
        start = {
            "r": 0.0,
            "cth": 0.0,
            "c": min(nominal.cooling, _COOLING_MAX),
            "kw": kw_start,
            "t0": 0.0,
        }
        low = {"r": -_LOG_BOUND, "cth": -_LOG_BOUND, "c": 0.0, "kw": 0.0, "t0": -np.inf}
        high = {"r": _LOG_BOUND, "cth": _LOG_BOUND, "c": _COOLING_MAX, "kw": _KW_MAX, "t0": np.inf}

        def build(x: NDArray[np.float64]) -> TwinParams:
            v = dict(zip(names, (float(e) for e in x), strict=True))
            c = v.get("c", nominal.cooling)
            r_ref = r_ref_nominal * float(np.exp(v["r"]))
            thermal = replace(th, r_th=r_ref * (1.0 + c), c_th=th.c_th * float(np.exp(v["cth"])))
            return replace(fitted_a, thermal=thermal, cooling=c, k_w=v.get("kw", 0.0) * _KW_UNIT)

        def resid(x: NDArray[np.float64]) -> NDArray[np.float64]:
            t0_offset = float(x[names.index("t0")])
            pred = predict_temperature(
                build(x), t_arr, i_mes, tamb, speed=w_pred, temp0=float(temp_mes[0] + t0_offset)
            )
            return temp_mes - pred

        sol = least_squares(
            resid,
            [start[k] for k in names],
            bounds=([low[k] for k in names], [high[k] for k in names]),
            diff_step=_DIFF_STEP,
            x_scale="jac",
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=_THERMAL_MAX_NFEV,
        )
        t0 = float(temp_mes[0] + sol.x[names.index("t0")])
        return _ThermalFit(
            names, sol, build(sol.x), t0, [low[k] for k in names], [high[k] for k in names]
        )

    def fallback() -> tuple[_ThermalFit, str]:
        fixed = run_b(False, True)  # (ii) c = nominal, k_w fitted
        if fixed.flagged_kw():  # not converged or k_w at its upper bound
            return run_b(False, False), "c_fixed_no_loss"  # (iii) c = nominal, k_w = 0
        return fixed, "c_fixed"

    fit_b = run_b(True, True)  # (i) joint
    variant = "joint"
    if fit_b.kw_zero_only():  # (i-b) k_w = 0 is a physical estimate: keep c fitted
        no_loss = run_b(True, False)
        fit_b, variant = (no_loss, "joint_no_loss") if no_loss.c_usable() else fallback()
    elif fit_b.flagged_joint():
        fit_b, variant = fallback()
    sol_b, fitted, t0_fit = fit_b.sol, fit_b.params, fit_b.t0
    if not fit_b.converged:  # the last variant is kept, but never silently
        warnings.warn(
            f"thermal fit did not converge (variant {variant}, status {sol_b.status})",
            RuntimeWarning,
            stacklevel=2,
        )
    cooling_se = fit_b.se("c") if variant in ("joint", "joint_no_loss") else None
    k_w_se = fit_b.se("kw") if variant in ("joint", "c_fixed") else None
    if k_w_se is not None:
        k_w_se *= _KW_UNIT  # k_w was fitted in units of _KW_UNIT
    corr = fit_b.corr_c_kw() if variant == "joint" else None

    i_hat, w_hat = predict_electromechanical(fitted, t_arr, u, temperature=temp_smooth)
    pred = predict(fitted, t_arr, u, tamb, temp0=t0_fit)
    rms = {
        "current": _rms(i_mes - i_hat),
        "speed": _rms(w_mes - w_hat),
        "temperature": _rms(sol_b.fun),
        "temperature_pred": _rms(temp_mes - pred.temperature),
    }
    return FitResult(
        params=fitted,
        rms=rms,
        cost=float(sol_a.cost + sol_b.cost),
        cooling_se=cooling_se,
        thermal_variant=variant,
        k_w_se=k_w_se,
        corr_c_kw=corr,
        thermal_converged=fit_b.converged,
    )


def fit_unbalance(speeds: ArrayLike, a1x_velocity: ArrayLike, rotor: RotorParams) -> float:
    """Fit the unbalance m_u*e (kg*m) on 1x velocity amplitudes (mm/s, peak) at several speeds.

    The model ``A(w) = m_u*e * g(w)`` is linear in m_u*e, with ``g`` the 1x velocity of the
    rotor for a unit unbalance (``predict_1x_velocity``, m, c, k kept). The least-squares
    solution is therefore closed form: ``m_u*e = sum(g*A) / sum(g^2)``.

    Args:
        speeds: shaft speeds w (rad/s), at least 1 non-zero value.
        a1x_velocity: measured 1x velocity amplitudes (mm/s, peak), same length.
        rotor: rotor whose m, c, k are used; its own m_u, e are ignored.

    Returns:
        The fitted product m_u*e (kg*m).
    """
    w = np.array(speeds, dtype=float)
    a = np.array(a1x_velocity, dtype=float)
    if w.ndim != 1 or w.shape != a.shape or w.size == 0:
        raise ValueError("speeds and a1x_velocity must be 1-D arrays of the same length >= 1")
    validate_finite("speeds", w)
    validate_finite("a1x_velocity", a)
    unit = RotorParams(m=rotor.m, c=rotor.c, k=rotor.k, m_u=1.0, e=1.0)
    # Same formula as predict_1x_velocity, 1e3*W*X(W), for the unit unbalance.
    g = np.array([1e3 * abs(x) * steady_state_amplitude(unit, abs(x) / (2.0 * np.pi)) for x in w])
    denom = float(np.sum(g * g))
    if denom <= 0:
        raise ValueError("at least one speed must be non-zero")
    return float(np.sum(g * a) / denom)
