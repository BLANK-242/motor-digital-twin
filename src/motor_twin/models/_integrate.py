"""Shared integration helpers for the physical models (software simulation).

Internal module: validation of the time grid and piecewise ``solve_ivp`` that
restarts the solver at known discontinuities (breakpoints, in s).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

Rhs = Callable[[float, NDArray[np.float64]], Sequence[float] | NDArray[np.float64]]


def validate_time(t: ArrayLike) -> NDArray[np.float64]:
    """Return ``t`` as a float array: 1-D, finite, >= 2 points, strictly increasing."""
    arr = np.asarray(t, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("t must be a 1-D array with at least 2 points")
    if not np.all(np.isfinite(arr)):
        raise ValueError("t must contain only finite values")
    if np.any(np.diff(arr) <= 0):
        raise ValueError("t must be strictly increasing")
    return arr


def validate_finite(name: str, values: ArrayLike) -> None:
    """Raise ValueError if ``values`` contains a non-finite number."""
    if not np.all(np.isfinite(np.asarray(values, dtype=float))):
        raise ValueError(f"{name} must be finite, got {values}")


def integrate_piecewise(
    rhs: Rhs,
    t: NDArray[np.float64],
    y0: Sequence[float],
    breakpoints: Sequence[float] = (),
    *,
    method: str = "LSODA",
    rtol: float,
    atol: float,
    max_step: float | None = None,
) -> NDArray[np.float64]:
    """Integrate ``y' = rhs(t, y)`` and return states at ``t``, shape (len(t), n).

    The solver is restarted at each breakpoint lying strictly inside
    ``(t[0], t[-1])`` with the end state of the previous piece, so jumps of the
    inputs are located exactly. ``rhs`` must be smooth between breakpoints.
    """
    bps = np.asarray(breakpoints, dtype=float)
    if not np.all(np.isfinite(bps)):
        raise ValueError("breakpoints must be finite")
    inner = np.unique(bps[(bps > t[0]) & (bps < t[-1])])
    edges = np.concatenate(([t[0]], inner, [t[-1]]))

    out = np.empty((t.size, len(y0)), dtype=np.float64)
    state = np.asarray(y0, dtype=float)
    step = np.inf if max_step is None else max_step

    for n, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mask = (t >= a) & (t <= b) if n == 0 else (t > a) & (t <= b)
        pts = t[mask]
        t_eval = pts if pts.size and pts[-1] == b else np.append(pts, b)
        sol = solve_ivp(
            rhs,
            (float(a), float(b)),
            state,
            t_eval=t_eval,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=step,
        )
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        out[mask] = sol.y[:, : pts.size].T
        state = sol.y[:, -1]
    return out
