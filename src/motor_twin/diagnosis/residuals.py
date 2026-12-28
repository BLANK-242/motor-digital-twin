"""Residuals of a slow run and their healthy calibration (spec §7.0 D3-D4, §7.6).

Residuals (units in brackets), from a ``SlowRun`` (measured minus predicted):

* ``r_i`` = i_mes − î (A) and ``r_w`` = ω_mes − ω̂ (rad/s);
* ``r_T_A``, ``r_T_B`` = T_k,mes − T̂(î) (°C), thermal model driven by the PREDICTED current;
* ``r_Ts_A``, ``r_Ts_B`` = T_k,mes − T̂(i_mes) (°C), driven by the MEASURED current (r_T*);
* ``r_T_mean``, ``r_Ts_mean``: the averages of the two probes' residuals (°C);
* ``d_AB`` = T_A − T_B (°C), the pair difference (no twin involved).

A ``Calibration`` holds, per machine, the mean μ and standard deviation σ of each residual over
its healthy calibration runs (``ResidualStats``), the quality baselines (step 1) and the
acceptance of the probe pair at commissioning (step 2): |μ_AB| ≤ U_AB, U_AB being the expanded
uncertainty of ``temperature_budget(60.0, "A")`` (illustrative inputs).

σ of a residual (decision of 2026-12-21, agreed by two reviewers; default ``method`` =
"random_effects"). A healthy residual varies within a run and, because the twin is not perfect
at every operating point, from run to run (a run-level offset). With n calibration runs::

    μ   = mean of the n run means (equal weight per run)
    σ²  = σ_w² + (n − 1)·s_m² / χ²_{0.05, n−1}

σ_w² is the within-run variance (mean of the runs' variances, ddof = 1), s_m² the variance of the
n run means (ddof = 1) and χ²_{0.05, n−1} the 5 % quantile of the chi-square law with n − 1
degrees of freedom: the second term is the one-sided 95 % UPPER bound of the run-mean variance,
because six runs estimate the between-run spread poorly (on one machine they happened to agree
and every later healthy run looked abnormal). The usual correction −σ_w²/m_eff (m_eff: effective
number of independent samples per run) is left out on purpose: it is small for these strongly
autocorrelated residuals and leaving it out makes σ slightly larger (conservative). n ≥ 3 is
required: with n = 2 the factor (n − 1)/χ²_{0.05, 1} is 254 and σ means nothing (19.5 at
n = 3, 4.4 at n = 6). ``method="pooled"`` keeps the former estimate (mean and standard
deviation of all the samples pooled), for comparison and for tests that are not about σ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from motor_twin.acquisition.sensors import temperature_budget
from motor_twin.diagnosis.detector import ResidualStats
from motor_twin.diagnosis.quality import QualityBaseline
from motor_twin.diagnosis.runs import SlowRun

__all__ = [
    "CONFIDENCE",
    "RESIDUAL_NAMES",
    "RESIDUAL_UNITS",
    "SIGMA_METHODS",
    "Calibration",
    "run_level_stats",
    "slow_residuals",
]

RESIDUAL_NAMES = (
    "r_i",
    "r_w",
    "r_T_A",
    "r_T_B",
    "r_Ts_A",
    "r_Ts_B",
    "r_T_mean",
    "r_Ts_mean",
    "d_AB",
)
CONFIDENCE = 0.95  # one-sided confidence of the run-mean variance bound (random effects)
SIGMA_METHODS = ("random_effects", "pooled")
RESIDUAL_UNITS: Mapping[str, str] = {
    "r_i": "A",
    "r_w": "rad/s",
    "r_T_A": "°C",
    "r_T_B": "°C",
    "r_Ts_A": "°C",
    "r_Ts_B": "°C",
    "r_T_mean": "°C",
    "r_Ts_mean": "°C",
    "d_AB": "°C",
}


def slow_residuals(run: SlowRun) -> dict[str, NDArray[np.float64]]:
    """The residuals of ``run`` (names and units above), each on the run's time grid."""
    m, p = run.measured, run.predicted
    r_t_a = m["temp_a"] - p["temperature"]
    r_t_b = m["temp_b"] - p["temperature"]
    r_ts_a = m["temp_a"] - p["temp_a_star"]
    r_ts_b = m["temp_b"] - p["temp_b_star"]
    return {
        "r_i": m["current"] - p["current"],
        "r_w": m["speed"] - p["speed"],
        "r_T_A": r_t_a,
        "r_T_B": r_t_b,
        "r_Ts_A": r_ts_a,
        "r_Ts_B": r_ts_b,
        "r_T_mean": 0.5 * (r_t_a + r_t_b),
        "r_Ts_mean": 0.5 * (r_ts_a + r_ts_b),
        "d_AB": m["temp_a"] - m["temp_b"],
    }


def run_level_stats(per_run: Sequence[NDArray[np.float64]]) -> ResidualStats:
    """μ and σ of a residual from its healthy runs, with the run-to-run spread (module docstring).

    ``per_run``: the residual of each healthy run (its unit), at least 3 runs of at least 2
    samples. σ² = σ_w² + (n − 1)·s_m²/χ²_{0.05, n−1}.
    """
    n = len(per_run)
    if n < 3:
        raise ValueError(
            "the random-effects sigma needs at least 3 healthy runs (n = 2: factor 254)"
        )
    if any(np.asarray(r).size < 2 for r in per_run):
        raise ValueError("each healthy run needs at least 2 samples")
    means = np.array([float(np.mean(r)) for r in per_run])
    within = float(np.mean([np.var(r, ddof=1) for r in per_run]))
    spread = float(np.var(means, ddof=1))
    upper = (n - 1) * spread / float(chi2.ppf(1.0 - CONFIDENCE, n - 1))
    return ResidualStats(float(np.mean(means)), float(np.sqrt(within + upper)))


@dataclass(frozen=True)
class Calibration:
    """Healthy statistics of one machine (estimated on its calibration runs only).

    Attributes:
        stats: ``ResidualStats`` (μ, σ) per residual name, pooled over the calibration runs.
        quality: noise baselines of the quality checks (step 1).
        u_ab: expanded uncertainty U_AB of the probe pair at commissioning (°C).
        pair_accepted: |μ_AB| ≤ U_AB at commissioning.
        n_runs, duration_s: number and total duration of the calibration runs.
        sigma_method: "random_effects" (default) or "pooled", see the module docstring.
    """

    stats: Mapping[str, ResidualStats]
    quality: QualityBaseline
    u_ab: float
    pair_accepted: bool
    n_runs: int
    duration_s: float
    sigma_method: str = "random_effects"

    @property
    def mu_ab(self) -> float:
        """Mean μ_AB of T_A − T_B on healthy data (°C)."""
        return self.stats["d_AB"].mu

    @property
    def sigma_ab(self) -> float:
        """Standard deviation σ_AB of T_A − T_B on healthy data (°C)."""
        return self.stats["d_AB"].sigma

    @classmethod
    def fit(
        cls, runs: Sequence[SlowRun], u_ab: float | None = None, method: str = "random_effects"
    ) -> Calibration:
        """Healthy statistics of the residuals (``ValueError`` if a run is faulty, none is given,
        or ``method`` is "random_effects" with fewer than 3 runs). ``method``: "random_effects"
        (default) or "pooled" (module docstring)."""
        if method not in SIGMA_METHODS:
            raise ValueError(f"method must be one of {SIGMA_METHODS}, got {method!r}")
        if not runs:
            raise ValueError("need at least one healthy calibration run")
        if any(run.truth.kind != "none" for run in runs):
            raise ValueError("the calibration runs must be healthy")
        per_run: dict[str, list[NDArray[np.float64]]] = {name: [] for name in RESIDUAL_NAMES}
        for run in runs:
            for name, values in slow_residuals(run).items():
                per_run[name].append(values)
        if method == "pooled":
            stats = {name: ResidualStats.fit(np.concatenate(v)) for name, v in per_run.items()}
        else:
            stats = {name: run_level_stats(v) for name, v in per_run.items()}
        bound = temperature_budget(60.0, "A").pair_expanded_u if u_ab is None else u_ab
        return cls(
            stats=stats,
            quality=QualityBaseline.fit(runs),
            u_ab=bound,
            pair_accepted=abs(stats["d_AB"].mu) <= bound,
            n_runs=len(runs),
            duration_s=float(sum(run.t[-1] - run.t[0] + 1.0 for run in runs)),
            sigma_method=method,
        )

    def z(self, run: SlowRun) -> dict[str, NDArray[np.float64]]:
        """Normalised residuals (r − μ)/σ (dimensionless) of ``run``."""
        return {name: self.stats[name].z(r) for name, r in slow_residuals(run).items()}
