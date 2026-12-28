"""Public entry points of the slow-channel diagnosis (used by the demo and the dashboard).

* ``build_calibrated_machine(seed)``: plant draw + fitted twin + healthy calibration, one
  picklable object (about 40 s: the fit takes about 30 s).
* ``simulate_slow_run(cm, spec, seed)``: one 1 h ``SlowRun`` of that machine (about 2 s); the
  spec comes from ``scenarios.fault_spec(kind, channel, size)`` or ``fault_catalogue()``.
* ``diagnose_slow(run, cm.calibration, detector, until=t)`` (``isolation.py``): diagnosis of a run
  truncated at t, with the 3-step trace in ``Diagnosis.evidence`` (keys "étape 1 (qualité)",
  "étape 2 (paire de sondes)", "étape 3 (signature)" and one "+", "−" or "0" per residual).
* ``residual_reports(prepare_slow_run(run, cm.calibration, until=t), detector)``
  (``isolation.py``): per residual, z series, first alarm time and direction.
* ``build_machine_dataset(seed, ...)``: all the prepared runs of one machine for the evaluation
  (called in worker processes by ``scripts/demo_diagnostic.py``).

All of it is software simulation with illustrative parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from motor_twin.diagnosis.isolation import PreparedRun, prepare_slow_run
from motor_twin.diagnosis.residuals import Calibration
from motor_twin.diagnosis.runs import SlowRun
from motor_twin.diagnosis.scenarios import (
    FaultSpec,
    Machine,
    fault_catalogue,
    generate_run,
    make_machine,
)

__all__ = [
    "CalibratedMachine",
    "MachineData",
    "build_calibrated_machine",
    "build_machine_dataset",
    "build_machine_dataset_from_args",
    "simulate_slow_run",
]

N_CALIBRATION = 6  # healthy 1 h calibration runs per machine


@dataclass(frozen=True)
class CalibratedMachine:
    """A simulated machine, its fitted twin and its healthy calibration (picklable)."""

    machine: Machine
    calibration: Calibration
    seed: int


def build_calibrated_machine(
    seed: int,
    name: str | None = None,
    n_calibration: int = N_CALIBRATION,
    cooling_range: tuple[float, float] | None = None,
) -> CalibratedMachine:
    """Draw the machine of ``seed``, fit its twin, and calibrate the residual statistics on
    ``n_calibration`` healthy runs (profiles and noise seeded from ``seed``)."""
    machine = make_machine(seed, name, cooling_range=cooling_range)
    rng = np.random.default_rng([seed, 1])
    runs = [generate_run(machine, rng) for _ in range(n_calibration)]
    return CalibratedMachine(machine, Calibration.fit(runs), seed)


def simulate_slow_run(
    cm: CalibratedMachine,
    spec: FaultSpec | None,
    seed: int,
    *,
    onset: float | None = None,
    extra: Sequence[FaultSpec] = (),
) -> SlowRun:
    """One 1 h run of the machine: healthy if ``spec`` is None, else the fault from ``onset`` s
    (uniform in [900, 2100] s, drawn from ``seed``, if not given)."""
    return generate_run(
        cm.machine, np.random.default_rng([cm.seed, 2, seed]), spec, onset=onset, extra=extra
    )


@dataclass(frozen=True)
class MachineData:
    """Prepared runs of one machine for the evaluation (picklable, built in a worker process).

    Attributes:
        cm: the calibrated machine.
        healthy: prepared healthy evaluation runs (never used for the calibration).
        faults: prepared fault runs.
    """

    cm: CalibratedMachine
    healthy: list[PreparedRun]
    faults: list[PreparedRun]


def build_machine_dataset(
    seed: int,
    n_calibration: int = N_CALIBRATION,
    n_healthy: int = 6,
    reps: int = 1,
    spec_step: int = 1,
    name: str | None = None,
    cooling_range: tuple[float, float] | None = None,
) -> MachineData:
    """Everything one machine contributes to the evaluation (about 1.5 s per run + 30 s fit).

    The twin is fitted and the calibration made on runs disjoint from the ``n_healthy`` healthy
    evaluation runs and from the fault runs: ``reps`` runs of every ``spec_step``-th entry of the
    fault catalogue (each rep with its own profile, noise and onset seed).
    """
    cm = build_calibrated_machine(seed, name, n_calibration, cooling_range)
    healthy = [
        prepare_slow_run(simulate_slow_run(cm, None, 10_000 + i), cm.calibration)
        for i in range(n_healthy)
    ]
    specs = fault_catalogue()[::spec_step]
    faults = [
        prepare_slow_run(simulate_slow_run(cm, spec, 20_000 + 1_000 * rep + idx), cm.calibration)
        for rep in range(reps)
        for idx, spec in enumerate(specs)
    ]
    return MachineData(cm, healthy, faults)


def build_machine_dataset_from_args(
    args: tuple[int, int, int, int, int, str, tuple[float, float] | None],
) -> MachineData:
    """``build_machine_dataset(*args)``, a picklable one-argument entry point for process pools
    (args: seed, n_calibration, n_healthy, reps, spec_step, name, cooling_range)."""
    return build_machine_dataset(*args)
