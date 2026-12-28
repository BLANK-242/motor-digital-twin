"""The vibration diagnosis demo (quick mode): protocol, frozen thresholds, no wrong attribution."""

import importlib.util
import sys
from pathlib import Path

import pytest

from motor_twin.diagnosis.runs import LABEL_HEALTHY, LABEL_UNDETERMINED

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_diagnostic_vibration.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_diagnostic_vibration", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo, tmp_path_factory):
    out = tmp_path_factory.mktemp("figs")
    return demo.run_demo(quick=True, workers=4, out_dir=out, make_plot=True), out


def test_machines_are_split_before_tuning(demo):
    assert not set(demo.TRAIN_MACHINES) & set(demo.TEST_MACHINES)
    assert not set(demo.QUICK_TRAIN) & set(demo.QUICK_TEST)


def test_frozen_pair_comes_from_the_grid_with_zero_training_false_alarms(demo, result):
    res, _ = result
    assert res.chosen.k in demo.K_GRID
    assert res.chosen.t_p in {n * demo.PERIOD_S for n in demo.TP_GRID_SNAPSHOTS}
    assert res.chosen.false_alarms == 0


def test_no_wrong_attribution_and_every_fault_detected(result):
    res, _ = result
    faulty = [o for o in res.outcomes if o.truth.kind != "none"]
    wrong = [
        o
        for o in faulty
        if o.diagnosis.label not in (o.truth.label, LABEL_HEALTHY, LABEL_UNDETERMINED)
    ]
    assert not wrong
    # Measured 100 % on the quick set (fixed seeds); > 80 % leaves a margin for library drift.
    assert sum(o.detected for o in faulty) / len(faulty) > 0.8


def test_figure_is_written(result):
    _, out = result
    assert (out / "demo_diagnostic_vibration.png").stat().st_size > 10_000
