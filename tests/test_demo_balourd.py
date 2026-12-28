"""The unbalance demo detects the 1× line and matches the analytic steady state."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_balourd.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_balourd", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo):
    return demo.run_demo(make_figure=False)


def test_dominant_line_is_at_rotation_frequency(demo, result):
    assert abs(result.fault.f_peak - demo.FR) <= result.delta_f
    assert abs(result.healthy.f_peak - demo.FR) <= result.delta_f


def test_simulated_1x_line_matches_theory(result):
    # Bounds derived from the noise: at the 1x bin the noise is about 1.9 % (1 sigma) of the
    # healthy line and 0.2 % of the faulty one; 4 sigma keeps the test robust to the seed.
    assert result.fault.rel_error < 0.02
    assert result.healthy.rel_error < 0.08


def test_1x_line_scales_with_unbalance_mass(demo, result):
    ratio = result.fault.line_rms_sim / result.healthy.line_rms_sim
    assert ratio == pytest.approx(demo.M_U_FAULT / demo.M_U_HEALTHY, rel=0.08)


def test_figure_is_written(demo, tmp_path):
    out = demo.run_demo(make_figure=True, out_dir=tmp_path).figure
    assert out is not None and out.exists() and out.stat().st_size > 10_000
