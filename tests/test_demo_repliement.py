"""The aliasing demo shows the 950 Hz fold to 50 Hz, its removal by the filter, and fe = 40 Hz."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_repliement.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_repliement", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo):
    return demo.run_demo(make_figure=False)


def test_false_line_is_at_50_hz(result):
    assert abs(result.alias_freq.simulated - 50.0) <= result.delta_f
    assert result.alias_freq.theory == pytest.approx(50.0)


def test_alias_amplitude_without_filter_equals_parasite_amplitude(demo, result):
    # Noise-free, on-bin lines: the Hann window gives the peak amplitude almost exactly; the
    # remaining error is the ODE solver tolerance. 1 % as in the spec.
    assert result.alias_amp_no_filter.simulated == pytest.approx(demo.A_HF, rel=0.01)


def test_filter_attenuates_the_false_line_as_theory(result):
    # 2 %: bilinear-transform error (0.11 %) plus the solver noise on a line 100 times smaller.
    assert result.alias_amp_filter.simulated == pytest.approx(
        result.alias_amp_filter.theory, rel=0.02
    )
    assert result.attenuation_db.simulated == pytest.approx(-40.0, abs=0.3)


def test_filter_leaves_the_1x_line_unchanged(result):
    assert abs(result.line_1x_ratio.simulated - 1.0) < 0.01


def test_low_sampling_frequency_shifts_the_1x_line(result):
    assert result.freq_1x_low_fe.theory == pytest.approx(15.0)
    assert abs(result.freq_1x_low_fe.simulated - 15.0) <= result.delta_f


def test_figure_is_written(demo, tmp_path):
    out = demo.run_demo(make_figure=True, out_dir=tmp_path).figure
    assert out is not None and out.exists() and out.stat().st_size > 10_000
