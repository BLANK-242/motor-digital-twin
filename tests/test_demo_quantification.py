"""The quantization demo matches the SNR formulas and the saturation time share."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_quantification.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_quantification", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo):
    return demo.run_demo(make_figure=False)


def test_snr_matches_theory_for_every_number_of_bits(demo, result):
    assert [r.n_bits for r in result.rows] == list(demo.BITS)
    for r in result.rows:
        # 0.5 dB: the quantization error is only approximately white and uniform (worst at
        # few bits), and the SNR estimate over 10 000 samples fluctuates by a few 0.01 dB.
        assert abs(r.gap_quant) < 0.5, r
        assert abs(r.gap_noise) < 0.5, r


def test_analog_noise_limits_the_snr_above_the_crossover(result):
    assert 7.0 < result.crossover_bits < 9.0
    high = [r for r in result.rows if r.n_bits >= 12]
    # Above ~8 bits the SNR stops growing 6 dB per bit: noise-limited (spread < 1 dB).
    assert max(r.sim_noise for r in high) - min(r.sim_noise for r in high) < 1.0
    assert high[-1].sim_quant - high[0].sim_quant > 20.0  # quantization alone keeps improving


def test_saturation_fraction_matches_time_share(result):
    # 0.01 absolute: a sine over 237 periods; the share of samples above FS differs from the
    # time share only by the sampling of the edges (order 1/N = 1e-4).
    assert result.sat_fraction_sim == pytest.approx(result.sat_fraction_theory, abs=0.01)
    assert result.sat_fraction_theory == pytest.approx(0.4097, abs=1e-3)


def test_figure_is_written(demo, tmp_path):
    out = demo.run_demo(make_figure=True, out_dir=tmp_path).figure
    assert out is not None and out.exists() and out.stat().st_size > 10_000
