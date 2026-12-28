"""The envelope demo finds BPFO in the envelope spectrum and raises the in-band kurtosis."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_enveloppe.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_enveloppe", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo):
    return demo.run_demo(make_figure=False)


def test_bpfo_theory_is_hand_computed_value(result):
    # N_b = 7, d/D = 0.2, phi = 0: BPFO = 3.5 * 25 Hz * 0.8 = 70 Hz.
    assert result.bpfo.theory == pytest.approx(70.0)


def test_largest_envelope_line_is_at_bpfo(result):
    assert abs(result.bpfo.simulated - result.bpfo.theory) <= result.delta_f
    assert abs(result.bpfo_2x.simulated - result.bpfo_2x.theory) <= result.delta_f


def test_envelope_line_stands_out_but_plain_spectrum_hides_it(result):
    # Measured 13x the median of the envelope spectrum (fixed seed); > 8 leaves a margin for
    # library drift.
    assert result.line_over_floor > 8.0
    # In the plain spectrum the line at BPFO is a few percent of the 1x line (measured 6 %).
    assert result.plain_line_over_1x < 0.15


def test_kurtosis_healthy_is_gaussian_and_fault_raises_it(result):
    # Healthy band-passed signal is Gaussian noise: kurtosis 3, sample std sqrt(24/N_eff) with
    # about 8000 independent samples (2 kHz of 6 kHz band, 24000 samples) = 0.055: 0.15 is
    # 2.7 std (the seed is fixed; measured 3.03).
    assert result.kurtosis_healthy.simulated == pytest.approx(3.0, abs=0.15)
    assert result.kurtosis_faulty.simulated > result.kurtosis_healthy.simulated + 0.4
    assert np.isnan(result.kurtosis_faulty.theory)  # no closed form: not compared


def test_sampling_and_grid_constraints(demo):
    assert demo.FE == 12_000.0
    assert demo.FS_ANALOG >= 20.0 * demo.FILTER_CUTOFF
    assert demo.BAND[1] < demo.FE / 2


def test_figure_is_written(demo, tmp_path):
    out = demo.run_demo(make_figure=True, out_dir=tmp_path).figure
    assert out is not None and out.exists() and out.stat().st_size > 10_000
