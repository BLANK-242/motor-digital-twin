"""The twin demo shows the overload signature on the residuals (software simulation)."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_jumeau.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_jumeau", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo, tmp_path_factory):
    return demo.run_demo(make_figure=True, out_dir=tmp_path_factory.mktemp("figures"))


def test_figure_is_written(result) -> None:
    assert result.figure is not None
    assert result.figure.exists() and result.figure.stat().st_size > 50_000


def test_overload_signature_has_the_expected_signs(result) -> None:
    m = result.mean_fault
    assert m["r_i"] > 0  # more current than the twin predicts
    assert m["r_w"] < 0  # slower than predicted
    assert m["r_T"] > 0  # hotter than predicted
    # r_T* uses the measured current, so it carries the extra Joule heat: smaller than r_T.
    # Measured on 2026-12-02: -1.6 against +4.9 degC (constant R_th). With the speed cooling driven
    # by the PREDICTED speed and the fitted loss k_w*w_hat^2 (2026-12-21): about -0.4 against
    # +4.6 degC, close to 0 again (D3's « 0 (c) », not used to decide).
    assert abs(m["r_T*"]) < 0.75 * abs(m["r_T"])


def test_overload_residuals_stand_out_of_the_healthy_ones(result) -> None:
    for key in ("r_i", "r_w", "r_T"):
        # Measured 6x to 10x the healthy RMS; 3x is the conventional detection margin.
        assert abs(result.mean_fault[key]) > 3.0 * result.rms_healthy[key], key
        assert abs(result.mean_healthy[key]) < 2.0 * result.rms_healthy[key], key


def test_healthy_residuals_are_bounded_and_main_parameters_are_close(result) -> None:
    assert result.rms_healthy["r_i"] < 0.5  # A
    assert result.rms_healthy["r_w"] < 3.0  # rad/s
    assert result.rms_healthy["r_T"] < 1.5  # degC
    # R, K, b, c_L: measured 1.3 % to 3.9 % off the effective true values (unmodelled effects).
    errors = {label: abs(fit / true - 1.0) for label, true, fit in result.table}
    for label, err in errors.items():
        if label.startswith(("R20", "K", "b", "c_L")):
            assert err < 0.10, label
