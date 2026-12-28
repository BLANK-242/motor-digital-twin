"""CWRU envelope demo (physical experiment recorded by others): runs only with the real files."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "demo_cwru.py"
RAW_DIR = Path(os.environ.get("MOTOR_TWIN_CWRU_DIR", str(REPO / "data" / "raw" / "cwru")))

pytestmark = pytest.mark.skipif(
    not (RAW_DIR / "97.mat").exists(), reason="real CWRU files not downloaded"
)


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_cwru", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result(demo):
    return demo.run_demo(make_figure=False)


def test_outer_and_inner_race_lines_found_at_the_site_frequencies(result):
    by_fault = {r.fault: r for r in result.lines}
    for fault in ("BPFO", "BPFI"):
        r = by_fault[fault]
        # Bearing slip makes real fault frequencies drift by about 1-2 %; 1 % keeps the check
        # meaningful (the search window itself is ±2 %).
        assert abs(r.rel_gap) < 0.01, r
        # The fault line must stand well above the healthy envelope at the same frequency.
        assert r.ratio > 3.0, r


def test_figure_is_written(demo, tmp_path):
    out = demo.run_demo(make_figure=True, out_dir=tmp_path).figure
    assert out is not None and out.exists() and out.stat().st_size > 10_000
