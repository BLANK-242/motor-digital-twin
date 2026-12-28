"""Les figures de synthèse se génèrent et les chiffres de l'histoire sont cohérents."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "figures_synthese.py"


def _load():
    spec = importlib.util.spec_from_file_location("figures_synthese", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_figures_are_written(tmp_path):
    mod = _load()
    paths = mod.main(tmp_path)
    assert len(paths) == 2
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000


def test_history_numbers():
    mod = _load()
    first = mod.EVALUATIONS[0]
    assert first[1] / first[2] == pytest.approx(0.77, abs=0.005)
    assert all(e[1] == 0 for e in mod.EVALUATIONS[1:])
