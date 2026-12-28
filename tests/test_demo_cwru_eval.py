"""CWRU evaluation demo (physical experiment recorded by others): needs the 40 real files."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "demo_cwru_eval.py"
RAW_DIR = Path(os.environ.get("MOTOR_TWIN_CWRU_DIR", str(REPO / "data" / "raw" / "cwru")))


def _load():
    spec = importlib.util.spec_from_file_location("demo_cwru_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_skips_cleanly_without_the_files(tmp_path, monkeypatch, capsys):
    demo = _load()
    monkeypatch.setattr(demo, "RAW_DIR", tmp_path)
    assert demo.main() == 0
    assert "absent" in capsys.readouterr().out


def _all_present() -> bool:
    from motor_twin.data.cwru import load_manifest

    return all((RAW_DIR / e.file).is_file() for e in load_manifest(REPO / "data" / "manifest.csv"))


@pytest.mark.skipif(not _all_present(), reason="not every manifest file is downloaded")
def test_full_evaluation_and_figures(tmp_path):
    demo = _load()
    res = demo.run(make_figures=True, out_dir=tmp_path)
    ev = res.evaluation
    assert len(ev.folds) == 4 and len(ev.faulty()) == 36 and len(ev.healthy()) == 4
    # The held-out load is never part of the fit.
    for fold in ev.folds:
        held = {o.entry.file for o in fold.outcomes}
        assert not held & set(fold.reference.train_files)
        assert all(o.entry.load_hp == fold.load_hp for o in fold.outcomes)
    assert len(ev.r48()) == 12 and all(not o.entry.split.startswith("load") for o in ev.r48())
    assert (tmp_path / "cwru_evaluation.log").read_text(encoding="utf-8").startswith("EXPÉRIENCE")
    assert len(res.figures) == 3 and all(f.stat().st_size > 10_000 for f in res.figures)
