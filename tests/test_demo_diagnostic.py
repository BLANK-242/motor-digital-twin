"""The diagnosis demo (quick mode): thresholds frozen on training machines, figures written."""

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_diagnostic.py"


def test_quick_demo_writes_thresholds_and_figures(tmp_path, capsys) -> None:
    spec = importlib.util.spec_from_file_location("demo_diagnostic", SCRIPT)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = demo  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(demo)

    result = demo.run_demo(demo.QUICK, tmp_path)

    thresholds = json.loads((tmp_path / "seuils_diagnostic.json").read_text(encoding="utf-8"))
    assert thresholds["k"] in (3.0, 3.5, 4.0, 4.5, 5.0)
    assert thresholds["t_p_s"] in (10.0, 30.0, 60.0, 120.0, 300.0)
    assert len(thresholds["roc_entrainement"]) == 25
    assert set(thresholds["machines_entrainement"]).isdisjoint(thresholds["machines_test"])
    for path in result["paths"]:
        assert path.exists() and path.stat().st_size > 20_000
    out = capsys.readouterr().out
    assert "SIMULATION LOGICIELLE" in out and "SEUILS GELÉS" in out
    assert "CAS LIMITES" in out and "SIGNATURES EMPIRIQUES" in out
