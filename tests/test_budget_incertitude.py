from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def test_budget_class_b_wider() -> None:
    path = Path(__file__).parents[1] / "scripts" / "budget_incertitude.py"
    spec = importlib.util.spec_from_file_location("budget_incertitude", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    budgets = module.run_budget()
    assert budgets["B"].expanded_u > budgets["A"].expanded_u
