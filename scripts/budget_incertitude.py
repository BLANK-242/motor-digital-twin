"""Bilan d'incertitude d'une sonde de bobinage Pt100 (classe A ou B), méthode du GUM.

Les tolérances de classe viennent de l'IEC 60751 (formules citées par TE Connectivity, voir
docs/capteurs/choix_capteurs.md) ; les autres sources sont illustratives et marquées comme
telles. U_AB borne l'écart attendu entre deux sondes saines placées au même endroit : c'est
la tolérance de cohérence de la paire redondante (spec §7.0, D4).

Lancer depuis la racine du dépôt :
    uv run python scripts/budget_incertitude.py
"""

from __future__ import annotations

import io
import sys

from motor_twin.acquisition.sensors import TemperatureBudget, temperature_budget

__all__ = ["T_WINDING", "main", "run_budget"]

T_WINDING = 80.0  # winding temperature of the budget (°C), illustrative


def run_budget() -> dict[str, TemperatureBudget]:
    """Budgets at T_WINDING for IEC 60751 classes A and B."""
    return {cls: temperature_budget(T_WINDING, cls) for cls in ("A", "B")}


def main() -> None:
    # Windows consoles default to cp1252, which cannot print some symbols: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Bilan d'incertitude — sonde de bobinage Pt100 (classe A ou B)")
    print("valeurs illustratives marquées comme telles ; u : incertitude-type (1 σ)\n")
    for cls, budget in run_budget().items():
        print(f"Classe {cls} à {budget.temperature_c:g} °C")
        print(f"{'source':<48}{'loi':<10}{'demi-largeur':>14}{'u (°C)':>10}  statut")
        for line in budget.lines:
            print(
                f"{line.name:<48}{line.distribution:<10}{line.half_width:>14.4f}"
                f"{line.standard_u:>10.4f}  {line.status}"
            )
        print(
            f"u_c = {budget.combined_u:.3f} °C ; U (k = {budget.k:g}) = {budget.expanded_u:.3f} °C"
            f" ; U_AB (paire) = {budget.pair_expanded_u:.3f} °C\n"
        )


if __name__ == "__main__":
    main()
