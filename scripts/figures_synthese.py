"""Figures de synthèse du projet : architecture (schéma) et histoire des fausses alarmes.

Origine des chiffres de la figure 2 : SIMULATION LOGICIELLE (valeurs illustratives, choisies),
relevés dans les journaux des évaluations du niveau A (aucun chiffre nouveau).
Lancer depuis la racine du dépôt :
    uv run python scripts/figures_synthese.py
Écrit outputs/figure_architecture.png et outputs/figure_fausses_alarmes.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"

# Évaluations successives : (étiquette, fausses alarmes, durée saine en h, détections, essais).
# Sources : méthode 1 (machines 201-203) et méthode 2 (204-206, c en butée) : exploratoires,
# tableau « Évaluations successives » du rapport ; méthode finale confirmatoire (207-209) :
# outputs/demo_diagnostic.log (0 en 218,8 h, 448/456) ; robustesse (c du banc tiré) :
# outputs/robustesse_c_tire/demo_diagnostic.log (0 en 218,8 h, 446/456).
EVALUATIONS: list[tuple[str, int, float, int, int]] = [
    ("Méthode 1\n(201-203)", 167, 216.4, 403, 456),
    ("Méthode 2\n(204-206)", 0, 222.4, 419, 456),
    ("Finale, confirmatoire\n(207-209)", 0, 218.8, 448, 456),
    ("Robustesse, $c$ tiré\n(207-209)", 0, 218.8, 446, 456),
]

# (clé, texte, x, y, couleur) ; coordonnées en unités du schéma (0-100 × 0-60).
BOXES: dict[str, tuple[str, float, float, str]] = {
    "banc": ("Machine simulée\n« banc »", 12, 52, "#dbe9f6"),
    "acq": ("Chaîne d'acquisition\ncapteurs, bruit,\nquantification, défauts", 35, 52, "#dbe9f6"),
    "mes": ("Mesures", 58, 52, "#dbe9f6"),
    "jum": ("Jumeau numérique\n(recalé sur un essai sain)", 35, 36, "#e3f2dc"),
    "pred": ("Prédictions", 58, 36, "#e3f2dc"),
    "res": ("Résidus\nr = mesure − prédiction", 82, 44, "#fdf0d5"),
    "z": ("Normalisation z\n(σ à effets aléatoires)", 82, 26, "#fdf0d5"),
    "det": ("Détecteur persistant\n(k, T_p)", 58, 26, "#fdf0d5"),
    "diag": ("Diagnostic\nen 3 étapes", 35, 26, "#fdf0d5"),
    "eval": ("Évaluation (ROC,\nmachines de test)", 12, 32, "#f3dede"),
    "dash": ("Tableau de bord", 12, 20, "#f3dede"),
    "cwru": ("CWRU\n(expérience physique)", 12, 5, "#eadff2"),
    "env": ("Enveloppe,\nraies de défaut", 35, 5, "#eadff2"),
    "detB": ("Détection\nniveau B", 58, 5, "#eadff2"),
}
# (départ, côté de départ, arrivée, côté d'arrivée) ; côtés : l, r, t, b.
ARROWS = [
    ("banc", "r", "acq", "l"), ("acq", "r", "mes", "l"), ("jum", "r", "pred", "l"),
    ("mes", "r", "res", "t"), ("pred", "r", "res", "b"), ("res", "b", "z", "t"),
    ("z", "l", "det", "r"), ("det", "l", "diag", "r"), ("diag", "l", "eval", "r"),
    ("diag", "l", "dash", "r"), ("cwru", "r", "env", "l"), ("env", "r", "detB", "l"),
]  # fmt: skip
BOX_W, BOX_H = 18.0, 8.5


def _anchor(key: str, side: str) -> tuple[float, float]:
    _, x, y, _ = BOXES[key]
    dx = {"l": -BOX_W / 2, "r": BOX_W / 2}.get(side, 0.0)
    dy = {"t": BOX_H / 2, "b": -BOX_H / 2}.get(side, 0.0)
    return x + dx, y + dy


def figure_architecture(path: Path) -> Path:
    """Schéma en boîtes et flèches du flux de données (aucune donnée numérique)."""
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 94)
    ax.set_ylim(0, 60)
    ax.axis("off")
    for text, x, y, color in BOXES.values():
        ax.add_patch(
            FancyBboxPatch(
                (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                boxstyle="round,pad=0.3", fc=color, ec="#444444", lw=1.0,
            )
        )  # fmt: skip
        ax.text(x, y, text, ha="center", va="center", fontsize=8)
    for a, sa, b, sb in ARROWS:
        ax.add_patch(
            FancyArrowPatch(
                _anchor(a, sa), _anchor(b, sb), arrowstyle="-|>", mutation_scale=12, color="#333333"
            )
        )
    ax.text(2, 58, "Niveau A : simulation logicielle", fontsize=9, weight="bold", color="#1f4e79")
    ax.text(2, 11, "Branche niveau B : expérience physique (CWRU)", fontsize=9, weight="bold",
            color="#5b2d82")  # fmt: skip
    ax.set_title("Architecture du projet : flux de données (schéma, sans valeurs numériques)",
                 fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_fausses_alarmes(path: Path) -> Path:
    """Deux panneaux : fausses alarmes par heure et taux de détection, par évaluation."""
    labels = [e[0] for e in EVALUATIONS]
    rates = [e[1] / e[2] for e in EVALUATIONS]
    det = [e[3] / e[4] for e in EVALUATIONS]
    colors = ["#c0504d", "#e0a030", "#2e75b6", "#7fa6cf"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    a1.bar(range(len(rates)), rates, color=colors)
    for i, e in enumerate(EVALUATIONS):
        a1.text(i, rates[i] + 0.02, f"{e[1]} en {e[2]:.1f} h".replace(".", ","), ha="center",
                fontsize=8)  # fmt: skip
    a1.set_ylabel("Fausses alarmes (h$^{-1}$)")
    a1.set_ylim(0, 0.95)
    a1.set_title("Fausses alarmes par heure", fontsize=10)
    a2.bar(range(len(det)), det, color=colors)
    for i, e in enumerate(EVALUATIONS):
        a2.text(i, det[i] + 0.01, f"{e[3]}/{e[4]}", ha="center", fontsize=8)
    a2.set_ylabel("Taux de détection")
    a2.set_ylim(0.6, 1.05)
    a2.set_title("Détection", fontsize=10)
    for a in (a1, a2):
        a.set_xticks(range(len(labels)), labels, fontsize=7)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("Évaluations du niveau A (simulation logicielle, valeurs illustratives)",
                 fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        figure_architecture(out / "figure_architecture.png"),
        figure_fausses_alarmes(out / "figure_fausses_alarmes.png"),
    ]


if __name__ == "__main__":
    for p in main():
        print(p)
