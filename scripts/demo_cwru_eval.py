"""Évaluation CWRU (EXPÉRIENCE PHYSIQUE, données enregistrées par d'autres) : détection.

Protocole « leave-one-load-out » fixé à l'avance (voir src/motor_twin/diagnosis/cwru_eval.py et
data/README.md) : fenêtres de 1 s à 12 kHz, voie côté entraînement, passe-bande 2-4 kHz, raies
d'enveloppe BPFO/BPFI/BSF (amplitudes crête), seuil k = 4, 4 plis (une charge retenue en test).

Lancer depuis la racine du dépôt, une fois les 52 fichiers du manifeste dans data/raw/cwru/ (ou
dans le dossier donné par MOTOR_TWIN_CWRU_DIR) :
    uv run python scripts/demo_cwru_eval.py
Sorties : outputs/cwru_evaluation.log et outputs/cwru_z_fenetres.png, cwru_confusion.png,
cwru_detection_taille.png. Sans les fichiers, le script s'arrête avec un message.
"""

from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from motor_twin.data.cwru import load_manifest
from motor_twin.diagnosis.cwru_eval import (
    NOT_DETECTED,
    STATES,
    TRUTH_STATE,
    CwruEvaluation,
    RateCI,
    confusion,
    evaluate,
    format_report,
)

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data" / "manifest.csv"
RAW_DIR = Path(os.environ.get("MOTOR_TWIN_CWRU_DIR", str(REPO / "data" / "raw" / "cwru")))
SOURCE = "Expérience physique (données CWRU enregistrées par d'autres) — notre traitement"
# Okabe-Ito colour-blind-safe colours
COLOURS = {"outer@6": "#0072B2", "inner": "#D55E00", "ball": "#009E73", "none": "#7F7F7F"}
NAMES = {
    "outer@6": "bague extérieure (BPFO)",
    "inner": "bague intérieure (BPFI)",
    "ball": "bille (BSF)",
    "none": "sain",
}


@dataclass
class EvalRun:
    evaluation: CwruEvaluation
    report: str
    figures: list[Path] = field(default_factory=list)


def missing_files() -> list[str]:
    return [e.file for e in load_manifest(MANIFEST) if not (RAW_DIR / e.file).is_file()]


def run(make_figures: bool = True, out_dir: Path = Path("outputs")) -> EvalRun:
    entries = load_manifest(MANIFEST)
    ev = evaluate(entries, RAW_DIR)
    report = format_report(ev)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cwru_evaluation.log").write_text(report + "\n", encoding="utf-8", newline="\n")
    result = EvalRun(ev, report)
    if make_figures:
        result.figures = [
            _fig_z(ev, out_dir / "cwru_z_fenetres.png"),
            _fig_confusion(ev, out_dir / "cwru_confusion.png"),
            _fig_detection(ev, out_dir / "cwru_detection_taille.png"),
        ]
    return result


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _fig_z(ev: CwruEvaluation, out: Path) -> Path:
    plt = _plt()
    order = {"none": 0, "outer@6": 1, "inner": 2, "ball": 3}
    outs = sorted(
        ev.outcomes,
        key=lambda o: (order[o.entry.fault_location], o.entry.fault_size_in or 0, o.entry.load_hp),
    )
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = 0
    seen: set[str] = set()
    for o in outs:
        zmax = o.z.max(axis=1)
        loc = o.entry.fault_location
        xs = np.arange(x, x + zmax.size)
        ax.scatter(
            xs,
            zmax,
            s=8,
            color=COLOURS[loc],
            label=None if loc in seen else NAMES[loc],
            alpha=0.8,
        )
        seen.add(loc)
        x += zmax.size + 3
    ax.axhline(ev.k, color="k", ls="--", lw=1, label=f"seuil k = {ev.k:g}")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("fenêtres de 1 s (enregistrements regroupés par classe, taille, charge)")
    ax.set_ylabel("z maximal sur BPFO, BPFI, BSF (-)")
    ax.set_xticks([])
    ax.grid(alpha=0.3)
    ax.set_yticks([0, 4, 10, 100, 1000])
    ax.set_yticklabels(["0", "4", "10", "100", "1000"])
    ax.set_ylim(top=ax.get_ylim()[1] * 3)
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    ax.set_title(
        SOURCE + "\nz = (ln amplitude crête de la raie − moyenne saine) / écart-type sain ; "
        "référence sur les 3 autres charges",
        fontsize=9,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def _fig_confusion(ev: CwruEvaluation, out: Path) -> Path:
    plt = _plt()
    cm = confusion(ev.faulty())
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    cols = (*STATES, NOT_DETECTED)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(
        range(len(STATES)),
        [f"{s}\n({n})" for s, n in zip(STATES, ("ext.", "int.", "bille"), strict=True)],
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    ax.set_xlabel("classe prédite (état d'enveloppe)")
    ax.set_ylabel("classe réelle")
    n_ok = int(sum(cm[i, i] for i in range(3)))
    ax.set_title(
        f"{SOURCE}\nmatrice de confusion groupée, 4 plis, {n_ok}/{int(cm.sum())} corrects",
        fontsize=8,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def _fig_detection(ev: CwruEvaluation, out: Path) -> Path:
    plt = _plt()
    sizes = sorted({o.entry.fault_size_in for o in ev.faulty() if o.entry.fault_size_in})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    width = 0.25
    for ax, title, ok in (
        (axes[0], "détection (enregistrement détecté)", lambda o: o.detected),
        (axes[1], "identification (bonne classe)", lambda o: o.predicted == o.truth),
    ):
        for i, loc in enumerate(TRUTH_STATE):
            rates = []
            for s in sizes:
                sub = [
                    o
                    for o in ev.faulty()
                    if o.entry.fault_location == loc and o.entry.fault_size_in == s
                ]
                rates.append(RateCI(sum(ok(o) for o in sub), len(sub)))
            vals = np.array([r.value for r in rates])
            lo = np.array([r.interval[0] for r in rates])
            hi = np.array([r.interval[1] for r in rates])
            ax.bar(
                np.arange(len(sizes)) + (i - 1) * width,
                vals,
                width,
                color=COLOURS[loc],
                label=NAMES[loc],
                yerr=[vals - lo, hi - vals],
                capsize=3,
                ecolor="0.2",
            )
        ax.set_xticks(range(len(sizes)), [f"{s:.3f} in" for s in sizes])
        ax.set_xlabel("taille du défaut")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("taux sur 4 enregistrements (4 charges)")
    axes[0].legend(fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.18), frameon=False)
    fig.suptitle(
        SOURCE + "\nbarres : intervalle exact de Clopper-Pearson à 95 % (n = 4 par barre)",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    missing = missing_files()
    if missing:
        print(
            f"{len(missing)} fichier(s) CWRU absent(s) de {RAW_DIR} ({', '.join(missing[:5])}…) : "
            "évaluation ignorée. Télécharger les fichiers (data/README.md) ou fixer "
            "MOTOR_TWIN_CWRU_DIR."
        )
        return 0
    res = run()
    print(res.report)
    for f in res.figures:
        print(f"Figure : {f}")
    print(f"Journal : {Path('outputs') / 'cwru_evaluation.log'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
