"""Démo — SIMULATION LOGICIELLE : diagnostic vibratoire (balourd, désalignement, roulement).

Protocole (spec §7.0 D5, partie vibration) :
  1. les machines sont séparées en apprentissage / test AVANT tout réglage ;
  2. la référence saine (VibrationBaseline) et le choix de (k, T_p) sont faits sur les
     machines d'apprentissage seulement : parmi les couples sans fausse alarme (runs sains et
     parties saines des runs en défaut), on prend la plus forte probabilité de détection, puis
     le plus petit délai médian ;
  3. (k, T_p) et la référence sont GELÉS puis appliqués aux machines de test (autres graines).

Rappel D3 : r_1× est un résidu PHYSIQUE (jumeau 1-DDL au régime mesuré) ; les raies 2×, 3× et les
amplitudes d'enveloppe n'ont PAS de physique dans le jumeau : leur référence est une référence
saine apprise sur les données (ajustement log-log en fonction de la vitesse).

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (géométrie du roulement illustrative, PAS
une fiche technique ; tailles de défaut et résonance choisies). Lancer depuis la racine :
    uv run python scripts/demo_diagnostic_vibration.py [--quick] [--workers N]
Figure : outputs/demo_diagnostic_vibration.png.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta, chi2

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.runs import (
    LABEL_HEALTHY,
    LABEL_MISALIGNMENT,
    LABEL_UNBALANCE,
    LABEL_UNDETERMINED,
    RunOutcome,
    VibrationRun,
    label_bearing,
)
from motor_twin.diagnosis.vibration import (
    BEARING_KINDS,
    PERIOD_S,
    STATES,
    VibrationBaseline,
    VibrationScenario,
    simulate_vibration_run,
    vibration_outcome,
)

# --- Illustrative settings (chosen, NOT datasheet values) -------------------------------
TRAIN_MACHINES = tuple(range(1, 11))  # machine seeds (apprentissage)
TEST_MACHINES = tuple(range(101, 121))  # machine seeds (test), disjoint from the training ones
QUICK_TRAIN, QUICK_TEST = TRAIN_MACHINES[:3], TEST_MACHINES[:3]
HEALTHY_TRAIN, HEALTHY_TEST = 2, 1  # healthy runs per machine
QUICK_SIZES = slice(1, 2)  # quick mode: the middle size only
UNBALANCE_SIZES = (0.25, 0.5, 1.0)  # relative increase of m_u*e (-)
MISALIGNMENT_SIZES = (0.01, 0.02, 0.05)  # peak 2x acceleration a2 (m/s^2), a3 = a2/2
BEARING_SIZES = (0.1, 0.2, 0.4)  # impact amplitude (m/s^2)
ONSET_RANGE_S = (1200.0, 2400.0)  # fault onset drawn uniformly in this interval (s)
K_GRID = (3.0, 3.5, 4.0, 4.5, 5.0)  # threshold k (-)
TP_GRID_SNAPSHOTS = (1, 2, 3, 4, 5)  # persistence T_p = n snapshots (n * 60 s)
CONFIDENCE = 0.95
# ----------------------------------------------------------------------------------------

SHORT = {
    LABEL_HEALTHY: "sain",
    LABEL_UNBALANCE: "balourd",
    LABEL_MISALIGNMENT: "désalign.",
    label_bearing("BPFO"): "BPFO",
    label_bearing("BPFI"): "BPFI",
    label_bearing("BSF"): "BSF",
    LABEL_UNDETERMINED: "indéterminé",
}
STATE_FR = {
    "r1x": "r_1×",
    "a2x": "2×",
    "a3x": "3×",
    "env_bpfo": "env BPFO",
    "env_bpfi": "env BPFI",
    "env_bsf": "env BSF",
}
# Expected signature (spec §7.0 D3): "+" must alarm, "0" must not, "0/+" free.
EXPECTED = {
    LABEL_UNBALANCE: "r_1× +, le reste 0",
    LABEL_MISALIGNMENT: "2×/3× +, r_1× 0 ou +, enveloppe 0",
    "bearing": "enveloppe + (bande du défaut), r_1× 0 ou +, 2×/3× 0",
}


# --- Scenarios and runs -----------------------------------------------------------------
def build_scenarios(
    machines: Sequence[int], healthy_runs: int, sizes: slice = slice(None)
) -> list[VibrationScenario]:
    """All runs of the given machines: healthy runs, then every fault kind and size."""
    scenarios: list[VibrationScenario] = []
    for m in machines:
        rng = np.random.default_rng([m, 2026])
        specs: list[tuple[str, float, str | None]] = [("none", 0.0, None)] * healthy_runs
        specs += [("unbalance", size, None) for size in UNBALANCE_SIZES[sizes]]
        specs += [("misalignment", size, None) for size in MISALIGNMENT_SIZES[sizes]]
        specs += [("bearing", size, b) for b in BEARING_KINDS for size in BEARING_SIZES[sizes]]
        for i, (kind, size, bearing) in enumerate(specs, start=1):
            onset = None if kind == "none" else float(rng.uniform(*ONSET_RANGE_S))
            scenarios.append(VibrationScenario(m, 1000 * m + i, kind, bearing, size, onset))
    return scenarios


def simulate_all(scenarios: Sequence[VibrationScenario], workers: int) -> list[VibrationRun]:
    if workers <= 1:
        return [simulate_vibration_run(s) for s in scenarios]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(simulate_vibration_run, scenarios, chunksize=2))


# --- Generic scoring over RunOutcome ----------------------------------------------------
def _is_fault(o: RunOutcome) -> bool:
    return o.truth.kind != "none"


def detection_probability(outcomes: Sequence[RunOutcome]) -> float:
    faulty = [o for o in outcomes if _is_fault(o)]
    return sum(o.detected for o in faulty) / len(faulty) if faulty else float("nan")


def median_delay(outcomes: Sequence[RunOutcome]) -> float:
    delays = [o.delay_s for o in outcomes if o.delay_s is not None]
    return float(np.median(delays)) if delays else float("inf")


def false_alarm_summary(outcomes: Sequence[RunOutcome]) -> tuple[int, float, float]:
    """(count, exposure in hours, 95 % Poisson upper bound of the rate per hour)."""
    count = sum(o.false_alarms for o in outcomes)
    hours = sum(o.healthy_s for o in outcomes) / 3600.0
    upper = chi2.ppf(1 - (1 - CONFIDENCE) / 2, 2 * (count + 1)) / 2.0 / hours
    return count, hours, float(upper)


def upper_bound(failures: int, n: int) -> float:
    """Clopper-Pearson one-sided-in-effect upper bound (two-sided 95 %) of a proportion."""
    if failures >= n:
        return 1.0
    return float(beta.ppf(1 - (1 - CONFIDENCE) / 2, failures + 1, n - failures))


def group_key(o: RunOutcome) -> tuple[str, float]:
    return o.truth.label, float(o.truth.size or 0.0)


def confusion(outcomes: Sequence[RunOutcome]) -> dict[str, Counter[str]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for o in outcomes:
        table[o.truth.label][o.diagnosis.label] += 1
    return table


# --- Tuning on the training machines ----------------------------------------------------
@dataclass(frozen=True)
class GridCell:
    k: float
    t_p: float
    false_alarms: int
    detection: float
    delay: float


def score_grid(
    runs: Sequence[VibrationRun], baseline: VibrationBaseline, groups: Sequence[str]
) -> list[GridCell]:
    cells = []
    for k in K_GRID:
        for n in TP_GRID_SNAPSHOTS:
            detector = PersistentDetector(k, n * PERIOD_S)
            outcomes = [
                vibration_outcome(r, baseline, detector, g)
                for r, g in zip(runs, groups, strict=True)
            ]
            cells.append(
                GridCell(
                    k,
                    n * PERIOD_S,
                    sum(o.false_alarms for o in outcomes),
                    detection_probability(outcomes),
                    median_delay(outcomes),
                )
            )
    return cells


def choose(cells: Sequence[GridCell]) -> GridCell:
    """Zero false alarm, then highest detection, then smaller median delay (fallback: fewest FA)."""
    zero = [c for c in cells if c.false_alarms == 0]
    pool = zero or [c for c in cells if c.false_alarms == min(x.false_alarms for x in cells)]
    return max(pool, key=lambda c: (c.detection, -c.delay, c.k, -c.t_p))


@dataclass(frozen=True)
class Report:
    det: dict[tuple[str, float], float]  # detection probability per (label, size)
    cm: dict[str, Counter[str]]  # confusion matrix
    order: list[str]  # label order


# --- Report -----------------------------------------------------------------------------
def _fmt_fault(label: str, size: float) -> str:
    unit = {
        LABEL_UNBALANCE: "(+ m_u·e relatif)",
        LABEL_MISALIGNMENT: "(a2 en m/s²)",
    }.get(label, "(impact en m/s²)")
    return f"{label} {size:g} {unit}"


def _share_plus(sel: Sequence[RunOutcome], state: str) -> float:
    """Share of runs whose diagnosis read ``state`` as alarmed « + »."""
    return sum(o.diagnosis.evidence.get(state) == "+" for o in sel) / len(sel)


def print_report(
    outcomes: Sequence[RunOutcome], runs: Sequence[VibrationRun], chosen: GridCell, n_test: int
) -> Report:
    faulty = [o for o in outcomes if _is_fault(o)]
    print(f"\n=== Test : {n_test} machines, {len(outcomes)} runs ({len(faulty)} en défaut) ===")
    print("\nProbabilité de détection par type et taille (test, seuils gelés) :")
    groups: dict[tuple[str, float], list[RunOutcome]] = defaultdict(list)
    for o in faulty:
        groups[group_key(o)].append(o)
    det_table = {}
    for key in sorted(groups):
        g = groups[key]
        p = detection_probability(g)
        det_table[key] = p
        print(
            f"  {_fmt_fault(*key):<46} {sum(o.detected for o in g):>3}/{len(g):<3}"
            f" = {100 * p:5.1f} %"
            f"   délai médian {median_delay(g):6.0f} s"
        )
    print(f"  Toutes tailles : {100 * detection_probability(faulty):.1f} %")

    count, hours, rate_up = false_alarm_summary(outcomes)
    runs_fa = sum(o.false_alarms > 0 for o in outcomes)
    print(
        f"\nFausses alarmes : {count} sur {hours:.1f} h d'exposition saine "
        f"({count / hours:.3f} /h, borne sup. 95 % de Poisson {rate_up:.3f} /h) ; "
        f"{runs_fa}/{len(outcomes)} runs concernés"
    )
    delays = np.array([o.delay_s for o in faulty if o.delay_s is not None])
    print(
        f"Délai de détection : médiane {np.median(delays):.0f} s, "
        f"95e percentile {np.percentile(delays, 95):.0f} s (sur {delays.size} détections)"
    )

    order = list(SHORT)
    cm = confusion(outcomes)
    print("\nMatrice de confusion (lignes : vérité, colonnes : diagnostic) :")
    print("  " + " " * 12 + "".join(f"{SHORT[c]:>12}" for c in order))
    for truth in order[:-1]:
        row = cm.get(truth, Counter())
        print(f"  {SHORT[truth]:<12}" + "".join(f"{row.get(c, 0):>12}" for c in order))
    wrong = sum(
        1
        for o in faulty
        if o.diagnosis.label not in (o.truth.label, LABEL_HEALTHY, LABEL_UNDETERMINED)
    )
    undetermined = sum(o.diagnosis.label == LABEL_UNDETERMINED for o in faulty)
    correct = sum(o.diagnosis.label == o.truth.label for o in faulty)
    print(
        f"\nRuns en défaut : {correct}/{len(faulty)} bien isolés "
        f"({100 * correct / len(faulty):.1f} %), "
        f"{wrong} mal attribués (taux {100 * wrong / len(faulty):.2f} %, borne sup. 95 % "
        f"{100 * upper_bound(wrong, len(faulty)):.1f} %), {undetermined} « indéterminé » "
        f"(compté comme isolation manquée, pas comme erreur)."
    )

    print(
        "\nSignature empirique (part des runs de test où l'état est en alarme « + » "
        "après le début) :"
    )
    print(f"  {'défaut':<12}" + "".join(f"{STATE_FR[s]:>10}" for s in STATES) + "   attendu (D3)")
    signature: dict[str, dict[str, float]] = {}
    families = [
        (LABEL_UNBALANCE, LABEL_UNBALANCE),
        (LABEL_MISALIGNMENT, LABEL_MISALIGNMENT),
    ] + [(label_bearing(k), "bearing") for k in BEARING_KINDS]
    for label, expected in families:
        sel = [o for o in faulty if o.truth.label == label]
        shares = {s: _share_plus(sel, s) for s in STATES}
        signature[label] = shares
        print(
            f"  {SHORT[label]:<12}"
            + "".join(f"{100 * shares[s]:>9.0f}%" for s in STATES)
            + f"   {EXPECTED[expected]}"
        )
    healthy = [o for o in outcomes if not _is_fault(o)]
    print(
        f"  {'sain':<12}"
        + "".join(f"{100 * _share_plus(healthy, s):>9.0f}%" for s in STATES)
        + "   tout 0"
    )
    return Report(det_table, cm, order)


# --- Figure -----------------------------------------------------------------------------
def make_figure(
    out: Path,
    cells: Sequence[GridCell],
    chosen: GridCell,
    baseline: VibrationBaseline,
    example: VibrationRun,
    det_table: dict[tuple[str, float], float],
    cm: dict[str, Counter[str]],
    order: list[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    fig.suptitle(
        "Simulation logicielle — paramètres illustratifs "
        "(géométrie de roulement non issue d'une fiche)",
        fontsize=12,
    )

    ax = axes[0, 0]
    z = baseline.z(example)
    for s in STATES:
        ax.plot(example.t / 60.0, z[s], marker=".", ms=3, lw=1, label=STATE_FR[s])
    ax.axhline(chosen.k, color="k", ls="--", lw=1)
    ax.axhline(-chosen.k, color="k", ls="--", lw=1, label=f"±k, k = {chosen.k:g}")
    onset = example.truth.onset_s
    if onset is not None:
        ax.axvline(onset / 60.0, color="r", ls=":", label="début du défaut")
    ax.set_xlabel("temps (min)")
    ax.set_ylabel("résidu normalisé z (sans unité)")
    ax.set_title(f"Exemple (test) : {example.truth.label}, taille {example.truth.size:g}")
    ax.set_ylim(top=1.9 * max(max(float(np.max(v)) for v in z.values()), chosen.k + 1.0))
    ax.legend(fontsize=7, ncol=4, loc="upper left")

    ax = axes[0, 1]
    ks = sorted({c.k for c in cells})
    tps = sorted({c.t_p for c in cells})
    grid = np.array(
        [[next(c for c in cells if c.k == k and c.t_p == t).false_alarms for t in tps] for k in ks]
    )
    im = ax.imshow(grid, origin="lower", cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(tps)), [f"{t:.0f}" for t in tps])
    ax.set_yticks(range(len(ks)), [f"{k:g}" for k in ks])
    for i, k in enumerate(ks):
        for j, t in enumerate(tps):
            c = next(c for c in cells if c.k == k and c.t_p == t)
            ax.text(
                j,
                i,
                f"{c.false_alarms}\n{100 * c.detection:.0f} %",
                ha="center",
                va="center",
                fontsize=7,
                color="w" if c.false_alarms > grid.max() / 2 else "k",
            )
    ax.plot(tps.index(chosen.t_p), ks.index(chosen.k), "s", ms=26, mfc="none", mec="r", mew=2)
    ax.set_xlabel("persistance T_p (s)")
    ax.set_ylabel("seuil k (en σ)")
    ax.set_title(
        "Apprentissage : fausses alarmes (haut) / détection (bas)\ncarré rouge : couple choisi"
    )
    fig.colorbar(im, ax=ax, label="fausses alarmes (nombre)")

    ax = axes[1, 0]
    labels = sorted({lab for lab, _ in det_table}, key=lambda s: order.index(s))
    sizes_of = {lab: sorted(sz for lb, sz in det_table if lb == lab) for lab in labels}
    n_sizes = len(sizes_of[labels[0]])
    width = 0.8 / n_sizes
    names = ["petite", "moyenne", "grande"] if n_sizes == 3 else ["taille choisie"] * n_sizes
    for i in range(n_sizes):
        vals = [100 * det_table[(lab, sizes_of[lab][i])] for lab in labels]
        ax.bar(
            np.arange(len(labels)) + (i - (n_sizes - 1) / 2) * width,
            vals,
            width,
            label=names[i],
        )
    ax.set_xticks(range(len(labels)), [SHORT[lab] for lab in labels])
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("probabilité de détection (%)")
    ax.set_title("Test : détection par type et taille de défaut")
    ax.legend(fontsize=8, ncol=3, loc="upper center")

    ax = axes[1, 1]
    mat = np.array(
        [[cm.get(t, Counter()).get(c, 0) for c in order] for t in order[:-1]], dtype=float
    )
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(order)), [SHORT[c] for c in order], rotation=45, ha="right")
    ax.set_yticks(range(len(order) - 1), [SHORT[c] for c in order[:-1]])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="k" if mat[i, j] < mat.max() / 2 else "w",
            )
    ax.set_xlabel("diagnostic")
    ax.set_ylabel("vérité")
    ax.set_title("Test : matrice de confusion (nombre de runs)")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


@dataclass(frozen=True)
class DemoResult:
    chosen: GridCell
    outcomes: list[RunOutcome]
    baseline: VibrationBaseline
    report: Report


# --- Main -------------------------------------------------------------------------------
def run_demo(
    quick: bool = False, workers: int = 8, out_dir: Path = Path("outputs"), make_plot: bool = True
) -> DemoResult:
    train_m, test_m = (QUICK_TRAIN, QUICK_TEST) if quick else (TRAIN_MACHINES, TEST_MACHINES)
    print("SIMULATION LOGICIELLE — paramètres illustratifs (aucune donnée matérielle)")
    print(
        f"Instantanés : 1 s toutes les {PERIOD_S:.0f} s sur 1 h (60 par run), fe = 12 kHz, "
        "capteur IIS3DWB (bruit 75 µg/√Hz), vitesse mesurée par codeur (600 imp/tr, porte 0,1 s)."
    )
    print(f"Machines : {len(train_m)} d'apprentissage, {len(test_m)} de test (séparées d'avance).")

    sizes = QUICK_SIZES if quick else slice(None)
    train_sc = build_scenarios(train_m, HEALTHY_TRAIN, sizes)
    test_sc = build_scenarios(test_m, HEALTHY_TEST, sizes)
    train_runs = simulate_all(train_sc, workers)
    healthy_train = [r for r in train_runs if r.truth.kind == "none"]
    baseline = VibrationBaseline.fit(healthy_train)
    groups = [f"machine {s.machine_seed}" for s in train_sc]
    cells = score_grid(train_runs, baseline, groups)
    chosen = choose(cells)
    print("\n=== Réglage sur l'apprentissage (référence saine + choix de (k, T_p)) ===")
    print(
        f"Référence saine : {len(healthy_train)} runs sains. Résidu r_1× relatif : "
        f"mu = {baseline.r1x_stats.mu:+.4f}, sigma = {baseline.r1x_stats.sigma:.4f} (sans unité)"
    )
    for name, model in baseline.models.items():
        print(
            f"  {name:<9} log a = {model.intercept:+.2f} + {model.slope:.2f}·log ω ; "
            f"sigma(log) = {model.stats.sigma:.3f}"
        )
    print(f"{'k':>5}{'T_p (s)':>9}{'fausses alarmes':>17}{'détection':>11}{'délai méd. (s)':>16}")
    for c in cells:
        mark = "  <-- choisi" if c is chosen else ""
        print(
            f"{c.k:>5g}{c.t_p:>9.0f}{c.false_alarms:>17d}{100 * c.detection:>10.1f}%"
            f"{c.delay:>16.0f}{mark}"
        )
    print(
        f"\nSeuils GELÉS : k = {chosen.k:g} sigma, T_p = {chosen.t_p:.0f} s "
        f"(M = {math.ceil(chosen.t_p / PERIOD_S)} instantanés consécutifs)."
    )

    detector = PersistentDetector(chosen.k, chosen.t_p)
    test_runs = simulate_all(test_sc, workers)
    outcomes = [
        vibration_outcome(r, baseline, detector, f"machine {s.machine_seed}")
        for r, s in zip(test_runs, test_sc, strict=True)
    ]
    report = print_report(outcomes, test_runs, chosen, len(test_m))
    if make_plot:
        example = next(
            r
            for r in test_runs
            if r.truth.label == label_bearing("BPFI") and r.truth.size == BEARING_SIZES[1]
        )
        out = out_dir / "demo_diagnostic_vibration.png"
        make_figure(out, cells, chosen, baseline, example, report.det, report.cm, report.order)
        print(f"\nFigure écrite : {out}")
    return DemoResult(chosen, outcomes, baseline, report)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore[union-attr]
    parser.add_argument(
        "--quick",
        action="store_true",
        help="3 machines d'apprentissage et 3 de test, une taille par défaut",
    )
    parser.add_argument("--workers", type=int, default=8, help="processus de simulation")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    run_demo(quick=args.quick, workers=args.workers)


if __name__ == "__main__":
    main()
