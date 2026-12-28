"""Démo — SIMULATION LOGICIELLE : diagnostic des voies lentes.

Protocole (spec §7.0 D5, 7.6) :
  1. des machines simulées distinctes (jumeau recalé chacune), réparties
     en machines d'ENTRAÎNEMENT et de TEST avant tout réglage ;
  2. par machine : statistiques saines (μ, σ) sur ses essais de calibrage, puis essais sains et
     essais avec défaut (catalogue : machine, capteur courant/vitesse/sondes, blocage, saturation,
     bruit) ;
  3. courbe ROC sur les machines d'entraînement seulement (k × T_p), choix de (k, T_p) par la règle
     « zéro fausse alarme, puis meilleure détection, puis plus petit délai médian » ; seuils
     GELÉS dans outputs/seuils_diagnostic.json ;
  4. évaluation sur les machines de test avec les seuils gelés ;
  5. signatures empiriques comparées au tableau attendu D3, et cas limites connus.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (aucune fiche technique, sauf mention).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_diagnostic.py [--quick]
Les figures et le JSON sont écrits dans outputs/.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Hashable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from motor_twin.diagnosis.detector import PersistentDetector
from motor_twin.diagnosis.evaluation import (
    NON_COMMITTAL,
    ConfusionMatrix,
    Rate,
    RocPoint,
    choose_operating_point,
    clopper_pearson_upper,
    confusion_matrix,
    delay_stats,
    detection_by_group,
    detection_probability,
    false_alarm_stats,
    roc_grid,
    wrong_attribution,
)
from motor_twin.diagnosis.isolation import (
    diagnose_slow,
    prepare_slow_run,
    residual_reports,
    score_slow_run,
)
from motor_twin.diagnosis.pipeline import (
    MachineData,
    build_machine_dataset_from_args,
    simulate_slow_run,
)
from motor_twin.diagnosis.runs import GroundTruth, RunOutcome
from motor_twin.diagnosis.scenarios import FaultSpec, family_of, fault_spec, size_bin_of

TITLE = "Simulation logicielle — paramètres illustratifs"


@dataclass(frozen=True)
class Config:
    train_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    n_calibration: int
    n_healthy_train: int
    n_healthy_test: int
    reps_train: int
    reps_test: int
    spec_step: int
    workers: int
    label: str = "complet"  # "complet" or "rapide" (kept by dataclasses.replace)
    plant_cooling: tuple[float, float] | None = None  # robustness: plant c ~ U(lo, hi)


# Confirmatory test machines 207-209, never seen. Earlier evaluations (rerun them with
# --test-seeds, they are labelled EXPLORATOIRE): 201-203 with the first method (constant R,
# pooled sigma) and 204-206 with the second (its speed-cooling coefficient sat at its bound).
FULL = Config((101, 102, 103), (207, 208, 209), 6, 6, 10, 1, 2, 1, 4)
# Same calibration as FULL (6 runs: the random-effects sigma needs >= 3), fewer runs elsewhere.
QUICK = Config((101,), (201,), 6, 1, 1, 1, 1, 15, 2, "rapide")
METHOD = (
    "jumeau avec R(T), refroidissement fonction de la vitesse et pertes k_ω·ω² (règle de recalage "
    "gelée, repli si butée), σ à effets aléatoires (borne à 95 %), méthode du 2026-12-21"
)


def status_of(cfg: Config) -> str:
    """« confirmatoire » on the frozen test machines, « exploratoire » on any other set,
    « rapide » for the smoke-test configuration."""
    if cfg.plant_cooling is not None:  # robustness study: always exploratory, even quick
        return "exploratoire"
    if cfg.label == "rapide":
        return "rapide"
    return "confirmatoire" if cfg.test_seeds == FULL.test_seeds else "exploratoire"


# --- data ----------------------------------------------------------------------------------


def build_data(cfg: Config) -> tuple[list[MachineData], list[MachineData]]:
    """Machines of the two splits, built in parallel (one process per machine)."""
    tasks = [
        (
            s,
            cfg.n_calibration,
            cfg.n_healthy_train,
            cfg.reps_train,
            cfg.spec_step,
            f"E{s}",
            cfg.plant_cooling,
        )
        for s in cfg.train_seeds
    ] + [
        (
            s,
            cfg.n_calibration,
            cfg.n_healthy_test,
            cfg.reps_test,
            cfg.spec_step,
            f"T{s}",
            cfg.plant_cooling,
        )
        for s in cfg.test_seeds
    ]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        data = list(pool.map(build_machine_dataset_from_args, tasks))
    return data[: len(cfg.train_seeds)], data[len(cfg.train_seeds) :]


def score_all(machines: list[MachineData], detector: PersistentDetector) -> list[RunOutcome]:
    out: list[RunOutcome] = []
    for md in machines:
        for prep in md.healthy + md.faults:
            out.append(score_slow_run(prep, md.cm.calibration, detector, md.cm.machine.name))
    return out


# --- printing helpers ------------------------------------------------------------------------
def fmt_rate(r: Rate) -> str:
    return f"{r.value:.2f} [{r.low:.2f}–{r.high:.2f}] {r.k}/{r.n}"


def roc_table(points: list[RocPoint], chosen: RocPoint) -> None:
    print(f"{'k':>4}{'T_p (s)':>9}{'détection':>12}{'fausses alarmes':>26}{'délai médian (s)':>20}")
    for p in points:
        mark = "  <- choisi" if p is chosen else ""
        delay = "—" if p.median_delay is None else f"{p.median_delay:.0f}"
        print(
            f"{p.k:>4g}{p.t_p:>9g}{p.detection.value:>12.3f}"
            f"{p.false_events:>8d} ev / {p.hours:>5.1f} h = {p.false_per_hour:>5.2f}/h"
            f"{delay:>14}{mark}"
        )


def detection_table(outcomes: list[RunOutcome]) -> None:
    def key(truth: GroundTruth) -> Hashable:
        return (family_of(truth), size_bin_of(truth))

    table = detection_by_group(outcomes, key)
    families = sorted({f for f, _ in table})  # type: ignore[misc]
    print(f"{'famille':<26}{'taille 1':^26}{'taille 2':^26}{'taille 3':^26}")
    for fam in families:
        cells = []
        for b in (1, 2, 3):
            r = table.get((fam, b)) or (table.get((fam, 0)) if b == 1 else None)
            cells.append(fmt_rate(r) if r else "—")
        print(f"{fam:<26}" + "".join(f"{c:^26}" for c in cells))


# --- empirical signatures --------------------------------------------------------------------
SIGNATURE_COLUMNS = ("r_i", "r_w", "r_T_mean", "r_Ts_mean", "r_T_A", "r_T_B", "d_AB")
COLUMN_LABELS = ("r_i", "r_ω", "r_T moy.", "r_T* moy.", "r_T,A", "r_T,B", "d_AB")


def _row(kind: str, channel: str | None = None, sign: int = 0):
    def pick(truth: GroundTruth) -> bool:
        if truth.kind != kind and not (
            kind == "offset|drift" and truth.kind in ("offset", "drift")
        ):
            return False
        if channel is not None and truth.channel != channel:
            return False
        if sign and (truth.size is None or np.sign(truth.size) != sign):
            return False
        return size_bin_of(truth) == 3

    return pick


# (label, selector, expected D3 cells in SIGNATURE_COLUMNS order)
SIGNATURE_ROWS = [
    ("surcharge c_L +40 %", _row("overload"), ("+", "−", "+", "0 (c)", "+", "+", "0")),
    ("frottement b +400 %", _row("friction"), ("+", "−", "+", "+ (c)", "+", "+", "0")),
    ("refroidissement +50 %", _row("cooling"), ("0 (c)", "0 (c)", "+", "+", "+", "+", "0")),
    (
        "capteur courant lit trop haut",
        _row("offset|drift", "current", +1),
        ("+", "0", "0", "−", "0", "0", "0"),
    ),
    (
        "capteur courant lit trop bas*",
        _row("offset|drift", "current", -1),
        ("−", "0", "0", "+", "0", "0", "0"),
    ),
    ("capteur vitesse (± 10 rad/s)", _row("offset", "speed"), ("0", "≠0", "0", "0", "0", "0", "0")),
    (
        "sonde T_A lit trop haut (+4 °C)",
        _row("offset|drift", "temp_a", +1),
        ("0", "0", "+ (moitié)", "+ (moitié)", "+", "0", "+"),
    ),
    (
        "sonde T_B lit trop haut (+4 °C)",
        _row("offset|drift", "temp_b", +1),
        ("0", "0", "+ (moitié)", "+ (moitié)", "0", "+", "−"),
    ),
]


def signature_table(machines: list[MachineData], det: PersistentDetector) -> None:
    """Empirical fraction of fault runs where each residual alarmed '+', '−' or '0' (from the
    onset on), next to the expected row of D3 (largest size bin only)."""
    counts: dict[str, dict[str, list[int]]] = {
        lab: {c: [0, 0, 0] for c in SIGNATURE_COLUMNS} for lab, _, _ in SIGNATURE_ROWS
    }
    n_runs: dict[str, int] = defaultdict(int)
    for md in machines:
        for prep in md.faults:
            for lab, pick, _ in SIGNATURE_ROWS:
                if pick(prep.truth):
                    n_runs[lab] += 1
                    reports = residual_reports(prep, det, after=prep.truth.onset_s)
                    for c in SIGNATURE_COLUMNS:
                        state = reports[c].state
                        counts[lab][c][{"+": 0, "−": 1, "0": 2}[state]] += 1
    head = "".join(f"{c:>15}" for c in COLUMN_LABELS)
    print(f"{'ligne (taille maximale)':<34}{'n':>3}{head}")
    print("   cellule observée = % de runs en alarme '+' / '−' / sans alarme '0'")
    for lab, _, expected in SIGNATURE_ROWS:
        n = n_runs[lab]
        if n == 0:
            print(f"{lab:<34}{0:>3}  (aucun run)")
            continue
        cells = ""
        for c in SIGNATURE_COLUMNS:
            p, m, z = (round(100 * v / n) for v in counts[lab][c])
            cells += f"{f'{p}/{m}/{z}':>15}"
        print(f"{lab:<34}{n:>3}{cells}")
        print(f"{'   attendu D3':<37}" + "".join(f"{e:>15}" for e in expected))


PAIR_CHANNELS = ("temp_a", "temp_b")  # the redundant winding probes


def misattribution_detail(outcomes: list[RunOutcome]) -> None:
    """Who is wrongly attributed (« indéterminé » and « incohérence capteurs » = abstentions),
    and the criterion: no wrong attribution for sensor faults on the temperature pair."""
    detail: Counter[tuple[str, str]] = Counter(
        (o.truth.label, o.diagnosis.label)
        for o in outcomes
        if o.truth.kind != "none"
        and o.detected
        and o.diagnosis.label != o.truth.label
        and o.diagnosis.label not in NON_COMMITTAL
    )
    if detail:
        print("  Détail (classe réelle → diagnostic : nombre d'essais) :")
        for (truth, label), count in sorted(detail.items()):
            print(f"    {truth} → {label} : {count}")
    injected = [o for o in outcomes if o.truth.channel in PAIR_CHANNELS]
    pair = [o for o in injected if o.detected]
    if not pair:
        return
    labels = Counter(o.diagnosis.label for o in pair)
    correct = sum(o.diagnosis.label == o.truth.label for o in pair)
    abstained = sum(labels[lab] for lab in NON_COMMITTAL)
    wrong = len(pair) - correct - abstained
    print(
        "Défauts de capteur sur la paire de sondes (critère : aucune mauvaise attribution ; "
        "« incohérence capteurs » = abstention, ce n'est pas une isolation réussie) : "
        f"{len(injected)} essais injectés, {len(pair)} détectés ; MAUVAISES ATTRIBUTIONS "
        f"{wrong}/{len(pair)} (borne supérieure unilatérale 95 % = "
        f"{clopper_pearson_upper(wrong, len(pair)):.3f}) ; isolation correcte {correct}/{len(pair)}"
        f" ; abstentions {abstained}/{len(pair)} (« {NON_COMMITTAL[0]} » "
        f"{labels[NON_COMMITTAL[0]]}, « {NON_COMMITTAL[1]} » {labels[NON_COMMITTAL[1]]})"
    )


# --- known limits ------------------------------------------------------------------------------
def known_limits(md: MachineData, det: PersistentDetector, n_seeds: int) -> None:
    cm = md.cm
    cases = [
        (
            "sonde ambiante −3 °C (jumeau croit à un air plus froid)",
            fault_spec("offset", "t_amb", -3.0),
            (),
        ),
        (
            "décalage commun +3 °C des deux sondes T_A et T_B",
            fault_spec("offset", "temp_a", 3.0),
            (fault_spec("offset", "temp_b", 3.0),),
        ),
    ]
    for text, spec, extra in cases:
        labels = []
        for s in range(n_seeds):
            run = simulate_slow_run(cm, spec, 90_000 + s, extra=extra)
            labels.append(diagnose_slow(run, cm.calibration, det, after=run.truth.onset_s).label)
        counts = {lab: labels.count(lab) for lab in sorted(set(labels))}
        print(f"  {text}\n    diagnostics sur {n_seeds} runs : {counts}")


# --- figures ---------------------------------------------------------------------------------
def figure_roc(points: list[RocPoint], chosen: RocPoint, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ks = sorted({p.k for p in points})
    markers = dict(zip(sorted({p.t_p for p in points}), "os^Dv", strict=False))
    cmap = plt.get_cmap("viridis")
    for p in points:
        color = cmap(ks.index(p.k) / max(1, len(ks) - 1))
        ax.scatter(
            p.false_per_hour,
            p.detection.value,
            color=color,
            marker=markers[p.t_p],
            s=55,
            edgecolor="k",
            linewidth=0.4,
        )
    ax.scatter(
        chosen.false_per_hour,
        chosen.detection.value,
        s=330,
        facecolor="none",
        edgecolor="C3",
        linewidth=2.2,
        label=f"point choisi : k = {chosen.k:g}, T_p = {chosen.t_p:g} s",
    )
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(-0.005, None)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Fausses alarmes par heure (machines d'entraînement, échelle symlog)")
    ax.set_ylabel("Probabilité de détection (runs avec défaut)")
    handles = [
        Line2D([], [], marker="o", ls="", color=cmap(i / max(1, len(ks) - 1)), label=f"k = {k:g}")
        for i, k in enumerate(ks)
    ] + [
        Line2D([], [], marker=m, ls="", color="0.4", label=f"T_p = {tp:g} s")
        for tp, m in markers.items()
    ]
    first = ax.legend(handles=handles, loc="lower right", fontsize=8, ncol=2)
    ax.add_artist(first)
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title(f"Courbe ROC sur l'entraînement\n{TITLE}", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def figure_confusion(cm: ConfusionMatrix, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals = cm.counts.sum(axis=1)
    rows = [i for i, tot in enumerate(totals) if tot > 0]
    cols = [j for j in range(len(cm.labels)) if cm.counts[:, j].sum() > 0 or j in rows]
    sub = cm.counts[np.ix_(rows, cols)]
    frac = sub / totals[rows][:, None]
    fig, ax = plt.subplots(
        figsize=(max(8.0, 1.25 * len(cols) + 3), max(5.5, 0.75 * len(rows) + 2.5))
    )
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(
        range(len(cols)), [_wrap(cm.labels[j]) for j in cols], rotation=40, ha="right", fontsize=8
    )
    ax.set_yticks(range(len(rows)), [_wrap(cm.labels[i]) for i in rows], fontsize=8)
    for a in range(len(rows)):
        for b in range(len(cols)):
            if sub[a, b]:
                ax.text(
                    b,
                    a,
                    str(sub[a, b]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if frac[a, b] > 0.55 else "black",
                )
    ax.set_xlabel("Diagnostic prédit")
    ax.set_ylabel("Cause réelle")
    fig.colorbar(im, ax=ax, label="fraction des runs de la ligne")
    ax.set_title(f"Matrice de confusion, machines de test (nombre de runs)\n{TITLE}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def _wrap(label: str) -> str:
    return label.replace(" (", "\n(").replace(", ", ",\n")


def figure_examples(md: MachineData, det: PersistentDetector, out: Path, n_cases: int = 5) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = md.cm
    cases: list[tuple[str, FaultSpec | None]] = [
        ("sain", None),
        ("surcharge c_L +40 %", fault_spec("overload", None, 0.4)),
        ("refroidissement R_th +50 %", fault_spec("cooling", None, 0.5)),
        ("dérive capteur courant (+1 A en 1 h)", fault_spec("drift", "current", 1.0)),
        ("décalage sonde T_A +4 °C", fault_spec("offset", "temp_a", 4.0)),
    ]
    cases = cases[:n_cases]
    rows = [
        ("Courant, vitesse", (("r_i", "r_i"), ("r_w", "r_ω"))),
        ("Température (moyenne des sondes)", (("r_T_mean", "r_T"), ("r_Ts_mean", "r_T*"))),
        (
            "Paire de sondes et jumeau",
            (("d_AB", "d_AB"), ("r_Ts_A", "r_T*,A"), ("r_Ts_B", "r_T*,B")),
        ),
    ]
    k = det.k
    fig, axes = plt.subplots(3, len(cases), figsize=(4.2 * len(cases), 9), sharex=True)
    for col, (name, spec) in enumerate(cases):
        run = simulate_slow_run(cm, spec, 777 + col, onset=1500.0 if spec else None)
        prep = prepare_slow_run(run, cm.calibration)
        diag = diagnose_slow(run, cm.calibration, det, after=run.truth.onset_s)
        hours = run.t / 3600.0
        for row, (_, series) in enumerate(rows):
            ax = axes[row, col]
            for idx, (key, label) in enumerate(series):
                ax.plot(
                    hours,
                    np.clip(prep.z[key], -15, 15),
                    lw=0.8,
                    color=f"C{idx + row * 2}",
                    label=label,
                )
            ax.axhspan(-k, k, color="0.88", zorder=0)
            ax.axhline(k, color="0.4", lw=0.8, ls="--")
            ax.axhline(-k, color="0.4", lw=0.8, ls="--")
            ax.set_ylim(-15, 15)
            if run.truth.onset_s is not None:
                ax.axvline(run.truth.onset_s / 3600.0, color="C3", ls=":", lw=1.2)
            if diag.t_alarm is not None:
                ax.axvline(diag.t_alarm / 3600.0, color="k", ls="-", lw=1.0)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left", fontsize=7, ncol=3)
            if col == 0:
                ax.set_ylabel(f"{rows[row][0]}\nrésidu normalisé z (sans unité)", fontsize=8)
        axes[0, col].set_title(f"{name}\n→ {diag.label}", fontsize=9)
        axes[2, col].set_xlabel("Temps (h)")
    fig.suptitle(
        f"{TITLE}\nz = (r − μ)/σ tronqué à ±15 ; bande grise : ±k (k = {k:g}, T_p = {det.t_p:g} s) ; "  # noqa: E501
        "pointillé rouge : début du défaut ; trait noir : première alarme persistante",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)


# --- main --------------------------------------------------------------------------------------
def run_demo(cfg: Config = FULL, out_dir: Path = Path("outputs")) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print(
        f"SIMULATION LOGICIELLE — paramètres illustratifs ({cfg.label}) — évaluation "
        f"{status_of(cfg).upper()}"
    )
    if status_of(cfg) == "exploratoire":
        print(
            "Ces machines de test ne sont pas celles de l'évaluation confirmatoire "
            f"{FULL.test_seeds} : résultat exploratoire, à ne pas regrouper avec elle."
        )
    print(f"Méthode : {METHOD}.")
    if cfg.plant_cooling is not None:
        lo, hi = cfg.plant_cooling
        print(
            f"ROBUSTESSE : coefficient de refroidissement du banc tiré U({lo:g} ; {hi:g}) par "
            "machine (sinon 0,3 = valeur nominale du jumeau)."
        )
    print(
        f"Machines d'entraînement : {len(cfg.train_seeds)} (graines {cfg.train_seeds}), "
        f"machines de test : {len(cfg.test_seeds)} (graines {cfg.test_seeds}) ; séparation faite "
        "AVANT tout réglage.\nChaque machine : tirage du banc simulé, sondes, recalage du jumeau, "
        f"calibrage sur {cfg.n_calibration} essais sains d'1 h ; essais d'1 h à 1 Hz.\n"
    )
    train, test = build_data(cfg)
    print(f"Génération des essais : {time.perf_counter() - start:.0f} s\n")

    def counts(ms: list[MachineData]) -> str:
        nf = sum(len(m.faults) for m in ms)
        nh = sum(len(m.healthy) for m in ms)
        return f"{nf} essais avec défaut, {nh} essais sains"

    print(f"Entraînement : {counts(train)} ; test : {counts(test)}")
    for md in train + test:
        c = md.cm.calibration
        m = md.cm.machine
        print(
            f"  {m.name}: μ_AB = {c.mu_ab:+.3f} °C, σ_AB = {c.sigma_ab:.3f} °C, U_AB = "
            f"{c.u_ab:.2f} °C, paire acceptée à la mise en service : {'oui' if c.pair_accepted else 'NON'}"  # noqa: E501
            f" ; σ(r_i) = {c.stats['r_i'].sigma:.3f} A, σ(r_ω) = {c.stats['r_w'].sigma:.2f} rad/s, "
            f"σ(r_T) = {c.stats['r_T_mean'].sigma:.2f} °C"
        )

    print("\n=== 1. ROC sur l'ENTRAÎNEMENT (grille k × T_p) ===")
    points = roc_grid(lambda det: score_all(train, det))
    chosen = choose_operating_point(points)
    roc_table(points, chosen)
    frozen = PersistentDetector(chosen.k, chosen.t_p)
    print(
        "Règle : parmi les couples sans aucune fausse alarme sur l'entraînement (essais sains et "
        "partie saine des essais avec défaut), meilleure détection, puis plus petit délai médian ; "
        "sinon plus faible taux de fausses alarmes."
    )
    print(f"SEUILS GELÉS : k = {chosen.k:g}, T_p = {chosen.t_p:g} s")
    thresholds = {
        "mention": "simulation logicielle, paramètres illustratifs",
        "k": chosen.k,
        "t_p_s": chosen.t_p,
        "regle": "zéro fausse alarme à l'entraînement, puis détection max, puis délai médian min",
        "machines_entrainement": list(cfg.train_seeds),
        "machines_test": list(cfg.test_seeds),
        "statut": status_of(cfg),
        "methode": METHOD,
        "c_banc_tire": list(cfg.plant_cooling) if cfg.plant_cooling else None,
        "roc_entrainement": [
            {
                "k": p.k,
                "t_p_s": p.t_p,
                "detection": p.detection.value,
                "fausses_alarmes": p.false_events,
                "heures": p.hours,
                "fausses_alarmes_par_heure": p.false_per_hour,
            }
            for p in points
        ],
    }
    json_path = out_dir / "seuils_diagnostic.json"
    json_path.write_text(json.dumps(thresholds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Seuils écrits dans {json_path}")

    print("\n=== 2. ÉVALUATION sur les machines de TEST (seuils gelés) ===")
    outcomes = score_all(test, frozen)
    faults = [o for o in outcomes if o.truth.kind != "none"]
    det_p = detection_probability(outcomes)
    fa = false_alarm_stats(outcomes)
    print(
        f"Essais avec défaut : {len(faults)} ; essais sains : {len(outcomes) - len(faults)} ; "
        f"exposition sans défaut : {fa.hours:.1f} h"
    )
    print(f"\nProbabilité de détection globale : {fmt_rate(det_p)}  (IC 95 % Clopper–Pearson)")
    print(
        "\nProbabilité de détection par famille et par taille (taille 1/2/3 = petite/moyenne/grande)"  # noqa: E501
    )
    detection_table(outcomes)
    print(
        f"\nFausses alarmes : {fa.events} en {fa.hours:.1f} h = {fa.per_hour:.3f} /h "
        f"[{fa.per_hour_low:.3f}–{fa.per_hour_high:.3f}] (IC 95 % de Garwood, hypothèse de Poisson)"
    )
    if fa.healthy_runs is not None:
        print(
            f"Fraction d'essais sains avec au moins une fausse alarme : {fmt_rate(fa.healthy_runs)}"
        )
    ds = delay_stats(outcomes)
    if ds is not None:
        print(
            f"Délai de détection (n = {ds.n} essais détectés) : médiane {ds.median:.0f} s "
            f"[{ds.median_low:.0f}–{ds.median_high:.0f}], 95e centile {ds.p95:.0f} s "
            f"[{ds.p95_low:.0f}–{ds.p95_high:.0f}] (bootstrap sur les essais, 2000 tirages, graine fixe)"  # noqa: E501
        )
    conf = confusion_matrix(outcomes)
    print("\nIsolation correcte par classe réelle (taux, IC bootstrap 95 %, n)")
    for lab, (rate, lo, hi, n) in sorted(conf.isolation.items()):
        print(f"  {lab:<46}{rate:>6.2f} [{lo:.2f}–{hi:.2f}]  n = {n}")
    for text, abstain in (
        ("« indéterminé » seul = abstention", (NON_COMMITTAL[0],)),
        ("« indéterminé » et « incohérence capteurs » = abstentions", NON_COMMITTAL),
    ):
        wrong, n, rate, upper = wrong_attribution(outcomes, abstain)
        print(
            f"Mauvaise attribution parmi les essais détectés ({text}) : {wrong}/{n} = {rate:.3f}, "
            f"borne supérieure unilatérale 95 % = {upper:.3f}"
        )
    misattribution_detail(outcomes)
    print(
        "Les IC supposent des essais indépendants ; la variabilité entre machines (peu de machines) "  # noqa: E501
        "n'y figure pas."
    )

    print("\n=== 3. SIGNATURES EMPIRIQUES (machines de test, seuils gelés) vs tableau D3 ===")
    signature_table(test, frozen)
    print(
        "* ligne symétrique non listée en D3 ; (c) = conditionnel dans D3 ; r_T moy. et r_T* moy. = moyennes des deux sondes."  # noqa: E501
    )

    print("\n=== 4. CAS LIMITES CONNUS (première machine de test) ===")
    known_limits(test[0], frozen, 1 if cfg.label == "rapide" else 3)
    print(
        "  Ces défauts ressemblent à un refroidissement dégradé ou échappent au jumeau : limite connue."  # noqa: E501
    )

    print("\n=== 5. FIGURES ===")
    paths = [
        out_dir / "diagnostic_roc.png",
        out_dir / "diagnostic_exemples.png",
        out_dir / "diagnostic_confusion.png",
    ]
    figure_roc(points, chosen, paths[0])
    figure_examples(test[0], frozen, paths[1], 3 if cfg.label == "rapide" else 5)
    figure_confusion(conf, paths[2])
    for p in paths:
        print(f"  {p}")
    print(f"\nDurée totale : {time.perf_counter() - start:.0f} s")
    return {"thresholds": thresholds, "outcomes": outcomes, "paths": paths}


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--quick", action="store_true", help="version réduite (moins d'essais)")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--test-seeds",
        type=int,
        nargs="+",
        help="graines des machines de test (défaut : 207 208 209, confirmatoire) ; tout autre "
        "jeu est marqué EXPLORATOIRE (machines déjà vues par une version antérieure)",
    )
    parser.add_argument(
        "--plant-cooling",
        type=float,
        nargs=2,
        metavar=("BAS", "HAUT"),
        help="robustesse (exploratoire) : coefficient de refroidissement du banc tiré "
        "uniformément entre BAS et HAUT pour chaque machine",
    )
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    if args.test_seeds:
        cfg = replace(cfg, test_seeds=tuple(args.test_seeds))
    if args.plant_cooling:
        lo, hi = args.plant_cooling
        if not 0.0 <= lo < hi <= 2.0:  # the twin's own search range for c is [0, 2]
            parser.error("--plant-cooling: il faut 0 <= BAS < HAUT <= 2")
        cfg = replace(cfg, plant_cooling=(lo, hi))
    run_demo(cfg, args.out)


if __name__ == "__main__":
    main()
