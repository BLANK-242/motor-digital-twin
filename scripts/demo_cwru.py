"""Démo — EXPÉRIENCE PHYSIQUE (données CWRU enregistrées par d'autres) : analyse d'enveloppe.

Données : Case Western Reserve University Bearing Data Center, accéléromètre côté entraînement
(DE), 0 hp, défauts de 0,007 in sur la bague extérieure (@6:00), la bague intérieure et une
bille, plus l'enregistrement sain (voir data/manifest.csv et data/README.md).
Traitement (notre code) : passe-bande autour de la résonance de structure, transformée de
Hilbert, spectre de l'enveloppe (amplitudes crête) ; les raies mesurées sont comparées aux
fréquences de défaut publiées par le site (multiples de la fréquence de rotation fr).

Le fichier sain 97.mat est échantillonné à 48 kHz (inféré des données, voir data/README.md) :
il est décimé d'un facteur 4 pour être comparé aux fichiers de défaut à 12 kHz.

Lancer depuis la racine du dépôt, une fois les fichiers téléchargés dans data/raw/cwru/ :
    uv run python scripts/demo_cwru.py
La figure est écrite dans outputs/demo_cwru.png.
"""

from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, decimate, sosfiltfilt

from motor_twin.data.cwru import CWRU_DE_BEARING, ManifestEntry, load_entry, load_manifest
from motor_twin.signal.envelope import envelope_spectrum
from motor_twin.signal.indicators import kurtosis, line_amplitude

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data" / "manifest.csv"
RAW_DIR = Path(os.environ.get("MOTOR_TWIN_CWRU_DIR", str(REPO / "data" / "raw" / "cwru")))

# --- Analysis settings (our choices; the frequencies come from the CWRU site) -------------
FE = 12_000.0  # analysis sampling frequency (Hz): the 12 kHz fault records' rate
BAND = (2_000.0, 4_000.0)  # band-pass (Hz) around the drive-end structural resonance (choice)
TOL = 0.02  # search window ±2 % around each expected fault frequency (bearing slip)
F_MAX = 400.0  # upper limit of the plotted envelope spectrum (Hz)
FAULTS = {  # manifest fault_location -> (label, key of the site's multiple in CWRU_DE_BEARING)
    "outer@6": ("BPFO", "bpfo_x"),
    "inner": ("BPFI", "bpfi_x"),
    "ball": ("BSF", "bsf_x"),
}
# -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LineResult:
    """One fault record: expected vs measured envelope line (accelerometer unit, peak)."""

    file: str
    fault: str  # BPFO, BPFI or BSF
    fr: float  # shaft frequency (Hz)
    f_expected: float  # site multiple × fr (Hz)
    f_measured: float  # largest envelope line within ±TOL of f_expected (Hz)
    amp_fault: float  # its peak amplitude
    amp_healthy: float  # healthy envelope amplitude at the same frequency
    kurt_fault: float  # kurtosis of the band-passed fault record (-)

    @property
    def rel_gap(self) -> float:
        return (self.f_measured - self.f_expected) / self.f_expected

    @property
    def ratio(self) -> float:
        return self.amp_fault / self.amp_healthy if self.amp_healthy > 0 else float("inf")

    @property
    def identified(self) -> bool:
        """Line within ±1 % of the site's frequency (slip) and well above the healthy level."""
        return abs(self.rel_gap) < 0.01 and self.ratio > 3.0


@dataclass(frozen=True)
class DemoResult:
    lines: tuple[LineResult, ...]
    kurt_healthy: float
    figure: Path | None


def _signal_12k(entry: ManifestEntry) -> tuple[NDArray[np.float64], float]:
    """Drive-end signal at 12 kHz (mean removed) and shaft frequency fr (Hz) of a record."""
    rec = load_entry(entry, RAW_DIR)
    x = rec.de - float(np.mean(rec.de))
    if entry.fs_hz == 48_000.0:
        x = np.asarray(decimate(x, 4, ftype="fir", zero_phase=True), dtype=float)
    elif entry.fs_hz != FE:
        raise ValueError(f"{entry.file}: unexpected fs {entry.fs_hz} Hz")
    rpm = rec.rpm if rec.rpm is not None else entry.rpm
    return x, rpm / 60.0


def _band_kurtosis(x: NDArray[np.float64]) -> float:
    sos = butter(4, BAND, btype="bandpass", output="sos", fs=FE)
    return kurtosis(sosfiltfilt(sos, x))


def _spectra() -> tuple[tuple, dict[str, tuple]]:
    # This demo uses the 0 hp recordings (healthy 97.mat, 0.007 in faults) only.
    entries = [e for e in load_manifest(MANIFEST) if e.split == "load0"]
    healthy = next(e for e in entries if e.fault_location == "none")
    xh, frh = _signal_12k(healthy)
    fh, ah = envelope_spectrum(xh, FE, BAND)
    faults: dict[str, tuple] = {}
    for entry in entries:
        if entry.fault_location in FAULTS and entry.fault_size_in == 0.007:
            x, fr = _signal_12k(entry)
            f, a = envelope_spectrum(x, FE, BAND)
            faults[entry.fault_location] = (entry, x, fr, f, a)
    return (healthy, xh, frh, fh, ah), faults


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    (_, xh, _, fh, ah), faults = _spectra()
    lines = []
    for location, (entry, x, fr, f, a) in faults.items():
        label, key = FAULTS[location]
        f_exp = CWRU_DE_BEARING[key] * fr
        window = (f >= f_exp * (1 - TOL)) & (f <= f_exp * (1 + TOL))
        i = int(np.argmax(np.where(window, a, -np.inf)))
        df = max(float(f[1] - f[0]), float(fh[1] - fh[0]))
        lines.append(
            LineResult(
                file=entry.file,
                fault=label,
                fr=fr,
                f_expected=f_exp,
                f_measured=float(f[i]),
                amp_fault=float(a[i]),
                amp_healthy=line_amplitude(fh, ah, float(f[i]), df),
                kurt_fault=_band_kurtosis(x),
            )
        )
    result = DemoResult(tuple(lines), _band_kurtosis(xh), None)
    if make_figure:
        result = replace(result, figure=_figure(result, fh, ah, faults, out_dir / "demo_cwru.png"))
    return result


def _figure(result: DemoResult, fh, ah, faults, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {
        "outer@6": "(a) Bague extérieure (@6:00), 0,007 in",
        "inner": "(b) Bague intérieure, 0,007 in",
        "ball": "(c) Bille, 0,007 in",
    }
    by_fault = {r.fault: r for r in result.lines}
    ordered = [loc for loc in FAULTS if loc in faults]  # outer race, inner race, ball
    fig, axes = plt.subplots(len(ordered), 1, figsize=(9, 2.9 * len(ordered)), sharex=True)
    axes = np.atleast_1d(axes)
    box = {"fc": "white", "ec": "0.6", "lw": 0.6, "boxstyle": "round,pad=0.3"}
    for ax, location in zip(axes, ordered, strict=True):
        entry, _, _, f, a = faults[location]
        label = FAULTS[location][0]
        r = by_fault[label]
        ax.plot(fh, ah, color="0.6", lw=0.9, label="sain (97.mat, décimé à 12 kHz)")
        ax.plot(f, a, color="C0", lw=1.0, label="avec défaut (fichier dans le titre)")
        for k in (1, 2, 3):
            if k * r.f_expected < F_MAX:
                ax.axvline(k * r.f_expected, color="C3", ls="--", lw=0.8)
                ax.text(
                    k * r.f_expected + 3,
                    0.93,
                    f"{k}×{label}" if k > 1 else label,
                    transform=ax.get_xaxis_transform(),
                    color="C3",
                    fontsize=8,
                )
        ax.annotate(
            f"mesuré {r.f_measured:.1f} Hz (site : {r.f_expected:.1f} Hz, écart {r.rel_gap:+.1%})\n"
            f"raie {r.amp_fault:.3f}, sain {r.amp_healthy:.3f} : × {r.ratio:.1f}"
            + ("" if r.identified else "\nnon identifié de façon fiable"),
            xy=(r.f_measured, r.amp_fault),
            xytext=(0.62, 0.66),
            textcoords="axes fraction",
            fontsize=8.5,
            bbox=box,
            arrowprops={"arrowstyle": "->", "color": "0.3"},
        )
        ax.set_title(f"{titles[location]} — {entry.file}", loc="left", fontsize=10)
        ax.set_ylabel("enveloppe, crête")
        ax.set_xlim(0, F_MAX)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
    )
    axes[-1].set_xlabel(f"Fréquence (Hz) — fr ≈ {result.lines[0].fr:.2f} Hz")
    fig.suptitle(
        "Expérience physique (données CWRU enregistrées par d'autres) — notre analyse d'enveloppe\n"
        f"accéléromètre côté entraînement, 0 hp, fe = {FE:g} Hz, passe-bande "
        f"{BAND[0]:g}–{BAND[1]:g} Hz ; fréquences de défaut : multiples publiés par le site",
        fontsize=9,
        color="0.35",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    # Windows consoles default to cp1252, which cannot print × or Δ: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("EXPÉRIENCE PHYSIQUE (données CWRU enregistrées par d'autres) — notre traitement")
    print(f"passe-bande {BAND[0]:g}–{BAND[1]:g} Hz, fe = {FE:g} Hz, recherche à ±{TOL:.0%}\n")
    header = (
        f"{'fichier':<9}{'défaut':<7}{'attendu (Hz)':>13}{'mesuré (Hz)':>13}{'écart':>8}"
        f"{'raie':>8}{'sain':>8}{'rapport':>9}{'kurtosis':>10}{'identifié':>11}"
    )
    print(header)
    for r in res.lines:
        print(
            f"{r.file:<9}{r.fault:<7}{r.f_expected:>13.1f}{r.f_measured:>13.1f}{r.rel_gap:>8.1%}"
            f"{r.amp_fault:>8.3f}{r.amp_healthy:>8.3f}{r.ratio:>9.1f}{r.kurt_fault:>10.2f}"
            f"{'oui' if r.identified else 'non':>11}"
        )
    print(f"\nKurtosis passe-bande de l'enregistrement sain : {res.kurt_healthy:.2f}")
    print("Règle « identifié » : raie à moins de 1 % de la fréquence du site et plus de 3 fois")
    print("le niveau sain au même endroit. Une raie maximale au bord de la fenêtre de ±2 % ne")
    print("prouve rien : le défaut correspondant n'est pas identifié de façon fiable.")
    if res.figure:
        print(f"Figure : {res.figure}")


if __name__ == "__main__":
    main()
