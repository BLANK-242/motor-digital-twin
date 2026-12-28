"""Démo — SIMULATION LOGICIELLE : analyse d'enveloppe d'un défaut de roulement (bague extérieure).

Chaîne simulée : accélération d'un rotor balourdé (motor_twin.models.vibration_faults)
+ chocs périodiques à la fréquence BPFO qui excitent une résonance structurale
→ [filtre anti-repliement Butterworth] → échantillonnage à fe = 12 kHz → bruit → CAN
→ spectre simple, signal filtré passe-bande, spectre d'enveloppe (fenêtre de Hann).

Idée : dans le spectre simple, la raie 1× du balourd domine et le défaut se cache dans le bruit.
Le passe-bande autour de la résonance isole les chocs ; l'enveloppe (Hilbert) les démodule ;
le spectre d'enveloppe montre une raie à BPFO et à ses harmoniques.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION : la géométrie du roulement est
illustrative, PAS une fiche technique (aucun roulement réel).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_enveloppe.py
La figure est écrite dans outputs/demo_enveloppe.png.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

from motor_twin.acquisition.chain import AcquisitionChain, Adc, AntiAliasingFilter
from motor_twin.models.vibration import ILLUSTRATIVE_PARAMS
from motor_twin.models.vibration_faults import bearing_impacts, unbalance_acceleration
from motor_twin.signal.bearing import BearingGeometry, fault_frequencies
from motor_twin.signal.envelope import envelope, envelope_spectrum
from motor_twin.signal.indicators import kurtosis, line_amplitude
from motor_twin.signal.spectrum import single_sided_spectrum

# --- Illustrative settings (chosen, not datasheet values) -------------------------------
FR = 25.0  # rotation frequency fr (Hz), i.e. 1500 tr/min
# Illustrative bearing geometry: géométrie illustrative, pas de fiche technique.
GEOMETRY = BearingGeometry(n_balls=7, ball_diameter=8.0, pitch_diameter=40.0, contact_angle_deg=0.0)
FE = 12_000.0  # sampling frequency fe (Hz), as the CWRU 12 kHz records
FS_ANALOG = 120_000.0  # fine grid (Hz) standing for continuous time: M = 10, >= 20*fc
FILTER_CUTOFF = 5_000.0  # anti-aliasing cutoff fc (Hz), < fe/2
FILTER_ORDER = 4  # Butterworth order n
F_RES = 3_200.0  # structural resonance excited by the impacts (Hz)
ZETA_RES = 0.05  # damping ratio of that resonance (-)
A_IMPACT = 0.5  # nominal impact amplitude (m/s^2)
SLIP_JITTER = 0.01  # random slip, standard deviation as a fraction of the period (-)
BAND = (2_200.0, 4_200.0)  # envelope band-pass around F_RES (Hz)
NOISE_RMS = 0.2  # measurement noise, RMS (m/s^2)
ADC_BITS = 16  # ADC resolution (bits)
ADC_FULL_SCALE = 5.0  # ADC range ±5 m/s^2
T_TRANSIENT = 0.1  # s discarded (start-up of the filter); 0.1 s = 7 periods of BPFO
T_WINDOW = 2.0  # s analysed: delta_f = 1/T_WINDOW = 0.5 Hz, BPFO = 70 Hz is on a bin
SEED = 18
# ----------------------------------------------------------------------------------------

AA_FILTER = AntiAliasingFilter(FILTER_CUTOFF, FILTER_ORDER)
CHAIN = AcquisitionChain(
    FE, aa_filter=AA_FILTER, adc=Adc(ADC_BITS, -ADC_FULL_SCALE, ADC_FULL_SCALE), noise_rms=NOISE_RMS
)
BPFO = fault_frequencies(GEOMETRY, FR).bpfo  # Hz


@dataclass(frozen=True)
class Comparison:
    """One quantity: theory vs simulation (theory is NaN when there is no closed form)."""

    label: str
    unit: str
    theory: float
    simulated: float

    @property
    def gap(self) -> float:
        return self.simulated - self.theory

    @property
    def rel_gap(self) -> float:
        return self.gap / abs(self.theory) if self.theory != 0 else float("nan")


@dataclass(frozen=True)
class DemoResult:
    bpfo: Comparison  # frequency of the largest envelope line (Hz)
    bpfo_2x: Comparison  # frequency of the line near 2 x BPFO (Hz)
    kurtosis_healthy: Comparison  # kurtosis of the band-passed signal, healthy
    kurtosis_faulty: Comparison  # kurtosis of the band-passed signal, with the fault
    kurtosis_raw_healthy: float  # kurtosis of the raw samples, healthy
    kurtosis_raw_faulty: float  # kurtosis of the raw samples, with the fault
    line_over_floor: float  # envelope line at BPFO / median envelope spectrum (-)
    plain_line_over_1x: float  # plain-spectrum line at BPFO / 1x line (-)
    delta_f: float  # frequency resolution (Hz)
    figure: Path | None

    @property
    def comparisons(self) -> tuple[Comparison, ...]:
        return self.bpfo, self.bpfo_2x, self.kurtosis_healthy, self.kurtosis_faulty


def analog_signals() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """'Analog' acceleration (m/s^2) on the fine grid: (t, healthy, faulty)."""
    n_total = round((T_TRANSIENT + T_WINDOW) * FS_ANALOG)
    t = np.arange(n_total) / FS_ANALOG
    healthy = unbalance_acceleration(t, ILLUSTRATIVE_PARAMS, FR)
    impacts = bearing_impacts(t, BPFO, A_IMPACT, F_RES, ZETA_RES, jitter=SLIP_JITTER, rng=SEED)
    return t, healthy, healthy + impacts


def acquire(x_fine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Run the chain (same seed: same noise for both records), drop the transient."""
    res = CHAIN.acquire(x_fine, FS_ANALOG, rng=SEED)
    return res.x[round(T_TRANSIENT * FE) :]


def band_passed(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zero-phase band-pass around the resonance (m/s^2); same filter as the envelope."""
    sos = butter(4, BAND, btype="bandpass", output="sos", fs=FE)
    return np.asarray(sosfiltfilt(sos, x), dtype=float)


def _largest_line(f: NDArray[np.float64], amp: NDArray[np.float64], f0: float, tol: float) -> float:
    """Frequency of the largest bin within ± tol of f0."""
    sel = np.abs(f - f0) <= tol
    return float(f[sel][int(np.argmax(amp[sel]))])


def _figure(x_h: NDArray[np.float64], x_f: NDArray[np.float64], res: DemoResult, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f_hp, a_hp = single_sided_spectrum(x_h, FE, "hann")
    f_fp, a_fp = single_sided_spectrum(x_f, FE, "hann")
    f_he, a_he = envelope_spectrum(x_h, FE, BAND)
    f_fe, a_fe = envelope_spectrum(x_f, FE, BAND)
    bp_h, bp_f = band_passed(x_h), band_passed(x_f)
    env_f = envelope(x_f, FE, BAND)
    t = np.arange(x_f.size) / FE

    fig = plt.figure(figsize=(10, 11), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 0.9, 1])
    ax_a1, ax_a2 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_b, ax_c = fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, :])
    box = {"fc": "white", "ec": "0.6", "lw": 0.6, "boxstyle": "round,pad=0.3"}
    grey, blue = "0.6", "C0"

    # (a) plain spectrum: whole band, then zoom on the low frequencies
    ax_a1.semilogy(f_hp, a_hp, lw=0.6, color=grey, label="sain")
    ax_a1.semilogy(f_fp, a_fp, lw=0.6, color=blue, alpha=0.8, label="avec défaut")
    ax_a1.axvspan(*BAND, color="C1", alpha=0.15)
    ax_a1.text(
        0.5 * sum(BAND), 3.0e-1, "bande\nd'analyse", ha="center", va="top", fontsize=8,
        color="C1",
    )  # fmt: skip
    ax_a1.set_xlim(0, FE / 2)
    ax_a1.set_ylim(3e-4, 0.5)
    ax_a1.set_xlabel("Fréquence (Hz)")
    ax_a1.set_ylabel("amplitude crête (m/s², log)")
    ax_a1.set_title("(a) Spectre simple, 0 – fe/2", loc="left", fontsize=10)
    ax_a1.legend(loc="upper right", fontsize=8)

    ax_a2.semilogy(f_hp, a_hp, lw=0.8, color=grey, label="sain")
    ax_a2.semilogy(f_fp, a_fp, lw=0.8, color=blue, alpha=0.8, label="avec défaut")
    ax_a2.axvline(BPFO, color="C3", ls="--", lw=1.0)
    ax_a2.annotate(
        f"BPFO = {BPFO:g} Hz :\nraie noyée dans le bruit",
        xy=(BPFO, 0.5 * (a_fp[round(BPFO / (f_fp[1] - f_fp[0]))] + 1e-3)),
        xytext=(0.5, 0.88),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
        va="top",
    )
    ax_a2.annotate("1× fr", xy=(FR, line_amplitude(f_fp, a_fp, FR, 1.0)), xytext=(FR + 6, 0.06),
                   fontsize=8.5, arrowprops={"arrowstyle": "->", "color": "0.3"})  # fmt: skip
    ax_a2.set_xlim(0, 300)
    ax_a2.set_ylim(3e-4, 0.5)
    ax_a2.set_xlabel(f"Fréquence (Hz) — fr = {FR:g} Hz, Δf = {res.delta_f:g} Hz")
    ax_a2.set_ylabel("amplitude crête (m/s², log)")
    ax_a2.set_title("(a') Zoom 0 – 300 Hz", loc="left", fontsize=10)

    # (b) band-passed time signal
    window = (t >= 0.0) & (t < 0.1)
    ax_b.plot(t[window] * 1e3, bp_h[window], lw=0.7, color=grey, label="sain (filtré)")
    ax_b.plot(t[window] * 1e3, bp_f[window], lw=0.8, color=blue, label="avec défaut (filtré)")
    ax_b.plot(t[window] * 1e3, env_f[window], lw=1.4, color="C1", label="enveloppe (Hilbert)")
    for k in range(int(0.1 * BPFO) + 1):
        ax_b.axvline(1e3 * k / BPFO, color="C3", ls=":", lw=0.8)
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel(f"Temps (ms) — pointillés : période nominale 1/BPFO = {1e3 / BPFO:.1f} ms")
    ax_b.set_ylabel("accélération (m/s²)")
    ax_b.set_title(
        f"(b) Signal passe-bande {BAND[0]:g} – {BAND[1]:g} Hz (autour de la résonance)",
        loc="left",
        fontsize=10,
    )
    ax_b.legend(loc="upper right", fontsize=8, ncol=3)

    # (c) envelope spectrum
    ax_c.plot(f_he, a_he, lw=0.8, color=grey, label="sain")
    ax_c.plot(f_fe, a_fe, lw=0.9, color=blue, label="avec défaut")
    top = float(np.max(a_fe[(f_fe > 5) & (f_fe < 400)]))
    for k in (1, 2, 3, 4, 5):
        ax_c.axvline(k * BPFO, color="C3", ls="--", lw=0.9, alpha=0.8)
        ax_c.text(k * BPFO + 3, 0.97 * top, f"{k}×BPFO" if k > 1 else "BPFO", color="C3",
                  fontsize=8.5, va="top")  # fmt: skip
    ax_c.annotate(
        f"raie à {res.bpfo.simulated:g} Hz\n(théorie {res.bpfo.theory:g} Hz)\n"
        f"= {res.line_over_floor:.0f} × la médiane",
        xy=(BPFO, line_amplitude(f_fe, a_fe, BPFO, 1.0)),
        xytext=(0.365, 0.45),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_c.set_xlim(0, 400)
    ax_c.set_ylim(0, 1.1 * top)
    ax_c.set_xlabel(f"Fréquence (Hz) — Δf = {res.delta_f:g} Hz")
    ax_c.set_ylabel("amplitude crête de l'enveloppe (m/s²)")
    ax_c.set_title("(c) Spectre d'enveloppe : le défaut est visible", loc="left", fontsize=10)
    ax_c.legend(loc="upper left", fontsize=8)

    for ax in (ax_a1, ax_a2, ax_b, ax_c):
        ax.grid(alpha=0.3, which="both" if ax in (ax_a1, ax_a2) else "major")
    fig.suptitle(
        "Simulation logicielle — paramètres choisis pour l'illustration "
        "(géométrie illustrative, pas de fiche technique)\n"
        f"fe = {FE:g} Hz · filtre : Butterworth ordre {FILTER_ORDER}, fc = {FILTER_CUTOFF:g} Hz · "
        f"CAN {ADC_BITS} bits sur ±{ADC_FULL_SCALE:g} m/s² · bruit {NOISE_RMS:g} m/s² eff. · "
        f"fenêtre de Hann sur {T_WINDOW:g} s · amplitudes crête",
        fontsize=9,
        color="0.35",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    _, fine_h, fine_f = analog_signals()
    x_h, x_f = acquire(fine_h), acquire(fine_f)

    f_e, a_e = envelope_spectrum(x_f, FE, BAND)
    df = float(f_e[1] - f_e[0])
    floor = (f_e > 5.0) & (f_e < 600.0)  # excludes the very low bins (envelope drift)
    f_p, a_p = single_sided_spectrum(x_f, FE, "hann")
    result = DemoResult(
        bpfo=Comparison(
            "fréquence BPFO (raie max de l'enveloppe)",
            "Hz",
            BPFO,
            float(f_e[floor][int(np.argmax(a_e[floor]))]),
        ),
        bpfo_2x=Comparison(
            "fréquence 2×BPFO (raie voisine)",
            "Hz",
            2 * BPFO,
            _largest_line(f_e, a_e, 2 * BPFO, 3 * df),
        ),
        kurtosis_healthy=Comparison(
            "kurtosis passe-bande, sain (bruit gaussien)", "-", 3.0, kurtosis(band_passed(x_h))
        ),
        kurtosis_faulty=Comparison(
            "kurtosis passe-bande, avec défaut", "-", float("nan"), kurtosis(band_passed(x_f))
        ),
        kurtosis_raw_healthy=kurtosis(x_h),
        kurtosis_raw_faulty=kurtosis(x_f),
        line_over_floor=line_amplitude(f_e, a_e, BPFO, df) / float(np.median(a_e[floor])),
        plain_line_over_1x=line_amplitude(f_p, a_p, BPFO, df) / line_amplitude(f_p, a_p, FR, df),
        delta_f=df,
        figure=None,
    )
    if make_figure:
        result = replace(result, figure=_figure(x_h, x_f, result, out_dir / "demo_enveloppe.png"))
    return result


def main() -> None:
    # Windows consoles default to cp1252, which cannot print Δ or ×: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("SIMULATION LOGICIELLE — paramètres illustratifs")
    print(
        f"fe = {FE:g} Hz, filtre Butterworth ordre {FILTER_ORDER} fc = {FILTER_CUTOFF:g} Hz, "
        f"fr = {FR:g} Hz, résonance {F_RES:g} Hz, bande {BAND[0]:g}–{BAND[1]:g} Hz, "
        f"Δf = {res.delta_f:g} Hz"
    )
    print(
        f"Roulement : géométrie illustrative, pas de fiche technique "
        f"(N_b = {GEOMETRY.n_balls}, d = {GEOMETRY.ball_diameter:g}, "
        f"D = {GEOMETRY.pitch_diameter:g}, φ = {GEOMETRY.contact_angle_deg:g}°)\n"
    )
    print(
        f"{'grandeur':<46}{'unité':>6}{'théorie':>10}{'simulé':>10}{'écart':>9}{'écart rel.':>12}"
    )
    for c in res.comparisons:
        theory = "—" if np.isnan(c.theory) else f"{c.theory:.5g}"
        gap = "—" if np.isnan(c.theory) else f"{c.gap:.3g}"
        rel = "—" if np.isnan(c.theory) else f"{c.rel_gap:.2%}"
        print(f"{c.label:<46}{c.unit:>6}{theory:>10}{c.simulated:>10.5g}{gap:>9}{rel:>12}")
    ok = abs(res.bpfo.simulated - BPFO) <= res.delta_f
    print(f"\nLa raie max de l'enveloppe tombe à BPFO (±Δf) : {'oui' if ok else 'NON'}")
    print(
        f"Kurtosis des échantillons bruts : sain {res.kurtosis_raw_healthy:.2f}, "
        f"avec défaut {res.kurtosis_raw_faulty:.2f} (peu sensible hors bande)"
    )
    print(
        f"Spectre simple : raie à BPFO = {res.plain_line_over_1x:.1%} de la raie 1× ; "
        f"spectre d'enveloppe : raie BPFO = {res.line_over_floor:.0f} × la médiane"
    )
    if res.figure:
        print(f"Figure : {res.figure}")


if __name__ == "__main__":
    main()
