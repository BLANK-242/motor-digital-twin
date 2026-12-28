"""Démo — SIMULATION LOGICIELLE : quantification, bruit analogique et saturation du CAN.

Chaîne simulée : sinusoïde (vitesse vibratoire, mm/s) → échantillonnage à fe → bruit analogique
→ CAN sur N bits (motor_twin.acquisition.chain) → RSB mesuré comparé à la théorie.

Théorie (RSB d'une sinusoïde d'amplitude A, CAN de pas q = 2·FS / 2^N) :
    quantification seule : RSB = 6.02·N + 1.76 + 20·log10(A/FS)   (dB)
    avec bruit analogique : RSB = 10·log10((A²/2) / (q²/12 + σ²))  (dB)
Au-delà d'environ 8 bits, c'est le bruit analogique σ, et non le CAN, qui limite le RSB.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (aucune fiche technique).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_quantification.py
La figure est écrite dans outputs/demo_quantification.png.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from motor_twin.acquisition.chain import AcquisitionChain, Adc
from motor_twin.acquisition.sampling import quantization_snr_db, snr_db

# --- Illustrative settings (chosen, not datasheet values) -------------------------------
FS_ADC = 2.0  # ADC half range FS: range ±2 mm/s
FE = 1_000.0  # sampling frequency fe (Hz); fs_analog = fe (no filter, M = 1)
F_SIGNAL = 23.7  # sine frequency (Hz), not locked to fe (avoids a periodic quantization error)
DURATION = 10.0  # s -> 10 000 samples
AMPLITUDE = 0.99 * FS_ADC  # sine peak amplitude A (mm/s), just below full scale
NOISE_RMS = 0.005  # analog noise sigma, RMS (mm/s)
BITS = tuple(range(4, 17, 2))  # N = 4, 6, ..., 16
SAT_AMPLITUDE = 1.25 * FS_ADC  # over-range sine of the saturation case (mm/s)
SAT_BITS = 12
SEED = 18
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SnrRow:
    """SNR (dB) for one number of bits: quantization only, then with analog noise."""

    n_bits: int
    q: float  # quantization step (mm/s)
    theory_quant: float
    sim_quant: float
    theory_noise: float
    sim_noise: float

    @property
    def gap_quant(self) -> float:
        return self.sim_quant - self.theory_quant

    @property
    def gap_noise(self) -> float:
        return self.sim_noise - self.theory_noise


@dataclass(frozen=True)
class DemoResult:
    rows: tuple[SnrRow, ...]
    crossover_bits: float  # N where q²/12 = sigma² (not an integer)
    sat_fraction_theory: float
    sat_fraction_sim: float
    figure: Path | None


def _sine(amplitude: float) -> np.ndarray:
    t = np.arange(round(DURATION * FE)) / FE
    return amplitude * np.sin(2.0 * np.pi * F_SIGNAL * t)


def _snr_row(n_bits: int, x: np.ndarray, rng: np.random.Generator) -> SnrRow:
    adc = Adc(n_bits, -FS_ADC, FS_ADC)
    ideal = AcquisitionChain(FE, adc=adc).acquire(x, FE)
    noisy = AcquisitionChain(FE, adc=adc, noise_rms=NOISE_RMS).acquire(x, FE, rng=rng)
    return SnrRow(
        n_bits=n_bits,
        q=adc.q,
        theory_quant=quantization_snr_db(n_bits) + 20.0 * np.log10(AMPLITUDE / FS_ADC),
        sim_quant=snr_db(ideal.x_sampled, ideal.x),
        theory_noise=float(
            10.0 * np.log10((AMPLITUDE**2 / 2.0) / (adc.q**2 / 12.0 + NOISE_RMS**2))
        ),
        sim_noise=snr_db(noisy.x_sampled, noisy.x),
    )


def _figure(rows: tuple[SnrRow, ...], result: DemoResult, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9, 8.5))
    box = {"fc": "white", "ec": "0.6", "lw": 0.6, "boxstyle": "round,pad=0.3"}
    n = np.array([r.n_bits for r in rows])
    ax_a.plot(
        n, [r.theory_quant for r in rows], "-", color="C0", label="théorie, quantification seule"
    )
    ax_a.plot(
        n, [r.sim_quant for r in rows], "o", color="C0", label="simulation, quantification seule"
    )
    ax_a.plot(
        n,
        [r.theory_noise for r in rows],
        "--",
        color="C1",
        label=f"théorie, avec bruit analogique (σ = {NOISE_RMS:g} mm/s)",
    )
    ax_a.plot(n, [r.sim_noise for r in rows], "s", color="C1", label="simulation, avec bruit")
    ax_a.axvline(result.crossover_bits, color="0.5", ls=":", lw=1.0)
    ax_a.annotate(
        f"q²/12 = σ² pour N ≈ {result.crossover_bits:.1f} bits :\n"
        "au-delà, le bruit analogique limite le RSB",
        # At the crossover q²/12 = σ², so the error power is 2σ².
        xy=(
            result.crossover_bits,
            10.0 * np.log10((AMPLITUDE**2 / 2.0) / (2.0 * NOISE_RMS**2)),
        ),
        xytext=(0.52, 0.2),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_a.set_xlabel("Nombre de bits N du CAN")
    ax_a.set_ylabel("RSB (dB)")
    ax_a.set_xticks(n)
    ax_a.set_title(
        f"(a) RSB d'une sinusoïde d'amplitude {AMPLITUDE:g} mm/s (0.99·FS), FS = {FS_ADC:g} mm/s",
        loc="left",
        fontsize=10,
    )
    ax_a.legend(fontsize=8.5, loc="upper left")
    ax_a.grid(alpha=0.3)

    # (b) saturation
    x = _sine(SAT_AMPLITUDE)
    adc = Adc(SAT_BITS, -FS_ADC, FS_ADC)
    res = AcquisitionChain(FE, adc=adc).acquire(x, FE)
    k = round(3.0 / F_SIGNAL * FE)  # about three periods
    t_ms = res.t[:k] * 1e3
    ax_b.plot(t_ms, res.x_sampled[:k], color="0.6", lw=1.0, label="entrée du CAN (mm/s)")
    # Samples, not a staircase: 12-bit steps (q ≈ 0.001 mm/s) are invisible at this scale, and a
    # held staircase would be misread as quantization steps.
    ax_b.plot(
        t_ms,
        res.x[:k],
        "o-",
        ms=2.5,
        lw=0.9,
        color="C0",
        label=f"sortie du CAN {SAT_BITS} bits (échantillons)",
    )
    sat = res.saturated[:k]
    ax_b.plot(
        t_ms[sat], res.x_sampled[:k][sat], ".", color="C3", ms=4, label="échantillons saturés"
    )
    for level in (-FS_ADC, FS_ADC):
        ax_b.axhline(level, color="C3", ls="--", lw=0.8)
    ax_b.set_ylim(-1.55 * FS_ADC, 1.85 * FS_ADC)
    ax_b.text(
        0.99,
        0.04,
        f"fraction saturée : théorie {result.sat_fraction_theory:.3f}, "
        f"simulation {result.sat_fraction_sim:.3f}  (A = {SAT_AMPLITUDE:g} mm/s = 1.25·FS)",
        transform=ax_b.transAxes,
        ha="right",
        fontsize=8.5,
        bbox=box,
    )
    ax_b.set_xlabel("Temps (ms)")
    ax_b.set_ylabel("vitesse (mm/s)")
    ax_b.set_title(
        "(b) Saturation : sinusoïde au-delà de la pleine échelle", loc="left", fontsize=10
    )
    ax_b.legend(fontsize=8.5, loc="upper right", ncol=3)
    ax_b.grid(alpha=0.3)

    fig.suptitle(
        "Simulation logicielle — paramètres choisis pour l'illustration (pas de fiche technique)\n"
        f"fe = {FE:g} Hz · sinusoïde à {F_SIGNAL:g} Hz sur {DURATION:g} s · CAN bipolaire "
        f"±{FS_ADC:g} mm/s · RSB = P signal / P erreur",
        fontsize=9,
        color="0.35",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    rng = np.random.default_rng(SEED)
    x = _sine(AMPLITUDE)
    rows = tuple(_snr_row(n_bits, x, rng) for n_bits in BITS)
    # q²/12 = sigma² with q = 2·FS/2^N  ->  N = log2(2·FS / (sigma·sqrt(12)))
    crossover = float(np.log2(2.0 * FS_ADC / (NOISE_RMS * np.sqrt(12.0))))
    sat = AcquisitionChain(FE, adc=Adc(SAT_BITS, -FS_ADC, FS_ADC)).acquire(_sine(SAT_AMPLITUDE), FE)
    result = DemoResult(
        rows=rows,
        crossover_bits=crossover,
        sat_fraction_theory=float(1.0 - (2.0 / np.pi) * np.arcsin(FS_ADC / SAT_AMPLITUDE)),
        sat_fraction_sim=float(np.mean(sat.saturated)),
        figure=None,
    )
    if make_figure:
        result = replace(result, figure=_figure(rows, result, out_dir / "demo_quantification.png"))
    return result


def main() -> None:
    # Windows consoles default to cp1252, which cannot print Δ or ×: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("SIMULATION LOGICIELLE — paramètres illustratifs")
    print(
        f"sinusoïde A = {AMPLITUDE:g} mm/s (0.99·FS), FS = {FS_ADC:g} mm/s, fe = {FE:g} Hz, "
        f"{DURATION:g} s, bruit analogique σ = {NOISE_RMS:g} mm/s eff.\n"
    )
    print(f"{'':>4}{'q':>11}{'quantification seule (dB)':>39}{'avec bruit analogique (dB)':>40}")
    print(
        f"{'N':>4}{'(mm/s)':>11}"
        f"{'théorie':>13}{'simulé':>13}{'écart':>13}{'théorie':>13}{'simulé':>13}{'écart':>13}"
    )
    for r in res.rows:
        print(
            f"{r.n_bits:>4}{r.q:>11.5f}"
            f"{r.theory_quant:>13.2f}{r.sim_quant:>13.2f}{r.gap_quant:>+13.2f}"
            f"{r.theory_noise:>13.2f}{r.sim_noise:>13.2f}{r.gap_noise:>+13.2f}"
        )
    print(f"\nq²/12 = σ² pour N = {res.crossover_bits:.2f} bits : au-delà, le bruit limite le RSB.")
    print(
        f"Saturation (A = 1.25·FS, CAN {SAT_BITS} bits) : fraction d'échantillons saturés, "
        f"théorie {res.sat_fraction_theory:.4f}, simulation {res.sat_fraction_sim:.4f}, "
        f"écart {res.sat_fraction_sim - res.sat_fraction_theory:+.4f}"
    )
    if res.figure:
        print(f"Figure : {res.figure}")


if __name__ == "__main__":
    main()
