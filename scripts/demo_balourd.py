"""Démo — SIMULATION LOGICIELLE : machine saine contre balourd, détection du pic à 1× fr.

Chaîne simulée : modèle vibratoire à 1 degré de liberté (motor_twin.models.vibration)
→ vitesse vibratoire (mm/s) → bruit de mesure → quantification sur N bits
→ spectre (fenêtre de Hann) → raie à 1× fr → comparaison théorie / simulation.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (aucune fiche technique).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_balourd.py
La figure est écrite dans outputs/demo_balourd.png.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from motor_twin.acquisition.sampling import quantize
from motor_twin.models.vibration import (
    ILLUSTRATIVE_PARAMS,
    RotorParams,
    simulate_unbalance,
    steady_state_amplitude,
)
from motor_twin.signal.spectrum import single_sided_spectrum

# --- Illustrative settings (chosen, not datasheet values) -------------------------------
FR = 25.0  # rotation frequency fr (Hz), i.e. 1500 tr/min
FS = 2000.0  # sampling frequency fe (Hz); Shannon: fe > 2 × 3·fr
T_TRANSIENT = 0.5  # s discarded so the start-up transient has died out (τ ≈ 1/(ζ·ω_n) ≈ 32 ms)
T_WINDOW = 4.0  # s analysed → frequency resolution Δf = 1/T_WINDOW = 0.25 Hz (fr on a bin)
NOISE_RMS = 0.05  # measurement noise, RMS (mm/s)
ADC_BITS = 16  # ADC resolution (bits)
ADC_FULL_SCALE = 5.0  # ADC range ±5 mm/s
M_U_HEALTHY = 0.001  # residual unbalance mass of a "healthy" rotor (kg)
M_U_FAULT = ILLUSTRATIVE_PARAMS.m_u  # unbalance mass of the faulty rotor (kg)
SEED = 18
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseResult:
    """One case (healthy or unbalance): detected line vs theory, all in mm/s RMS."""

    label: str
    f_peak: float  # frequency of the largest spectral line (Hz)
    line_rms_sim: float  # RMS of the 1× line from the simulated, measured signal (mm/s)
    line_rms_theory: float  # RMS of the 1× line from the analytic steady state (mm/s)

    @property
    def rel_error(self) -> float:
        return abs(self.line_rms_sim - self.line_rms_theory) / self.line_rms_theory


@dataclass(frozen=True)
class DemoResult:
    healthy: CaseResult
    fault: CaseResult
    delta_f: float  # frequency resolution (Hz)
    figure: Path | None


def _measure(params: RotorParams, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate, then 'measure' the velocity: noise + quantization. Returns (f, peak spectrum)."""
    n_total = int(round((T_TRANSIENT + T_WINDOW) * FS))
    t = np.arange(n_total) / FS
    velocity_mm_s = simulate_unbalance(params, t, FR).velocity * 1e3
    window = velocity_mm_s[t >= T_TRANSIENT]
    measured = quantize(window + rng.normal(0.0, NOISE_RMS, window.size), ADC_BITS, ADC_FULL_SCALE)
    return single_sided_spectrum(measured, FS, "hann")


def _case(label: str, params: RotorParams, rng: np.random.Generator) -> CaseResult:
    f, amp_peak = _measure(params, rng)
    i_peak = 1 + int(np.argmax(amp_peak[1:]))  # skip DC
    i_1x = int(np.argmin(np.abs(f - FR)))
    omega = 2.0 * np.pi * FR
    velocity_peak_theory_mm_s = omega * steady_state_amplitude(params, FR) * 1e3
    return CaseResult(
        label=label,
        f_peak=float(f[i_peak]),
        line_rms_sim=float(amp_peak[i_1x] / np.sqrt(2.0)),  # one sinusoidal line: RMS = peak/√2
        line_rms_theory=float(velocity_peak_theory_mm_s / np.sqrt(2.0)),
    )


def _figure(healthy: RotorParams, fault: RotorParams, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    cases = (
        ("Machine saine (balourd résiduel)", healthy),
        ("Balourd : la raie à 1× fr grandit", fault),
    )
    for ax, (title, params) in zip(axes, cases, strict=True):
        f, amp_peak = _measure(params, rng)
        # Plot the PEAK spectrum: √2 only applies to an isolated sinusoidal line, not to noise.
        ax.plot(f, amp_peak, lw=1.0)
        for k in (1, 2, 3):
            ax.axvline(k * FR, color="0.5", lw=0.8, ls=":")
            ax.text(k * FR + 1.0, 0.92, f"{k}× fr", transform=ax.get_xaxis_transform(), fontsize=8)
        line_peak = float(amp_peak[int(np.argmin(np.abs(f - FR)))])
        ax.annotate(
            f"raie 1× : {line_peak:.3f} mm/s crête = {line_peak / np.sqrt(2):.3f} mm/s eff.",
            xy=(0.98, 0.80),
            xycoords="axes fraction",
            ha="right",
            fontsize=8.5,
            bbox={"fc": "white", "ec": "0.6", "lw": 0.6, "boxstyle": "round,pad=0.3"},
        )
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("v crête (mm/s)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlim(0, 120)
    axes[-1].set_xlabel(f"Fréquence (Hz) — fr = {FR:g} Hz, Δf = {1 / T_WINDOW:g} Hz")
    fig.suptitle(
        "Simulation logicielle — paramètres choisis pour l'illustration (pas de fiche technique)\n"
        f"fe = {FS:g} Hz · CAN {ADC_BITS} bits sur ±{ADC_FULL_SCALE:g} mm/s · "
        f"bruit {NOISE_RMS:g} mm/s eff. · fenêtre de Hann sur {T_WINDOW:g} s",
        fontsize=9,
        color="0.35",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    healthy = replace(ILLUSTRATIVE_PARAMS, m_u=M_U_HEALTHY)
    fault = replace(ILLUSTRATIVE_PARAMS, m_u=M_U_FAULT)
    rng = np.random.default_rng(SEED)
    result_healthy = _case("saine", healthy, rng)
    result_fault = _case("balourd", fault, rng)
    figure = _figure(healthy, fault, out_dir / "demo_balourd.png") if make_figure else None
    return DemoResult(result_healthy, result_fault, 1.0 / T_WINDOW, figure)


def main() -> None:
    # Windows consoles default to cp1252, which cannot print Δ or ×: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("SIMULATION LOGICIELLE — paramètres illustratifs\n")
    print(f"{'cas':<9}{'pic (Hz)':>10}{'raie 1× sim':>13}{'raie 1× théorie':>17}{'écart':>9}")
    print(f"{'':<9}{'':>10}{'(mm/s eff.)':>13}{'(mm/s eff.)':>17}")
    for c in (res.healthy, res.fault):
        print(
            f"{c.label:<9}{c.f_peak:>10.2f}{c.line_rms_sim:>13.4f}"
            f"{c.line_rms_theory:>17.4f}{c.rel_error:>9.1%}"
        )
    ratio = res.fault.line_rms_sim / res.healthy.line_rms_sim
    verdict = "oui" if abs(res.fault.f_peak - FR) <= res.delta_f else "NON"
    print(f"\nPic dominant du cas balourd à 1× fr (±Δf = {res.delta_f:g} Hz) : {verdict}")
    print(f"Raie 1× balourd / saine : × {ratio:.1f} (attendu × {M_U_FAULT / M_U_HEALTHY:.0f})")
    if res.figure:
        print(f"Figure : {res.figure}")


if __name__ == "__main__":
    main()
