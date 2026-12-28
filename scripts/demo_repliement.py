"""Démo — SIMULATION LOGICIELLE : repliement spectral (aliasing) et filtre anti-repliement.

Chaîne simulée : vitesse vibratoire du rotor balourdé (motor_twin.models.vibration) + composante
parasite à 950 Hz → [filtre anti-repliement Butterworth] → échantillonnage à fe → bruit
→ CAN → spectre (fenêtre de Hann) → comparaison théorie / simulation.

Idée : à fe = 1 kHz, la composante parasite à 950 Hz (> fe/2) se replie à |950 − 1000| = 50 Hz
= 2× fr et imite un désalignement. Le filtre anti-repliement l'atténue d'environ 40 dB
AVANT l'échantillonnage.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (aucune fiche technique).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_repliement.py
La figure est écrite dans outputs/demo_repliement.png.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from motor_twin.acquisition.chain import AcquisitionChain, Adc, AntiAliasingFilter
from motor_twin.acquisition.sampling import alias_frequency
from motor_twin.models.vibration import ILLUSTRATIVE_PARAMS, simulate_unbalance
from motor_twin.signal.spectrum import single_sided_spectrum

# --- Illustrative settings (chosen, not datasheet values) -------------------------------
FR = 25.0  # rotation frequency fr (Hz), i.e. 1500 tr/min
FS_ANALOG = 100_000.0  # fine grid (Hz) standing for continuous time
FE = 1_000.0  # sampling frequency fe (Hz); the plan targets >= 1 kHz for vibration
FE_LOW = 40.0  # too-low sampling frequency of the second case (Hz)
T_TRANSIENT = 0.5  # s discarded (start-up transient of the rotor and of the filter)
T_WINDOW = 2.0  # s analysed: delta_f = 1/T_WINDOW = 0.5 Hz, so 25, 50 and 950 Hz are on bins
F_HF = 950.0  # parasitic component (structural resonance or interference), Hz
A_HF = 0.3  # peak amplitude of the parasitic component (mm/s)
FILTER_CUTOFF = 300.0  # anti-aliasing cutoff fc (Hz)
FILTER_ORDER = 4  # Butterworth order n
NOISE_RMS = 0.005  # measurement noise, RMS (mm/s), figure only
ADC_BITS = 16  # ADC resolution (bits), figure only
ADC_FULL_SCALE = 2.0  # ADC range ±2 mm/s, figure only
SEED = 18
# ----------------------------------------------------------------------------------------

AA_FILTER = AntiAliasingFilter(FILTER_CUTOFF, FILTER_ORDER)


@dataclass(frozen=True)
class Comparison:
    """One quantity: theory vs simulation."""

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
    alias_freq: Comparison  # frequency of the false line (Hz)
    alias_amp_no_filter: Comparison  # peak amplitude, no filter (mm/s)
    alias_amp_filter: Comparison  # peak amplitude, with filter (mm/s)
    attenuation_db: Comparison  # filter effect on the false line (dB)
    line_1x_ratio: Comparison  # (1× line with filter) / (1× line without filter)
    freq_1x_low_fe: Comparison  # apparent frequency of the 1× line at FE_LOW (Hz)
    delta_f: float  # frequency resolution (Hz)
    figure: Path | None

    @property
    def comparisons(self) -> tuple[Comparison, ...]:
        return (
            self.alias_freq,
            self.alias_amp_no_filter,
            self.alias_amp_filter,
            self.attenuation_db,
            self.line_1x_ratio,
            self.freq_1x_low_fe,
        )


def analog_velocity() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """'Analog' velocity (mm/s) on the fine grid: unbalanced rotor + parasitic 950 Hz line."""
    n_total = round((T_TRANSIENT + T_WINDOW) * FS_ANALOG)
    t = np.arange(n_total) / FS_ANALOG
    velocity = simulate_unbalance(ILLUSTRATIVE_PARAMS, t, FR).velocity * 1e3
    return t, velocity + A_HF * np.sin(2.0 * np.pi * F_HF * t)


def _window(chain: AcquisitionChain, v_fine: NDArray[np.float64], seed: int = SEED):
    """Run the chain, drop the transient, return the analysed samples."""
    res = chain.acquire(v_fine, FS_ANALOG, rng=seed)
    return res.x[round(T_TRANSIENT * chain.fe) :]


def _line(f: NDArray[np.float64], amp: NDArray[np.float64], f0: float) -> float:
    """Peak amplitude of the spectrum bin nearest to f0 (the lines are on bins)."""
    return float(amp[int(np.argmin(np.abs(f - f0)))])


def _false_line(f: NDArray[np.float64], amp: NDArray[np.float64]) -> tuple[float, float]:
    """Largest line away from DC and from the 1× line (± 2 bins): (frequency, peak amplitude)."""
    df = float(f[1] - f[0])
    keep = (f > 2.0 * df) & (np.abs(f - FR) > 2.0 * df)
    i = int(np.argmax(np.where(keep, amp, -np.inf)))
    return float(f[i]), float(amp[i])


def _measure(v_fine: NDArray[np.float64]) -> dict[str, float]:
    """Noise-free, unquantized runs: they isolate sampling and filtering."""
    raw = AcquisitionChain(FE)
    filtered = AcquisitionChain(FE, aa_filter=AA_FILTER)
    f, a_raw = single_sided_spectrum(_window(raw, v_fine), FE, "hann")
    _, a_flt = single_sided_spectrum(_window(filtered, v_fine), FE, "hann")
    f_alias, amp_raw = _false_line(f, a_raw)
    _, amp_flt = _false_line(f, a_flt)
    low = AcquisitionChain(FE_LOW)  # no filter: the 1× line must alias
    f_low, a_low = single_sided_spectrum(_window(low, v_fine), FE_LOW, "hann")
    f_apparent = float(f_low[1 + int(np.argmax(a_low[1:]))])
    return {
        "f_alias": f_alias,
        "amp_raw": amp_raw,
        "amp_flt": amp_flt,
        "l1x_raw": _line(f, a_raw, FR),
        "l1x_flt": _line(f, a_flt, FR),
        "f_low": f_apparent,
    }


def _figure(v_fine: NDArray[np.float64], res: DemoResult, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    adc = Adc(ADC_BITS, -ADC_FULL_SCALE, ADC_FULL_SCALE)
    realistic = AcquisitionChain(FE, adc=adc, noise_rms=NOISE_RMS)
    realistic_f = AcquisitionChain(FE, aa_filter=AA_FILTER, adc=adc, noise_rms=NOISE_RMS)
    realistic_low = AcquisitionChain(FE_LOW, adc=adc, noise_rms=NOISE_RMS)
    f_a, a_a = single_sided_spectrum(v_fine[round(T_TRANSIENT * FS_ANALOG) :], FS_ANALOG, "hann")
    f_b, a_b = single_sided_spectrum(_window(realistic, v_fine), FE, "hann")
    f_c, a_c = single_sided_spectrum(_window(realistic_f, v_fine), FE, "hann")
    f_d, a_d = single_sided_spectrum(_window(realistic_low, v_fine), FE_LOW, "hann")

    fig, axes = plt.subplots(4, 1, figsize=(9, 10.5), gridspec_kw={"height_ratios": [1, 1, 1, 0.9]})
    ax_a, ax_b, ax_c, ax_d = axes
    box = {"fc": "white", "ec": "0.6", "lw": 0.6, "boxstyle": "round,pad=0.3"}

    def harmonics(ax, f_max):
        for k in (1, 2, 3):
            if k * FR <= f_max:
                ax.axvline(k * FR, color="0.55", lw=0.8, ls=":")
                ax.text(
                    k * FR + f_max * 0.004,
                    0.86,
                    f"{k}× fr",
                    transform=ax.get_xaxis_transform(),
                    fontsize=8,
                    color="0.3",
                )

    # (a) analog signal on the fine grid
    ax_a.plot(f_a, a_a, lw=1.0)
    ax_a.axvline(FE / 2, color="C3", ls="--", lw=1.0)
    ax_a.text(
        FE / 2 + 8,
        0.55,
        "fe/2 (Nyquist)",
        transform=ax_a.get_xaxis_transform(),
        color="C3",
        fontsize=9,
    )
    ax_a.annotate(
        f"composante parasite : {A_HF:g} mm/s à {F_HF:g} Hz\n(au-dessus de fe/2 : va se replier)",
        xy=(F_HF, A_HF),
        xytext=(0.6, 0.78),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_a.annotate(
        "raie 1× (rotor)",
        xy=(FR, float(_line(f_a, a_a, FR))),
        xytext=(120, 0.8 * float(_line(f_a, a_a, FR))),
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_a.set_xlim(0, 1100)
    ax_a.set_ylim(0, 0.65)
    ax_a.set_title("(a) Signal analogique (grille fine 100 kHz)", loc="left", fontsize=10)
    ax_a.set_ylabel("v crête (mm/s)")
    ax_a.set_xlabel("Fréquence (Hz)")

    # (b) sampled, no filter
    ax_b.semilogy(f_b, a_b, lw=1.0)
    harmonics(ax_b, 500)
    ax_b.annotate(
        "repliement : 950 Hz → 50 Hz = 2× fr\n(imite un désalignement)",
        xy=(res.alias_freq.simulated, res.alias_amp_no_filter.simulated),
        xytext=(0.45, 0.5),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_b.set_title(f"(b) Échantillonné à fe = {FE:g} Hz, sans filtre", loc="left", fontsize=10)

    # (c) sampled with anti-aliasing filter
    ax_c.semilogy(f_c, a_c, lw=1.0)
    harmonics(ax_c, 500)
    ax_c.annotate(
        f"raie à 50 Hz : {_line(f_c, a_c, res.alias_freq.theory):.4f} mm/s (chaîne réaliste)\n"
        f"sans bruit : mesuré {res.alias_amp_filter.simulated:.4f}, "
        f"théorie {res.alias_amp_filter.theory:.4f} mm/s\n"
        f"atténuation {res.attenuation_db.simulated:.1f} dB (théorie "
        f"{res.attenuation_db.theory:.1f} dB)",
        xy=(res.alias_freq.theory, res.alias_amp_filter.theory),
        xytext=(0.36, 0.45),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_c.set_title(
        f"(c) Avec filtre anti-repliement (Butterworth ordre {FILTER_ORDER}, "
        f"fc = {FILTER_CUTOFF:g} Hz)",
        loc="left",
        fontsize=10,
    )

    for ax in (ax_b, ax_c):
        ax.set_xlim(0, 500)
        ax.set_ylim(1e-4, 2.0)
        ax.set_ylabel("v crête (mm/s, échelle log)")
        ax.set_xlabel("Fréquence (Hz)")

    # (d) fe too low
    ax_d.semilogy(f_d, a_d, lw=1.0)
    ax_d.annotate(
        f"raie 1× vraie à {FR:g} Hz (> fe/2 = {FE_LOW / 2:g} Hz) :\n"
        f"apparente à {res.freq_1x_low_fe.simulated:g} Hz "
        f"(théorie {res.freq_1x_low_fe.theory:g} Hz)",
        xy=(res.freq_1x_low_fe.simulated, float(_line(f_d, a_d, res.freq_1x_low_fe.simulated))),
        xytext=(19.8, 2.5),
        ha="right",
        textcoords="data",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    f_par = alias_frequency(F_HF, FE_LOW)
    ax_d.annotate(
        f"parasite 950 Hz → {f_par:g} Hz",
        xy=(f_par, float(_line(f_d, a_d, f_par))),
        xytext=(1.0, 2.5),
        textcoords="data",
        fontsize=8.5,
        bbox=box,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax_d.set_xlim(0, FE_LOW / 2)
    ax_d.set_ylim(1e-4, 3e1)
    ax_d.set_ylabel("v crête (mm/s, échelle log)")
    ax_d.set_xlabel(f"Fréquence (Hz) — fr = {FR:g} Hz, Δf = {res.delta_f:g} Hz")
    ax_d.set_title(f"(d) fe trop basse : {FE_LOW:g} Hz, sans filtre", loc="left", fontsize=10)

    for ax in axes:
        ax.grid(alpha=0.3, which="both" if ax is not ax_a else "major")
    fig.suptitle(
        "Simulation logicielle — paramètres choisis pour l'illustration (pas de fiche technique)\n"
        f"fe = {FE:g} Hz · filtre : Butterworth ordre {FILTER_ORDER}, fc = {FILTER_CUTOFF:g} Hz · "
        f"CAN {ADC_BITS} bits sur ±{ADC_FULL_SCALE:g} mm/s · bruit {NOISE_RMS:g} mm/s eff. · "
        f"fenêtre de Hann sur {T_WINDOW:g} s",
        fontsize=9,
        color="0.35",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    _, v_fine = analog_velocity()
    m = _measure(v_fine)

    def gain(f: float) -> float:
        return float(AA_FILTER.analog_gain(f))

    theory_db = 20.0 * np.log10(gain(F_HF))
    result = DemoResult(
        alias_freq=Comparison(
            "fréquence de la fausse raie", "Hz", alias_frequency(F_HF, FE), m["f_alias"]
        ),
        alias_amp_no_filter=Comparison(
            "amplitude fausse raie, sans filtre", "mm/s crête", A_HF, m["amp_raw"]
        ),
        alias_amp_filter=Comparison(
            "amplitude fausse raie, avec filtre", "mm/s crête", A_HF * gain(F_HF), m["amp_flt"]
        ),
        attenuation_db=Comparison(
            "atténuation due au filtre",
            "dB",
            float(theory_db),
            20.0 * np.log10(m["amp_flt"] / m["amp_raw"]),
        ),
        line_1x_ratio=Comparison(
            "raie 1× avec / sans filtre", "-", gain(FR), m["l1x_flt"] / m["l1x_raw"]
        ),
        freq_1x_low_fe=Comparison(
            f"raie 1× apparente à fe = {FE_LOW:g} Hz", "Hz", alias_frequency(FR, FE_LOW), m["f_low"]
        ),
        delta_f=1.0 / T_WINDOW,
        figure=None,
    )
    if make_figure:
        result = replace(result, figure=_figure(v_fine, result, out_dir / "demo_repliement.png"))
    return result


def main() -> None:
    # Windows consoles default to cp1252, which cannot print Δ or ×: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("SIMULATION LOGICIELLE — paramètres illustratifs")
    print(
        f"fe = {FE:g} Hz, filtre Butterworth ordre {FILTER_ORDER} fc = {FILTER_CUTOFF:g} Hz, "
        f"fr = {FR:g} Hz, parasite {A_HF:g} mm/s à {F_HF:g} Hz, Δf = {res.delta_f:g} Hz"
    )
    print("(mesures sans bruit ni quantification : elles isolent échantillonnage et filtrage)\n")
    print(
        f"{'grandeur':<40}{'unité':>11}{'théorie':>11}{'simulé':>11}{'écart':>11}{'écart rel.':>12}"
    )
    for c in res.comparisons:
        rel = "—" if c.unit == "dB" else f"{c.rel_gap:.2%}"  # a ratio of dB means nothing
        print(
            f"{c.label:<40}{c.unit:>11}{c.theory:>11.5g}{c.simulated:>11.5g}{c.gap:>11.3g}{rel:>12}"
        )
    ok = abs(res.alias_freq.simulated - 50.0) <= res.delta_f
    print(f"\nLa fausse raie tombe à 50 Hz = 2× fr (±Δf) : {'oui' if ok else 'NON'}")
    if res.figure:
        print(f"Figure : {res.figure}")


if __name__ == "__main__":
    main()
