"""Démo — SIMULATION LOGICIELLE : machine simulée distincte du jumeau, jumeau recalé, résidus.

Chaîne : machine simulée (motor_twin.models.plant : paramètres décalés de 5 à 10 %, résistance du
cuivre R(T), pertes fer et frottement, refroidissement dépendant de la vitesse, ondulation de la
charge, ambiante variable) → chaîne d'acquisition à 1 Hz (bruit, CAN) → recalage du jumeau
(motor_twin.models.identification) sur un essai sain → comparaison sur un AUTRE essai sain
(autre profil de tension, autre graine de bruit) → même profil avec une surcharge mécanique
(+30 % de c_L) à partir de t = 1 h.

Résidus (spec §7.0, D3) : r_i = i_mes − î, r_ω = ω_mes − ω̂, r_T = T_mes − T̂(î) (courant
prédit), r_T* = T_mes − T̂(i_mes) (courant mesuré). Signature attendue d'une surcharge :
r_i > 0, r_ω < 0, r_T > 0 ; r_T* reste proche de 0 (« c » du tableau D3, non utilisé pour
décider) : le courant mesuré porte la chaleur de la surcharge, que le jumeau compense en partie
par ses pertes k_w·ω̂² et son refroidissement G(ω̂) pris à la vitesse PRÉDITE (plus élevée).
Le jumeau modélise R(T), le refroidissement G(ω) et un terme de pertes k_w·ω² (fer + frottement)
recalé. L'essai imprime la moyenne mesurée de chaque résidu.

Tous les paramètres sont CHOISIS POUR L'ILLUSTRATION (aucune fiche technique).
Lancer depuis la racine du dépôt :
    uv run python scripts/demo_jumeau.py
La figure est écrite dans outputs/demo_jumeau.png.
"""

from __future__ import annotations

import io
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from motor_twin.acquisition.chain import AcquisitionChain, Adc
from motor_twin.diagnosis.scenarios import voltage_profile as _voltage_profile
from motor_twin.models.identification import FitResult, fit_twin
from motor_twin.models.plant import MachineFault, PlantParams, PlantRun, draw_plant, simulate_plant
from motor_twin.models.twin import (
    ILLUSTRATIVE_TWIN,
    TwinParams,
    predict,
    predict_temperature,
)

# --- Illustrative settings (chosen, not datasheet values) -------------------------------
T_END = 7200.0  # s, duration of every run (2 h)
FE = 1.0  # Hz, sampling frequency of the slow channels (current, speed, temperature)
HOLD = 600.0  # s, duration of each voltage level
RAMP = 30.0  # s, duration of each voltage ramp between two levels
LEVELS_TRAIN = (24, 16, 20, 26, 18, 22, 15, 25, 19, 24, 17, 21)  # V, recalage run
LEVELS_TEST = (22, 26, 17, 21, 15, 24, 19, 25, 16, 23, 18, 20)  # V, held-out runs
FAULT_START = 3600.0  # s, onset of the overload
FAULT_MAGNITUDE = 0.30  # +30 % of c_L
SIGNATURE_FROM = 5400.0  # s, residual means are taken from here (thermal transient is over)
NOISE_U, NOISE_I, NOISE_W, NOISE_T, NOISE_AMB = 0.05, 0.05, 0.5, 0.3, 0.1  # V, A, rad/s, °C, °C
AMBIENT_PROBE_OFFSET = 0.5  # °C, offset of the ambient probe
ADC_BITS = 12
ADC_RANGES = {  # (v_min, v_max) of each channel's converter
    "current": (-40.0, 40.0),
    "speed": (-400.0, 400.0),
    "temperature": (-50.0, 150.0),
    "t_amb": (-50.0, 150.0),
}
NOISE = {
    "current": NOISE_I,
    "speed": NOISE_W,
    "temperature": NOISE_T,
    "t_amb": NOISE_AMB,
}
SEED_PLANT, SEED_TRAIN, SEED_TEST, SEED_FAULT = 18, 1, 2, 3
# ----------------------------------------------------------------------------------------

TWIN = ILLUSTRATIVE_TWIN
CHANNELS = ("current", "speed", "temperature", "t_amb")


@dataclass(frozen=True)
class Measured:
    """Sensor readings at 1 Hz (after noise and ADC)."""

    t: NDArray[np.float64]
    voltage: NDArray[np.float64]
    current: NDArray[np.float64]
    speed: NDArray[np.float64]
    temperature: NDArray[np.float64]
    t_amb: NDArray[np.float64]


@dataclass(frozen=True)
class Residuals:
    """Predictions and residuals of one run (A, rad/s, °C)."""

    pred_current: NDArray[np.float64]
    pred_speed: NDArray[np.float64]
    pred_temperature: NDArray[np.float64]
    pred_temperature_star: NDArray[np.float64]
    r_i: NDArray[np.float64]
    r_w: NDArray[np.float64]
    r_t: NDArray[np.float64]
    r_t_star: NDArray[np.float64]

    def named(self) -> dict[str, NDArray[np.float64]]:
        return {"r_i": self.r_i, "r_w": self.r_w, "r_T": self.r_t, "r_T*": self.r_t_star}


@dataclass(frozen=True)
class DemoResult:
    plant: PlantParams
    fit: FitResult
    table: list[tuple[str, float, float]]  # (label, true value, fitted value)
    rms_healthy: dict[str, float]  # held-out healthy run, per residual
    mean_healthy: dict[str, float]  # mean of each residual from SIGNATURE_FROM, healthy run
    mean_fault: dict[str, float]  # same, overload run
    runtimes: dict[str, float]  # s
    figure: Path | None


def voltage_profile(
    levels: tuple[int, ...], hold: float = HOLD, ramp: float = RAMP
) -> tuple[Callable[[float], float], list[float]]:
    """Piecewise-linear voltage U(t) (V) over T_END: see ``motor_twin.diagnosis.scenarios``."""
    return _voltage_profile(levels, hold, ramp, T_END)


def measure(run: PlantRun, rng: np.random.Generator) -> Measured:
    """Pass every channel through the acquisition chain at 1 Hz (noise, then 12-bit ADC), except U.

    The ambient probe also has a constant offset. One shared Generator gives each channel its
    own noise.
    """
    analog = {
        "current": run.current,
        "speed": run.speed,
        "temperature": run.temperature,
        "t_amb": run.t_amb + AMBIENT_PROBE_OFFSET,
    }
    out = {}
    for name in CHANNELS:
        lo, hi = ADC_RANGES[name]
        chain = AcquisitionChain(FE, adc=Adc(ADC_BITS, lo, hi), noise_rms=NOISE[name])
        out[name] = chain.acquire(analog[name], FE, rng=rng).x
    # U is the supply COMMAND, known exactly: a noisy U makes the stiff ODE 60x slower to solve
    # (measured: 10.8 s instead of 0.17 s per run), so it is not passed through the chain.
    return Measured(t=run.t, voltage=run.voltage, **out)


def run_plant(
    plant: PlantParams,
    levels: tuple[int, ...],
    seed: int,
    faults: tuple[MachineFault, ...] = (),
) -> Measured:
    """Simulate the plant for T_END at 1 Hz and measure it (software simulation)."""
    u, corners = voltage_profile(levels)
    t = np.arange(0.0, T_END + 0.5 * (1.0 / FE), 1.0 / FE)
    run = simulate_plant(plant, t, u, breakpoints=corners, faults=faults)
    return measure(run, np.random.default_rng(seed))


def residuals(twin: TwinParams, m: Measured) -> Residuals:
    """Residuals of one run. The twin starts from the mean of the first 10 temperature samples."""
    temp0 = float(np.mean(m.temperature[:10]))
    pred = predict(twin, m.t, m.voltage, m.t_amb, temp0=temp0)
    star = predict_temperature(twin, m.t, m.current, m.t_amb, speed=pred.speed, temp0=temp0)
    return Residuals(
        pred_current=pred.current,
        pred_speed=pred.speed,
        pred_temperature=pred.temperature,
        pred_temperature_star=star,
        r_i=m.current - pred.current,
        r_w=m.speed - pred.speed,
        r_t=m.temperature - pred.temperature,
        r_t_star=m.temperature - star,
    )


def _rms(x: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(x**2)))


def parameter_table(
    plant: PlantParams, train: Measured, fitted: TwinParams
) -> list[tuple[str, float, float]]:
    """(label, true, fitted). R20 (the twin models R(T)) is compared with the plant's R20; R_th is
    compared with the plant's EFFECTIVE value at the mean speed of the fitting run (R_th(w) is not
    constant)."""
    mean_speed = float(np.mean(train.speed))
    return [
        ("R20 (Ω) à 20 °C", plant.motor.r, fitted.motor.r),
        ("K (N·m/A)", plant.motor.k, fitted.motor.k),
        ("b (N·m·s/rad)", plant.motor.b, fitted.motor.b),
        ("J (kg·m²)", plant.motor.j, fitted.motor.j),
        ("c_L (N·m·s²/rad²)", plant.c_load, fitted.c_load),
        (
            "R_th (K/W) à ω moyen",
            plant.effective_r_th(mean_speed),
            1.0 / fitted.conductance(mean_speed),
        ),
        ("C_th (J/K)", plant.thermal.c_th, fitted.thermal.c_th),
        (
            "k_w (W·s²/rad²)",
            plant.k_fe + (plant.motor.b if plant.friction_heating else 0.0),
            fitted.k_w,
        ),
    ]


def run_demo(make_figure: bool = True, out_dir: Path = Path("outputs")) -> DemoResult:
    plant = draw_plant(TWIN, np.random.default_rng(SEED_PLANT))
    runtimes: dict[str, float] = {}

    start = time.perf_counter()
    train = run_plant(plant, LEVELS_TRAIN, SEED_TRAIN)
    healthy = run_plant(plant, LEVELS_TEST, SEED_TEST)
    faulty = run_plant(
        plant, LEVELS_TEST, SEED_FAULT, (MachineFault("overload", FAULT_START, FAULT_MAGNITUDE),)
    )
    runtimes["3 simulations de la machine (2 h, 1 Hz) + mesures"] = time.perf_counter() - start

    start = time.perf_counter()
    fit = fit_twin(
        train.t, train.voltage, train.current, train.speed, train.temperature, train.t_amb, TWIN
    )
    runtimes["recalage du jumeau"] = time.perf_counter() - start

    res_h = residuals(fit.params, healthy)
    res_f = residuals(fit.params, faulty)
    late = healthy.t >= SIGNATURE_FROM
    result = DemoResult(
        plant=plant,
        fit=fit,
        table=parameter_table(plant, train, fit.params),
        rms_healthy={k: _rms(v) for k, v in res_h.named().items()},
        mean_healthy={k: float(np.mean(v[late])) for k, v in res_h.named().items()},
        mean_fault={k: float(np.mean(v[late])) for k, v in res_f.named().items()},
        runtimes=runtimes,
        figure=None,
    )
    if make_figure:
        fig = _figure(healthy, faulty, res_h, res_f, result, out_dir / "demo_jumeau.png")
        result = replace(result, figure=fig)
    return result


def _figure(
    healthy: Measured,
    faulty: Measured,
    res_h: Residuals,
    res_f: Residuals,
    result: DemoResult,
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 2, figsize=(13, 15), sharex=True)
    hours = healthy.t / 3600.0
    signals = [
        ("Courant (A)", "current", "pred_current"),
        ("Vitesse (rad/s)", "speed", "pred_speed"),
        ("Température (°C)", "temperature", "pred_temperature"),
    ]
    sigma = {k: float(np.std(v)) for k, v in res_h.named().items()}
    for col, (m, res, title) in enumerate(
        [
            (healthy, res_h, "Essai sain (autre profil et autre bruit que le recalage)"),
            (faulty, res_f, f"Surcharge +{FAULT_MAGNITUDE:.0%} de c_L à t = 1 h"),
        ]
    ):
        axes[0, col].set_title(title, fontsize=11, loc="left")
        for row, (label, key, pred_key) in enumerate(signals):
            ax = axes[row, col]
            ax.plot(hours, getattr(m, key), lw=0.6, color="0.55", label="mesure")
            ax.plot(hours, getattr(res, pred_key), lw=1.2, color="C0", label="jumeau")
            if key == "temperature":
                ax.plot(
                    hours,
                    res.pred_temperature_star,
                    lw=1.0,
                    color="C2",
                    ls="--",
                    label="jumeau, courant mesuré (T*)",
                )
            ax.set_ylabel(label)
            ax.legend(loc="upper right", fontsize=8, ncol=3)
        for row, key, label, color in [
            (3, "r_i", "r_i (A)", "C3"),
            (4, "r_w", "r_ω (rad/s)", "C1"),
        ]:
            ax = axes[row, col]
            ax.plot(hours, res.named()[key], lw=0.6, color=color)
            ax.axhspan(-3 * sigma[key], 3 * sigma[key], color="0.85", zorder=0)
            ax.set_ylabel(label)
        ax = axes[5, col]
        ax.plot(hours, res.r_t, lw=0.8, color="C4", label="r_T (courant prédit)")
        ax.plot(hours, res.r_t_star, lw=0.8, color="C2", label="r_T* (courant mesuré)")
        ax.axhspan(-3 * sigma["r_T"], 3 * sigma["r_T"], color="0.85", zorder=0)
        ax.set_ylabel("r_T, r_T* (°C)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("Temps (h)")
        for row in range(6):
            axes[row, col].grid(alpha=0.3)
            if col == 1:
                axes[row, col].axvline(FAULT_START / 3600.0, color="C3", ls=":", lw=1.2)
    for row in range(3, 6):
        axes[row, 0].set_ylim(axes[row, 1].get_ylim())  # same scale: the fault is visible
    fig.suptitle(
        "Simulation logicielle — machine simulée distincte du jumeau ; paramètres illustratifs\n"
        f"Bande grise : ±3σ des résidus de l'essai sain (σ_i = {sigma['r_i']:.3f} A, "
        f"σ_ω = {sigma['r_w']:.2f} rad/s, σ_T = {sigma['r_T']:.2f} °C) · "
        f"CAN {ADC_BITS} bits · bruit T {NOISE_T:g} °C eff.",
        fontsize=10,
        color="0.3",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    # Windows consoles default to cp1252, which cannot print Ω or ω: force UTF-8 output.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_demo()
    print("SIMULATION LOGICIELLE — machine simulée distincte du jumeau, paramètres illustratifs")
    print(f"Essais de {T_END / 3600:g} h, mesures à {FE:g} Hz (bruit + CAN {ADC_BITS} bits).\n")
    print("Paramètres recalés vs paramètres vrais de la machine simulée")
    print("(L reste à sa valeur nominale : non identifiable à 1 Hz)")
    print(f"{'paramètre':<26}{'vrai':>13}{'recalé':>13}{'erreur rel.':>13}")
    for label, true, fitted in res.table:
        print(f"{label:<26}{true:>13.5g}{fitted:>13.5g}{(fitted - true) / true:>13.2%}")
    print(
        "Lecture : k_w vrai = k_fe + b (pertes fer + frottement en ω²) ; le refroidissement vrai\n"
        "suit ω (n = 1), celui du jumeau ω^0,8, donc c recalé n'est pas c vrai ; J est mal\n"
        "identifié à 1 Hz (transitoires de ~1 s non résolus)."
    )
    fit = res.fit
    print(
        f"Variante thermique : {fit.thermal_variant} ; c = {fit.params.cooling:.3f} "
        f"(écart-type indicatif {fit.cooling_se}, optimiste car les résidus sont autocorrélés)"
        f" ; corr(c, k_w) = {fit.corr_c_kw}"
    )
    print("\nRMS des résidus de l'essai sain (autre profil et autre graine que le recalage)")
    units = {"r_i": "A", "r_w": "rad/s", "r_T": "°C", "r_T*": "°C"}
    for key, value in res.rms_healthy.items():
        print(f"  {key:<5}{value:>9.4f} {units[key]}")
    print(f"\nMoyenne des résidus pour t ≥ {SIGNATURE_FROM / 3600:g} h (surcharge dès 1 h)")
    print(f"{'résidu':<8}{'essai sain':>12}{'surcharge':>12}  signe attendu")
    expected = {"r_i": "+", "r_w": "−", "r_T": "+", "r_T*": "≈ 0 (c, non utilisé)"}
    for key in res.mean_fault:
        print(
            f"{key:<8}{res.mean_healthy[key]:>12.4f}{res.mean_fault[key]:>12.4f}  {expected[key]}"
            f"  ({units[key]})"
        )
    print("\nDurées")
    for label, seconds in res.runtimes.items():
        print(f"  {label}: {seconds:.1f} s")
    if res.figure:
        print(f"\nFigure : {res.figure}")


if __name__ == "__main__":
    main()
