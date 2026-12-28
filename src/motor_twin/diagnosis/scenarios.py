"""Slow-run generation for the diagnosis (software simulation, illustrative parameters).

One *machine* is one draw of the plant (``draw_plant``) with its own probes and its own fitted
twin. From it we generate 1 h runs at 1 Hz: healthy calibration runs, healthy evaluation runs and
fault runs, each one a ``SlowRun`` (spec §7.0, D1-D5). Nothing here is measured on hardware.

Measurement chain of each channel (all at fe = 1 Hz, values chosen for illustration unless the
preset status says otherwise):

* voltage U (V): the known supply command, NOT measured (a noisy U makes the stiff solver about
  60 times slower, see ``scripts/demo_jumeau.py``);
* current (A): ``current_chain(1.0)``, the ACS724 preset (status "verified", datasheet noise
  scaled to fe/2, illustrative 16-bit converter);
* speed (rad/s): encoder of 600 pulses per revolution counted over a 1 s gate (preset
  ``E6B2_CWZ6C_600``, status "first_reading"), modelled as a 16-bit converter whose step is
  the counting resolution q = ``encoder_speed_resolution(600, 1.0)`` = 2π/600 rad/s (uniform
  quantization noise, no other noise);
* winding probes A and B (°C): both at the same place (D4), noise 0.05 °C rms, converter
  ``Adc(13, -50, 206)`` (step 0.03125 °C, a placeholder), a static offset per probe drawn
  uniformly within ± the class-A tolerance 0.15 + 0.002·|T| at T = 60 °C (0.27 °C), plus, for
  probe B only, an installation offset uniform in ±0.5 °C (all illustrative, see
  ``temperature_budget``);
* ambient probe (°C): noise 0.1 °C rms, offset +0.5 °C (as in ``demo_jumeau``), same converter.

Predictions of a run (``SlowRun.predicted``) come from the machine's fitted twin driven by the
command U and the MEASURED ambient probe: ``predict`` gives î, ω̂ and T̂(î); ``temp_a_star`` and
``temp_b_star`` both hold T̂(i_mes) from ``predict_temperature`` driven by the measured current
(the twin has one thermal model, so the two keys hold the same array).

Symbols: U supply voltage (V); T temperature (°C); c_L load coefficient (N·m·s²/rad²); b viscous
friction (N·m·s/rad); R_th thermal resistance (K/W); fe sampling rate (Hz).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from motor_twin.acquisition.chain import AcquisitionChain, Adc
from motor_twin.acquisition.faults import (
    AddedNoise,
    Drift,
    Offset,
    Saturation,
    SensorFault,
    Stuck,
)
from motor_twin.acquisition.sensors import (
    current_chain,
    encoder_speed_resolution,
    pt100_tolerance,
)
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_OVERLOAD,
    LABEL_SENSOR_SUSPECT,
    GroundTruth,
    SlowRun,
    label_sensor_faulty,
)
from motor_twin.models.identification import fit_twin
from motor_twin.models.plant import MachineFault, PlantParams, PlantRun, draw_plant, simulate_plant
from motor_twin.models.twin import ILLUSTRATIVE_TWIN, TwinParams, predict, predict_temperature

__all__ = [
    "FE",
    "FIT_S",
    "RUN_S",
    "FaultSpec",
    "Machine",
    "family_of",
    "fault_spec",
    "fault_catalogue",
    "generate_run",
    "make_machine",
    "random_profile",
    "smooth_ambient",
    "size_bin_of",
    "voltage_profile",
]

# --- Illustrative settings (chosen, not datasheet values) -------------------------------------
FE = 1.0  # Hz, sampling rate of the slow channels
RUN_S = 3600.0  # s, duration of every diagnosis run (1 h)
FIT_S = 7200.0  # s, duration of the healthy run used to fit the twin (2 h)
LEVEL_RANGE = (15.0, 26.0)  # V, random voltage levels
HOLD_RANGE = (300, 600)  # s, duration of each level (ramp included)
RAMP_S = 30.0  # s, duration of each ramp between two levels
ONSET_RANGE = (900.0, 2100.0)  # s, fault onset
PROBE_NOISE = 0.05  # °C rms
PROBE_ADC = Adc(13, -50.0, 206.0)  # step 0.03125 °C
AMBIENT_NOISE = 0.1  # °C rms
AMBIENT_OFFSET = 0.5  # °C
CLASS_A_TEMPERATURE = 60.0  # °C at which the class-A tolerance is evaluated
INSTALLATION_OFFSET = 0.5  # °C, half-width of the installation offset of probe B
AMBIENT_SMOOTHING = 60  # samples (s) of the causal moving average of the ambient probe
ENCODER_PPR = 600
ENCODER_GATE_S = 1.0
# ----------------------------------------------------------------------------------------------

SENSOR_CHANNELS = ("current", "speed", "temp_a", "temp_b", "t_amb")


def voltage_profile(
    levels: Sequence[float],
    hold: float = 600.0,
    ramp: float = RAMP_S,
    t_end: float = FIT_S,
) -> tuple[Callable[[float], float], list[float]]:
    """Piecewise-linear voltage U(t) (V): levels held ``hold`` s, ``ramp`` s ramps between them.

    Level k starts at k·hold (its ramp included). Returns the function and its corner times
    (solver breakpoints). ``t_end`` (s) is the time the profile is guaranteed to cover.
    """
    return _profile(levels, [hold] * len(levels), ramp, t_end)


def _profile(
    levels: Sequence[float], holds: Sequence[float], ramp: float, t_end: float
) -> tuple[Callable[[float], float], list[float]]:
    times, volts = [0.0], [float(levels[0])]
    start = 0.0
    for k in range(1, len(levels)):
        start += holds[k - 1]
        times += [start, start + ramp]
        volts += [float(levels[k - 1]), float(levels[k])]
    times.append(max(t_end, times[-1] + 1.0))
    volts.append(volts[-1])
    return (lambda x: float(np.interp(x, times, volts))), times


def random_profile(
    rng: np.random.Generator,
    t_end: float = RUN_S,
    level_range: tuple[float, float] = LEVEL_RANGE,
    hold_range: tuple[int, int] = HOLD_RANGE,
    ramp: float = RAMP_S,
) -> tuple[Callable[[float], float], list[float]]:
    """Seeded random voltage profile: levels uniform in ``level_range`` (V), each held an integer
    number of seconds uniform in ``hold_range`` (ramp included), ``ramp`` s ramps between them."""
    levels: list[float] = []
    holds: list[float] = []
    total = 0.0
    while total <= t_end:
        levels.append(float(rng.uniform(*level_range)))
        holds.append(float(rng.integers(hold_range[0], hold_range[1] + 1)))
        total += holds[-1]
    return _profile(levels, holds, ramp, t_end)


@dataclass(frozen=True)
class Machine:
    """One simulated machine: its true plant, probes' offsets and fitted twin.

    Attributes:
        name: identifier used as the ``group`` of its runs.
        plant: the true machine (never used by the diagnosis).
        twin: twin parameters fitted on one healthy 2 h run.
        offset_a, offset_b: static offsets of the winding probes (°C).
        fit_rms: residual RMS of the fit (dict from ``FitResult.rms``).
        thermal_variant: which branch of the frozen thermal fit rule was used
            (``FitResult.thermal_variant``).
    """

    name: str
    plant: PlantParams
    twin: TwinParams
    offset_a: float
    offset_b: float
    fit_rms: Mapping[str, float] = field(default_factory=dict)
    thermal_variant: str = "joint"


@dataclass(frozen=True)
class FaultSpec:
    """One entry of the fault catalogue (all magnitudes illustrative).

    Attributes:
        kind: "overload", "friction", "cooling" (machine, relative step) or "offset", "drift",
            "stuck", "saturation", "noise" (sensor).
        channel: faulty channel of SENSOR_CHANNELS for a sensor fault, else None.
        size: relative step (machine), signed offset / value reached after 1 h of drift
            (A, rad/s or °C), rms of the added noise, or None (stuck, saturation).
        label: expected diagnosis.
        size_bin: 1, 2, 3 for small, medium, large; 0 when there is no size.
    """

    kind: str
    channel: str | None
    size: float | None
    label: str
    size_bin: int = 0


_MACHINE_SIZES = {
    "overload": (0.10, 0.20, 0.40),
    "friction": (1.0, 2.0, 4.0),
    "cooling": (0.15, 0.30, 0.50),
}
_MACHINE_LABELS = {
    "overload": LABEL_OVERLOAD,
    "friction": LABEL_OVERLOAD,
    "cooling": LABEL_COOLING,
}
_OFFSET_SIZES = {
    "current": (0.3, 0.6, 1.0),  # A
    "speed": (2.0, 5.0, 10.0),  # rad/s
    "temp_a": (1.0, 2.0, 4.0),  # °C
    "temp_b": (1.0, 2.0, 4.0),
}
_NOISE_SIZES = {
    "current": (0.5, 1.0, 2.0),  # A
    "speed": (0.5, 1.0, 2.0),  # rad/s (illustrative: the brief gives A and °C only)
    "temp_a": (0.5, 1.0, 2.0),  # °C
    "temp_b": (0.5, 1.0, 2.0),
    "t_amb": (0.5, 1.0, 2.0),
}


def fault_catalogue() -> list[FaultSpec]:
    """The fault catalogue with ground-truth labels and size bins (all magnitudes illustrative)."""
    specs: list[FaultSpec] = []
    for kind, sizes in _MACHINE_SIZES.items():
        specs += [
            FaultSpec(kind, None, s, _MACHINE_LABELS[kind], i + 1) for i, s in enumerate(sizes)
        ]
    for kind in ("offset", "drift"):
        for channel, sizes in _OFFSET_SIZES.items():
            if kind == "drift" and channel == "speed":
                continue  # not in the brief: speed-sensor faults are offsets only
            for i, s in enumerate(sizes):
                for sign in (1.0, -1.0):
                    specs.append(
                        FaultSpec(kind, channel, sign * s, label_sensor_faulty(channel), i + 1)
                    )
    for channel in SENSOR_CHANNELS:
        specs.append(FaultSpec("stuck", channel, None, LABEL_SENSOR_SUSPECT))
        specs.append(FaultSpec("saturation", channel, None, LABEL_SENSOR_SUSPECT))
    for channel, sizes in _NOISE_SIZES.items():
        specs += [
            FaultSpec("noise", channel, s, LABEL_SENSOR_SUSPECT, i + 1) for i, s in enumerate(sizes)
        ]
    return specs


def fault_spec(kind: str, channel: str | None = None, size: float | None = None) -> FaultSpec:
    """Build a ``FaultSpec`` with its expected label (and size bin if the size is catalogued).

    Machine faults ("overload", "friction", "cooling") take no channel; sensor faults need one of
    SENSOR_CHANNELS; "stuck" and "saturation" take no size; the others need one.
    """
    if kind in _MACHINE_SIZES:
        if channel is not None or size is None:
            raise ValueError(f"{kind!r} needs a size and no channel")
        label = _MACHINE_LABELS[kind]
    elif kind in ("offset", "drift", "stuck", "saturation", "noise"):
        if channel not in SENSOR_CHANNELS:
            raise ValueError(f"{kind!r} needs a channel among {SENSOR_CHANNELS}")
        if (size is None) != (kind in ("stuck", "saturation")):
            raise ValueError(f"{kind!r}: size is required unless stuck or saturation")
        label = (
            label_sensor_faulty(channel) if kind in ("offset", "drift") else LABEL_SENSOR_SUSPECT
        )
    else:
        raise ValueError(f"unknown fault kind {kind!r}")
    truth = GroundTruth(label, kind, 0.0, size, channel)
    try:
        bin_ = size_bin_of(truth)
    except ValueError:
        bin_ = 0  # a size outside the catalogue (e.g. typed in a dashboard)
    return FaultSpec(kind, channel, size, label, bin_)


def _channel_group(channel: str | None) -> str:
    if channel in ("temp_a", "temp_b"):
        return "sonde"
    return {"current": "courant", "speed": "vitesse", "t_amb": "ambiante"}.get(channel or "", "")


def family_of(truth: GroundTruth) -> str:
    """French name of a fault family (kind and channel group), used to tabulate results."""
    names = {
        "overload": "surcharge c_L",
        "friction": "frottement b",
        "cooling": "refroidissement R_th",
        "none": "sain",
    }
    if truth.kind in names:
        return names[truth.kind]
    sensor = {
        "offset": "décalage",
        "drift": "dérive",
        "stuck": "blocage",
        "saturation": "saturation",
        "noise": "bruit",
    }[truth.kind]
    return f"{sensor} ({_channel_group(truth.channel)})"


def size_bin_of(truth: GroundTruth) -> int:
    """Size bin 1, 2, 3 (small, medium, large) of a fault run from the catalogue, 0 if no size."""
    if truth.size is None:
        return 0
    for spec in fault_catalogue():
        if (
            spec.kind == truth.kind
            and spec.channel == truth.channel
            and spec.size is not None
            and abs(spec.size) == abs(truth.size)
        ):
            return spec.size_bin
    raise ValueError(f"size {truth.size} of {truth.kind!r} is not in the catalogue")


def _acquire(
    machine: Machine,
    run: PlantRun,
    rng: np.random.Generator,
    faults: Mapping[str, Sequence[SensorFault]],
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.bool_]]]:
    """Measure the five sensor channels of a plant run; one shared Generator, fixed order."""
    q = encoder_speed_resolution(ENCODER_PPR, ENCODER_GATE_S)
    half = 2**15 * q  # 16-bit converter whose step is exactly q
    chains = {
        "current": current_chain(FE),
        "speed": AcquisitionChain(FE, adc=Adc(16, -half, half)),
        "temp_a": AcquisitionChain(FE, adc=PROBE_ADC, noise_rms=PROBE_NOISE),
        "temp_b": AcquisitionChain(FE, adc=PROBE_ADC, noise_rms=PROBE_NOISE),
        "t_amb": AcquisitionChain(FE, adc=PROBE_ADC, noise_rms=AMBIENT_NOISE),
    }
    analog = _analog(machine, run)
    measured: dict[str, NDArray[np.float64]] = {}
    saturated: dict[str, NDArray[np.bool_]] = {}
    for name in SENSOR_CHANNELS:
        res = chains[name].acquire(analog[name], FE, rng=rng, faults=faults.get(name, ()))
        measured[name] = res.x
        saturated[name] = res.saturated
    return measured, saturated


def _analog(machine: Machine, run: PlantRun) -> dict[str, NDArray[np.float64]]:
    return {
        "current": run.current,
        "speed": run.speed,
        "temp_a": run.temperature + machine.offset_a,
        "temp_b": run.temperature + machine.offset_b,
        "t_amb": run.t_amb + AMBIENT_OFFSET,
    }


def smooth_ambient(
    t_amb: NDArray[np.float64], window: int = AMBIENT_SMOOTHING
) -> NDArray[np.float64]:
    """Causal moving average of the ambient probe over ``window`` samples (°C).

    The twin takes this smoothed reading as input: the probe noise (0.1 °C rms) would make the
    ODE solver about 10 times slower for no gain, since the ambient varies over hours. Causal
    (expanding mean at the start), so it could run online.
    """
    csum = np.cumsum(np.insert(np.asarray(t_amb, dtype=float), 0, 0.0))
    n = np.arange(1, csum.size)
    lo = np.maximum(0, n - window)
    return (csum[n] - csum[lo]) / (n - lo)


def _predict(
    machine: Machine,
    t: NDArray[np.float64],
    u: Callable[[float], float],
    corners: Sequence[float],
    measured: Mapping[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    temp0 = float(np.mean(0.5 * (measured["temp_a"][:10] + measured["temp_b"][:10])))
    amb = smooth_ambient(measured["t_amb"])
    pred = predict(machine.twin, t, u, amb, breakpoints=corners, temp0=temp0)
    star = predict_temperature(
        machine.twin, t, measured["current"], amb, speed=pred.speed, temp0=temp0
    )
    return {
        "current": pred.current,
        "speed": pred.speed,
        "temperature": pred.temperature,
        "temp_a_star": star,
        "temp_b_star": star,  # same array: the twin has a single thermal model
    }


def _sensor_fault(
    spec: FaultSpec, onset: float, t: NDArray[np.float64], analog: NDArray[np.float64]
) -> SensorFault:
    size = spec.size
    if spec.kind == "offset" and size is not None:
        return Offset(start=onset, offset=size)
    if spec.kind == "drift" and size is not None:
        return Drift(start=onset, rate=size / 3600.0)  # reaches ``size`` one hour after onset
    if spec.kind == "stuck":
        return Stuck(start=onset)
    if spec.kind == "saturation":
        # Clip at the median of the post-onset signal: a flat top whatever the profile.
        return Saturation(start=onset, high=float(np.median(analog[t >= onset])))
    if spec.kind == "noise" and size is not None:
        return AddedNoise(start=onset, rms=size)
    raise ValueError(f"cannot build a sensor fault from {spec}")


def _simulate_measured(
    machine: Machine,
    rng: np.random.Generator,
    duration: float,
    specs: Sequence[FaultSpec],
    onset: float | None,
) -> tuple[
    NDArray[np.float64],
    Callable[[float], float],
    list[float],
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.bool_]],
]:
    u, corners = random_profile(rng, duration)
    t = np.arange(0.0, duration, 1.0 / FE)
    machine_faults: list[MachineFault] = []
    for spec in specs:
        if onset is not None and spec.kind in _MACHINE_SIZES and spec.size:
            machine_faults.append(MachineFault(spec.kind, onset, spec.size))  # type: ignore[arg-type]
    plant_run = simulate_plant(machine.plant, t, u, breakpoints=corners, faults=machine_faults)
    faults: dict[str, list[SensorFault]] = {}
    for spec in specs:
        if onset is not None and spec.channel is not None:
            analog = _analog(machine, plant_run)[spec.channel]
            faults.setdefault(spec.channel, []).append(_sensor_fault(spec, onset, t, analog))
    measured, saturated = _acquire(machine, plant_run, rng, faults)
    return t, u, corners, {**measured, "voltage": plant_run.voltage}, saturated


def generate_run(
    machine: Machine,
    rng: np.random.Generator,
    spec: FaultSpec | None = None,
    *,
    duration: float = RUN_S,
    onset: float | None = None,
    extra: Sequence[FaultSpec] = (),
) -> SlowRun:
    """One 1 h run of ``machine`` at 1 Hz (software simulation): healthy if ``spec`` is None.

    The voltage profile is random (``random_profile``); the onset is uniform in [900, 2100] s
    unless given. The twin's predictions use the machine's fitted twin. ``extra`` faults start
    at the same onset (used for the known-limit case of a common-mode probe fault); the ground
    truth is that of ``spec``.
    """
    if spec is not None and onset is None:
        onset = float(rng.uniform(*ONSET_RANGE))
    t, u, corners, measured, saturated = _simulate_measured(
        machine, rng, duration, [] if spec is None else [spec, *extra], onset
    )
    saturated_all = {name: saturated.get(name, np.zeros(t.size, dtype=bool)) for name in measured}
    if spec is None:
        truth = GroundTruth(label="sain")
    else:
        truth = GroundTruth(
            label=spec.label,
            kind=spec.kind,
            onset_s=onset,
            size=spec.size,
            channel=spec.channel,
        )
    return SlowRun(
        t=t,
        measured=measured,
        saturated=saturated_all,
        predicted=_predict(machine, t, u, corners, measured),
        truth=truth,
    )


def make_machine(
    seed: int,
    name: str | None = None,
    nominal: TwinParams = ILLUSTRATIVE_TWIN,
    cooling_range: tuple[float, float] | None = None,
) -> Machine:
    """Draw a plant and its probes, then fit the twin on one healthy 2 h run (about 20 s).

    The probe offsets use ``pt100_tolerance`` (class A, at 60 °C) and the installation offset of
    probe B (illustrative). The fit uses the mean of the two probes as temperature.
    """
    rng = np.random.default_rng(seed)
    plant = draw_plant(nominal, rng)
    if cooling_range is not None:  # robustness study (exploratory): own stream, so the
        lo, hi = cooling_range  # rest of the machine is the same as without it
        plant = replace(plant, cooling=float(np.random.default_rng([seed, 7]).uniform(lo, hi)))
    tol = float(pt100_tolerance(CLASS_A_TEMPERATURE, "A"))
    offset_a = float(rng.uniform(-tol, tol))
    offset_b = float(rng.uniform(-tol, tol)) + float(
        rng.uniform(-INSTALLATION_OFFSET, INSTALLATION_OFFSET)
    )
    bare = Machine(name or f"M{seed}", plant, nominal, offset_a, offset_b)
    t, _, _, meas, _ = _simulate_measured(bare, rng, FIT_S, [], None)
    fit = fit_twin(
        t,
        meas["voltage"],
        meas["current"],
        meas["speed"],
        0.5 * (meas["temp_a"] + meas["temp_b"]),
        meas["t_amb"],
        nominal,
    )
    return Machine(
        bare.name, plant, fit.params, offset_a, offset_b, dict(fit.rms), fit.thermal_variant
    )
