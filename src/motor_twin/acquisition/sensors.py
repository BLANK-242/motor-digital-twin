"""Sensor presets from manufacturer datasheets, and the temperature uncertainty budget.

The presets come from ``docs/capteurs/choix_capteurs.md``. Each one carries a status:
``"verified"`` (read twice in the manufacturer PDF, section 9 of the note), ``"first_reading"``
(read once) or ``"illustrative"`` (chosen, no datasheet). The ADC settings of the chain builders
are illustrative. The budget follows the GUM approach: standard uncertainties combined by root
sum of squares, then expanded with a coverage factor k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .chain import AcquisitionChain, Adc, AntiAliasingFilter

__all__ = [
    "ACS724_20AB",
    "E6B2_CWZ6C_600",
    "G0",
    "IIS3DWB",
    "PCB_352C33",
    "TMP117",
    "BudgetLine",
    "SensorSpec",
    "TemperatureBudget",
    "accelerometer_chain",
    "current_chain",
    "encoder_speed_resolution",
    "pt100_tolerance",
    "temperature_budget",
]

G0 = 9.80665  # standard gravity (m/s² per g), exact by definition


@dataclass(frozen=True)
class SensorSpec:
    """Specification of one sensor, with the provenance of its values.

    Attributes:
        key: short identifier, e.g. "acs724_20ab".
        part, manufacturer: as written in the datasheet.
        quantity: "current", "acceleration", "temperature" or "speed".
        unit: unit of the measured quantity ("A", "m/s²", "°C", "rad/s").
        range_min, range_max: measurement range (unit).
        bandwidth_hz: signal bandwidth (Hz), or None if not given.
        noise_rms: rms noise (unit) over noise_bandwidth_hz (Hz), or None.
        noise_bandwidth_hz: bandwidth of noise_rms (Hz), or None.
        noise_density: noise density (unit/√Hz), or None.
        source_url: the manufacturer document the values were read in.
        status: "verified", "first_reading" or "illustrative".
        notes: other datasheet values worth keeping (free text).
    """

    key: str
    part: str
    manufacturer: str
    quantity: str
    unit: str
    range_min: float
    range_max: float
    bandwidth_hz: float | None
    noise_rms: float | None
    noise_bandwidth_hz: float | None
    noise_density: float | None
    source_url: str
    status: str
    notes: str = ""

    def noise_over(self, bandwidth_hz: float) -> float:
        """RMS noise over a bandwidth B (Hz), white noise assumed.

        n = ρ·√B with a density ρ (unit/√Hz), else n = n0·√(B/B0) with the datasheet's rms
        value n0 (unit) over B0 (Hz). ValueError if the sensor has neither.
        """
        if not math.isfinite(bandwidth_hz) or bandwidth_hz < 0:
            raise ValueError("bandwidth_hz must be finite and >= 0")
        if self.noise_density is not None:
            return self.noise_density * math.sqrt(bandwidth_hz)
        if self.noise_rms is not None and self.noise_bandwidth_hz:
            return self.noise_rms * math.sqrt(bandwidth_hz / self.noise_bandwidth_hz)
        raise ValueError(f"noise is not specified for {self.key}")


ACS724_20AB = SensorSpec(
    key="acs724_20ab",
    part="ACS724LLCTR-20AB",
    manufacturer="Allegro MicroSystems",
    quantity="current",
    unit="A",
    range_min=-20.0,
    range_max=20.0,
    bandwidth_hz=120e3,
    noise_rms=25e-3,
    noise_bandwidth_hz=18e3,
    noise_density=None,
    source_url="https://www.allegromicro.com/-/media/files/datasheets/acs724-datasheet.pdf",
    status="verified",
    notes="100 mV/A at 5 V; total error ±0.8 % typ (3σ), limits ±2 % (25 to 150 °C).",
)

IIS3DWB = SensorSpec(
    key="iis3dwb",
    part="IIS3DWB",
    manufacturer="STMicroelectronics",
    quantity="acceleration",
    unit="m/s²",
    range_min=-16 * G0,
    range_max=16 * G0,
    bandwidth_hz=6.3e3,
    noise_rms=None,
    noise_bandwidth_hz=None,
    noise_density=75e-6 * G0,
    source_url="https://www.st.com/resource/en/datasheet/iis3dwb.pdf",
    status="verified",
    notes="Bandwidth 5 kHz min, 6.3 kHz typical (±3 dB); ODR 26.667 kHz; 75 µg/√Hz (3 axes).",
)

PCB_352C33 = SensorSpec(
    key="pcb_352c33",
    part="352C33",
    manufacturer="PCB Piezotronics",
    quantity="acceleration",
    unit="m/s²",
    range_min=-50 * G0,
    range_max=50 * G0,
    bandwidth_hz=10e3,
    noise_rms=0.00015 * G0,
    noise_bandwidth_hz=10e3,
    noise_density=None,
    source_url="https://Pcb.com/contentStore/docs/pcb_corporate/vibration/products/manuals/352c33.pdf",
    status="first_reading",
    notes="Only 100 mV/g and 0.5 Hz to 10 kHz were verified twice; range and noise: first reading.",
)

TMP117 = SensorSpec(
    key="tmp117",
    part="TMP117",
    manufacturer="Texas Instruments",
    quantity="temperature",
    unit="°C",
    range_min=-55.0,
    range_max=150.0,
    bandwidth_hz=None,
    noise_rms=None,
    noise_bandwidth_hz=None,
    noise_density=None,
    source_url="https://www.ti.com/lit/ds/symlink/tmp117.pdf",
    status="verified",
    notes="±0.1 °C max from −20 to 50 °C; resolution 7.8125e-3 °C; conversion 15.5 ms typical.",
)

E6B2_CWZ6C_600 = SensorSpec(
    key="e6b2_cwz6c_600",
    part="E6B2-CWZ6C",
    manufacturer="Omron",
    quantity="speed",
    unit="rad/s",
    range_min=0.0,
    range_max=6000 * 2 * math.pi / 60,
    bandwidth_hz=100e3,
    noise_rms=None,
    noise_bandwidth_hz=None,
    noise_density=None,
    source_url="https://assets.omron.com/m/4e9b785b62076bef/original/E6B2_C_Q085-E1-03A-pdf.pdf",
    status="first_reading",
    notes="600 P/R; 100 kHz maximum response frequency; 6000 rpm maximum.",
)


def pt100_tolerance(temperature_c: float | ArrayLike, cls: str) -> float | NDArray[np.float64]:
    """Tolerance of a Pt100 element (IEC 60751, as quoted by TE Connectivity).

    tol = a + b·|T|, with T the temperature (°C) and tol in °C: class A, a = 0.15 °C and
    b = 0.002 (valid from −30 to +300 °C); class B, a = 0.3 °C and b = 0.005 (valid from −50 to
    +600 °C). ValueError outside the range or for another class.
    """
    limits = {"A": (0.15, 0.002, -30.0, 300.0), "B": (0.3, 0.005, -50.0, 600.0)}
    if cls not in limits:
        raise ValueError("cls must be 'A' or 'B'")
    a, b, low, high = limits[cls]
    values = np.asarray(temperature_c, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < low) or np.any(values > high):
        raise ValueError(f"temperature is outside the class {cls} range [{low}, {high}] °C")
    result = a + b * np.abs(values)
    return float(result) if result.ndim == 0 else np.asarray(result, dtype=np.float64)


def encoder_speed_resolution(ppr: int, gate_s: float) -> float:
    """Speed step of pulse counting over a gate time: Δω = 2π / (P·τ) (rad/s).

    P: pulses per revolution (encoder resolution); τ: gate time (s).
    """
    if isinstance(ppr, bool) or not isinstance(ppr, int) or ppr < 1:
        raise ValueError("ppr must be an integer >= 1")
    if not math.isfinite(gate_s) or gate_s <= 0:
        raise ValueError("gate_s must be finite and > 0")
    return 2 * math.pi / (ppr * gate_s)


def current_chain(
    fe: float, *, spec: SensorSpec = ACS724_20AB, adc_bits: int = 16
) -> AcquisitionChain:
    """Chain for the current sensor sampled at fe (Hz).

    No anti-aliasing filter: the slow current channel is averaged before sampling, so its noise
    is the sensor's noise over fe/2. The ADC (adc_bits over the sensor range) is illustrative.
    """
    return AcquisitionChain(
        fe, adc=Adc(adc_bits, spec.range_min, spec.range_max), noise_rms=spec.noise_over(fe / 2)
    )


def accelerometer_chain(
    fe: float, *, spec: SensorSpec = IIS3DWB, adc_bits: int = 16
) -> AcquisitionChain:
    """Chain for an accelerometer sampled at fe (Hz).

    Anti-aliasing Butterworth of order 4 with cutoff min(sensor bandwidth, 0.4·fe); noise over
    fe/2 from the datasheet; illustrative ADC over the sensor range. The caller must give the
    analog signal on a grid with fs_analog ≥ 20·cutoff (see chain.py).
    """
    if spec.bandwidth_hz is None:
        raise ValueError(f"{spec.key} has no bandwidth")
    cutoff = min(spec.bandwidth_hz, 0.4 * fe)
    return AcquisitionChain(
        fe,
        aa_filter=AntiAliasingFilter(cutoff, 4),
        adc=Adc(adc_bits, spec.range_min, spec.range_max),
        noise_rms=spec.noise_over(fe / 2),
    )


@dataclass(frozen=True)
class BudgetLine:
    """One source of uncertainty of a temperature reading.

    Attributes:
        name: French name of the source.
        half_width: half-width of its error interval (°C), or one standard deviation if normal.
        distribution: "uniforme" or "normale".
        standard_u: standard uncertainty u (°C): half_width/√3 if uniform, half_width if normal.
        status: "verified", "first_reading" or "illustrative".
        per_probe: True if each probe has its own, independent error of this kind (class,
            quantization, noise); False for the installation gradient, shared by the pair.
    """

    name: str
    half_width: float
    distribution: str
    standard_u: float
    status: str
    per_probe: bool = True


@dataclass(frozen=True)
class TemperatureBudget:
    """Uncertainty budget of one winding-temperature probe, and of a pair at the same place.

    Attributes:
        temperature_c: the temperature the budget is computed at (°C).
        lines: the sources of uncertainty.
        combined_u: u_c = √(Σ u_i²) for one probe (°C).
        k: coverage factor (k = 2 gives about 95 % for a normal distribution).
        expanded_u: U = k·u_c (°C).
        pair_expanded_u: U_AB = k·√(2·Σ u_probe² + u_installation²) (°C), the expected bound of
            |T_A − T_B| for two healthy probes: their own errors are independent, and the
            temperature gradient between the two positions enters once.
    """

    temperature_c: float
    lines: tuple[BudgetLine, ...]
    combined_u: float
    k: float
    expanded_u: float
    pair_expanded_u: float


def temperature_budget(
    temperature_c: float,
    cls: str = "A",
    *,
    converter_lsb_c: float = 0.03125,
    noise_rms_c: float = 0.05,
    installation_c: float = 0.5,
    k: float = 2.0,
) -> TemperatureBudget:
    """GUM budget of a Pt100 winding probe at temperature_c (°C).

    Sources: the probe class (IEC 60751, uniform, verified); the converter quantization (half
    an LSB, uniform; the MAX31865 resolution is NOT verified, so 0.03125 °C is a placeholder to
    confirm on its datasheet); the measurement noise (normal, illustrative); the installation
    gradient between the two probe positions (uniform, illustrative).
    """
    values = (temperature_c, converter_lsb_c, noise_rms_c, installation_c, k)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("budget inputs must be finite")
    if converter_lsb_c <= 0 or noise_rms_c <= 0 or installation_c <= 0 or k <= 0:
        raise ValueError("converter_lsb_c, noise_rms_c, installation_c and k must be > 0")
    tol = float(pt100_tolerance(temperature_c, cls))
    lines = (
        BudgetLine(
            f"classe {cls} de la sonde (IEC 60751)", tol, "uniforme", tol / math.sqrt(3), "verified"
        ),
        BudgetLine(
            "quantification du convertisseur",
            converter_lsb_c / 2,
            "uniforme",
            converter_lsb_c / (2 * math.sqrt(3)),
            "illustrative",
        ),
        BudgetLine("bruit de mesure", noise_rms_c, "normale", noise_rms_c, "illustrative"),
        BudgetLine(
            "installation (gradient entre les deux sondes)",
            installation_c,
            "uniforme",
            installation_c / math.sqrt(3),
            "illustrative",
            per_probe=False,
        ),
    )
    u_c = math.sqrt(sum(line.standard_u**2 for line in lines))
    per_probe = sum(line.standard_u**2 for line in lines if line.per_probe)
    shared = sum(line.standard_u**2 for line in lines if not line.per_probe)
    return TemperatureBudget(
        temperature_c=temperature_c,
        lines=lines,
        combined_u=u_c,
        k=k,
        expanded_u=k * u_c,
        pair_expanded_u=k * math.sqrt(2 * per_probe + shared),
    )
