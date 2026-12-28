"""Bearing fault frequencies (fréquences de défaut de roulement) of an ideal ball bearing.

Software-simulation tool. The geometry (N_b, d, D, phi) must come from the bearing's
datasheet: this module never provides a default geometry.

Formulas (spec §7.5), with phi converted from degrees to radians::

    BPFO = (N_b/2) * fr * (1 - (d/D) * cos(phi))          outer race (bague extérieure)
    BPFI = (N_b/2) * fr * (1 + (d/D) * cos(phi))          inner race (bague intérieure)
    BSF  = (D/(2d)) * fr * (1 - (d/D)^2 * cos(phi)^2)     ball spin (rotation de la bille)
    FTF  = (fr/2) * (1 - (d/D) * cos(phi))                cage (train fondamental)

Symbols and units: N_b number of balls (-); d ball diameter (any length unit, same as D);
D pitch diameter (diamètre primitif); phi contact angle (degrees in the API, radians inside);
fr shaft rotation frequency (Hz); all four results in Hz. Assumes a stationary outer race,
a rotating inner race and pure rolling (no slip).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["BearingGeometry", "FaultFrequencies", "fault_frequencies"]


@dataclass(frozen=True)
class BearingGeometry:
    """Bearing geometry from a datasheet.

    Attributes:
        n_balls: number of rolling elements N_b, integer >= 1.
        ball_diameter: ball diameter d, > 0 (same length unit as pitch_diameter).
        pitch_diameter: pitch diameter D, > ball_diameter.
        contact_angle_deg: contact angle phi in degrees, 0 <= phi <= 90.
    """

    n_balls: int
    ball_diameter: float
    pitch_diameter: float
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.n_balls, bool) or not isinstance(self.n_balls, int) or self.n_balls < 1:
            raise ValueError(f"n_balls must be an integer >= 1, got {self.n_balls!r}")
        d, big_d = self.ball_diameter, self.pitch_diameter
        if not (math.isfinite(d) and d > 0):
            raise ValueError(f"ball_diameter must be positive and finite, got {d}")
        if not (math.isfinite(big_d) and big_d > d):
            raise ValueError(f"pitch_diameter must be finite and > ball_diameter, got {big_d}")
        if not (math.isfinite(self.contact_angle_deg) and 0.0 <= self.contact_angle_deg <= 90.0):
            raise ValueError(f"contact_angle_deg must be in [0, 90], got {self.contact_angle_deg}")


@dataclass(frozen=True)
class FaultFrequencies:
    """Fault frequencies (Hz): outer race, inner race, ball spin, cage."""

    bpfo: float
    bpfi: float
    bsf: float
    ftf: float


def fault_frequencies(geometry: BearingGeometry, fr: float) -> FaultFrequencies:
    """Fault frequencies (Hz) of an ideal ball bearing at shaft frequency fr (Hz).

    Args:
        geometry: bearing geometry (N_b, d, D, phi in degrees).
        fr: shaft rotation frequency fr (Hz), positive and finite.
    """
    if not (math.isfinite(fr) and fr > 0):
        raise ValueError(f"fr must be positive and finite, got {fr}")
    ratio = geometry.ball_diameter / geometry.pitch_diameter  # d/D (-)
    cos_phi = math.cos(math.radians(geometry.contact_angle_deg))
    n = geometry.n_balls
    return FaultFrequencies(
        bpfo=0.5 * n * fr * (1.0 - ratio * cos_phi),
        bpfi=0.5 * n * fr * (1.0 + ratio * cos_phi),
        bsf=fr / (2.0 * ratio) * (1.0 - (ratio * cos_phi) ** 2),
        ftf=0.5 * fr * (1.0 - ratio * cos_phi),
    )
