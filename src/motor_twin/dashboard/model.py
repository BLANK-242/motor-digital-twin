"""View model of the dashboard: the fault-signature table and how an observed signature is read.

Pure functions (no Streamlit), so they are tested like the rest of the package.

The table lists, for each diagnosis, the state each residual must be in (spec §7.0, D3, as
used by the decision rules): "+" high, "-" low, "0" normal, "!" high or low, "c" not used to
decide (conditional: it depends on effects the twin does not model). The observed row is read
from the persistent alarms up to the cursor: "+" or "-" by the alarm's direction, "0" without
alarm.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_UNDETERMINED,
    label_sensor_faulty,
)

__all__ = [
    "RESIDUAL_COLUMNS",
    "SIGNATURE_ROWS",
    "SignatureRow",
    "cell_matches",
    "matching_rows",
    "observed_state",
    "read_signature",
]

RESIDUAL_COLUMNS: tuple[str, ...] = ("r_i", "r_w", "r_T", "r_Ts")
"""Residual keys of the table: current, speed, temperature from the predicted current, and
temperature from the measured current (the two probes averaged when they agree)."""

STATES = ("+", "-", "0")
EXPECTED = ("+", "-", "0", "!", "c")


@dataclass(frozen=True)
class SignatureRow:
    """One row of the table: a diagnosis label and the expected state of each residual."""

    label: str
    detail: str
    expected: Mapping[str, str]

    def __post_init__(self) -> None:
        if set(self.expected) != set(RESIDUAL_COLUMNS):
            raise ValueError(f"expected must give a state for {RESIDUAL_COLUMNS}")
        bad = {v for v in self.expected.values() if v not in EXPECTED}
        if bad:
            raise ValueError(f"unknown expected states {bad}")


def _row(label: str, detail: str, r_i: str, r_w: str, r_t: str, r_ts: str) -> SignatureRow:
    return SignatureRow(
        label, detail, dict(zip(RESIDUAL_COLUMNS, (r_i, r_w, r_t, r_ts), strict=True))
    )


SIGNATURE_ROWS: tuple[SignatureRow, ...] = (
    _row(LABEL_HEALTHY, "aucun résidu en alarme", "0", "0", "0", "0"),
    _row(LABEL_OVERLOAD, "charge c_L ou frottement b en hausse", "+", "-", "c", "c"),
    _row(LABEL_COOLING, "résistance thermique R_th en hausse", "0", "0", "+", "+"),
    _row(label_sensor_faulty("current"), "décalage ou dérive", "!", "0", "c", "c"),
    _row(label_sensor_faulty("speed"), "décalage ou dérive", "0", "!", "c", "c"),
)
"""Decision table of the slow channels. A faulty temperature probe is isolated earlier, by the
probe pair (step 2), so it has no row here."""


def observed_state(alarm_time: float | None, direction: int, t: float) -> str:
    """State of one residual at time t (s): its alarm direction if it alarmed by t, else "0"."""
    if alarm_time is None or alarm_time > t:
        return "0"
    return "+" if direction >= 0 else "-"


def cell_matches(expected: str, observed: str) -> bool:
    """Whether an observed state ("+", "-", "0") satisfies an expected one."""
    if observed not in STATES:
        raise ValueError(f"observed state must be one of {STATES}, got {observed!r}")
    if expected == "c":
        return True
    if expected == "!":
        return observed in ("+", "-")
    return expected == observed


def matching_rows(
    observed: Mapping[str, str], rows: Sequence[SignatureRow] = SIGNATURE_ROWS
) -> list[SignatureRow]:
    """Rows whose every expected state is satisfied by the observed signature."""
    return [
        r for r in rows if all(cell_matches(r.expected[c], observed[c]) for c in RESIDUAL_COLUMNS)
    ]


def read_signature(
    observed: Mapping[str, str], rows: Sequence[SignatureRow] = SIGNATURE_ROWS
) -> str:
    """Label read from the table: the only matching row, else « indéterminé »."""
    found = matching_rows(observed, rows)
    return found[0].label if len(found) == 1 else LABEL_UNDETERMINED
