"""Signature table of the dashboard: expected states and how an observed row is read."""

import pytest

from motor_twin.dashboard.model import (
    RESIDUAL_COLUMNS,
    SIGNATURE_ROWS,
    SignatureRow,
    cell_matches,
    matching_rows,
    observed_state,
    read_signature,
)
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_UNDETERMINED,
    label_sensor_faulty,
)


def observed(r_i: str, r_w: str, r_t: str, r_ts: str) -> dict[str, str]:
    return dict(zip(RESIDUAL_COLUMNS, (r_i, r_w, r_t, r_ts), strict=True))


def test_observed_state_follows_alarm_time_and_direction() -> None:
    assert observed_state(None, 0, 100.0) == "0"
    assert observed_state(120.0, 1, 100.0) == "0"  # alarm after the cursor: not seen yet
    assert observed_state(80.0, 1, 100.0) == "+"
    assert observed_state(80.0, -1, 100.0) == "-"


def test_cell_matches() -> None:
    assert cell_matches("c", "+") and cell_matches("c", "0")
    assert cell_matches("!", "+") and cell_matches("!", "-") and not cell_matches("!", "0")
    assert cell_matches("+", "+") and not cell_matches("+", "-")
    with pytest.raises(ValueError, match="observed state"):
        cell_matches("+", "!")


@pytest.mark.parametrize(
    ("row", "label"),
    [
        (observed("0", "0", "0", "0"), LABEL_HEALTHY),
        (observed("+", "-", "+", "-"), LABEL_OVERLOAD),  # thermal columns are not used
        (observed("+", "-", "0", "0"), LABEL_OVERLOAD),
        (observed("0", "0", "+", "+"), LABEL_COOLING),
        (observed("-", "0", "0", "+"), label_sensor_faulty("current")),
        (observed("0", "+", "+", "0"), label_sensor_faulty("speed")),
        (observed("0", "0", "0", "-"), LABEL_UNDETERMINED),  # no row matches
        (observed("+", "+", "0", "0"), LABEL_UNDETERMINED),  # r_w the wrong way for overload
    ],
)
def test_read_signature(row: dict[str, str], label: str) -> None:
    assert read_signature(row) == label


def test_each_observed_row_matches_at_most_one_table_row() -> None:
    states = ("+", "-", "0")
    for a in states:
        for b in states:
            for c in states:
                for d in states:
                    assert len(matching_rows(observed(a, b, c, d))) <= 1


def test_rows_are_validated() -> None:
    assert {r.label for r in SIGNATURE_ROWS} >= {LABEL_HEALTHY, LABEL_OVERLOAD, LABEL_COOLING}
    with pytest.raises(ValueError, match="expected must give"):
        SignatureRow("x", "", {"r_i": "0"})
    with pytest.raises(ValueError, match="unknown expected"):
        SignatureRow("x", "", dict.fromkeys(RESIDUAL_COLUMNS, "?"))
