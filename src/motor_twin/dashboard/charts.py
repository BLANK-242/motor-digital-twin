"""Altair charts of the dashboard: measured signals against the twin, normalised residuals.

One y axis per chart. Series identity is carried by the HTML legend above the
charts (``views.legend``) and by the tooltip, never by color alone. French number format through
Vega expressions (decimal comma). Data are drawn up to the time cursor; both axes stay fixed over
the whole run so nothing jumps while the cursor moves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .pipeline import DURATION_S, RunView

__all__ = [
    "MEASURED",
    "PROBE_B",
    "RESIDUAL_UNITS",
    "SIGNAL_PANELS",
    "TWIN",
    "Series",
    "SignalPanel",
    "minmax_decimate",
    "residual_chart",
    "residual_frame",
    "signal_chart",
    "signal_frame",
]

FONT = "Atkinson Hyperlegible Next, Segoe UI, sans-serif"
INK = "#1C232B"
MUTED = "#56606B"
LINE = "#D3D9E0"
SUNKEN = "#E8ECF0"
SURFACE = "#FFFFFF"
TWIN = "#1B64BE"  # accent: everything the twin computes
MEASURED = "#7A828C"  # what a sensor reports
PROBE_B = "#3E4650"  # second winding probe

T_MAX_MIN = DURATION_S / 60.0


def minmax_decimate(
    frame: pd.DataFrame, columns: Sequence[str], n_buckets: int = 240
) -> pd.DataFrame:
    """Keep each bucket's endpoints and extrema so every excursion remains visible.

    Peaks drive the alarm reading, so retaining every column's min and max preserves every
    excursion; retaining the first and last sample also makes the trace reach the cursor.
    """
    if n_buckets < 1:
        raise ValueError("n_buckets must be at least 1")
    if len(frame) <= 2 * n_buckets:
        return frame.reset_index(drop=True).copy()

    kept: set[int] = set()
    arrays = [frame[column].to_numpy() for column in columns]
    for bucket in np.array_split(np.arange(len(frame)), n_buckets):
        if bucket.size == 0:
            continue
        kept.add(int(bucket[0]))
        kept.add(int(bucket[-1]))
        for array in arrays:
            values = array[bucket]
            finite = np.flatnonzero(~pd.isna(values))
            if finite.size:
                valid_values = values[finite]
                kept.add(int(bucket[finite[int(np.argmin(valid_values))]]))
                kept.add(int(bucket[finite[int(np.argmax(valid_values))]]))
    positions = np.array(sorted(kept), dtype=np.intp)
    return frame.iloc[positions].reset_index(drop=True)


def _until(full: pd.DataFrame, t_s: float) -> pd.DataFrame:
    """Rows of a time-sorted frame with t_s (s) up to and including the cursor."""
    end = int(np.searchsorted(full["t_s"].to_numpy(), t_s, side="right"))
    return full.iloc[:end]


def _hover_rows(data: pd.DataFrame, step: int = 10) -> pd.DataFrame:
    """Return a light hover grid, always including the final visible row."""
    if step < 1:
        raise ValueError("step must be at least 1")
    positions = list(range(0, len(data), step))
    if len(data) and (not positions or positions[-1] != len(data) - 1):
        positions.append(len(data) - 1)
    return data.iloc[positions].reset_index(drop=True)


def _bucket_band(data: pd.DataFrame, column: str, n_buckets: int = 240) -> pd.DataFrame:
    """Summarise a measured signal into time buckets with a min/max envelope."""
    if n_buckets < 1:
        raise ValueError("n_buckets must be at least 1")
    count = len(data) if len(data) <= 2 * n_buckets else n_buckets
    rows: list[dict[str, float]] = []
    for positions in np.array_split(np.arange(len(data)), count) if count else []:
        if not positions.size:
            continue
        times = data["t_s"].iloc[positions].to_numpy(dtype=float)
        values = data[column].iloc[positions].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "t_s": float(times[-1]),
                "t_min": float(np.mean(times) / 60.0),
                "lo": float(finite.min()) if finite.size else float("nan"),
                "hi": float(finite.max()) if finite.size else float("nan"),
                "mid": float(finite.mean()) if finite.size else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=["t_s", "t_min", "lo", "hi", "mid"])


@dataclass(frozen=True)
class Series:
    column: str
    label: str
    color: str
    width: float
    dash: tuple[int, ...] = ()


@dataclass(frozen=True)
class SignalPanel:
    title: str
    unit: str
    digits: int
    series: tuple[Series, ...]


SIGNAL_PANELS: dict[str, SignalPanel] = {
    "current": SignalPanel(
        "Courant d’induit",
        "A",
        2,
        (
            Series("mesure", "Capteur de courant", MEASURED, 1.5),
            Series("jumeau", "Jumeau", TWIN, 2),
        ),
    ),
    "speed": SignalPanel(
        "Vitesse de rotation",
        "rad/s",
        1,
        (
            Series("mesure", "Capteur de vitesse", MEASURED, 1.5),
            Series("jumeau", "Jumeau", TWIN, 2),
        ),
    ),
    "temp": SignalPanel(
        "Température du bobinage",
        "°C",
        2,
        (
            Series("sonde_a", "Sonde A", MEASURED, 1.5),
            Series("sonde_b", "Sonde B", PROBE_B, 1.5, (4, 2)),
            Series("jumeau", "Jumeau", TWIN, 2),
        ),
    ),
}

RESIDUAL_UNITS = {"r_i": "A", "r_w": "rad/s", "r_T": "°C", "r_Ts": "°C", "d_AB": "°C"}

# Vega expressions for French text: decimal comma; time as "23 min 40 s".
_AXIS_FR = "replace(datum.label, '.', ',')"
_TIME_FR = (
    "datum.t_s % 60 == 0 ? floor(datum.t_s / 60) + ' min' "
    ": floor(datum.t_s / 60) + ' min ' + (datum.t_s % 60) + ' s'"
)


def _num_fr(field: str, digits: int) -> str:
    return f"replace(format(datum.{field}, '.{digits}f'), '.', ',')"


def signal_frame(view: RunView, panel: str) -> pd.DataFrame:
    """Wide table of one signal panel over the whole run: t_s, t_min and one column per series."""
    ch = view.channels
    if panel == "current":
        cols = {"mesure": ch["current"].measured, "jumeau": ch["current"].predicted}
    elif panel == "speed":
        cols = {"mesure": ch["speed"].measured, "jumeau": ch["speed"].predicted}
    elif panel == "temp":
        cols = {
            "sonde_a": ch["temp_a"].measured,
            "sonde_b": ch["temp_b"].measured,
            "jumeau": ch["temp_a"].predicted,
        }
    else:
        raise ValueError(f"unknown panel {panel!r}")
    return pd.DataFrame({"t_s": view.t, "t_min": view.t / 60.0, **cols})


def residual_frame(view: RunView, key: str) -> pd.DataFrame:
    """Residual r (its unit) and normalised residual z (-) over the whole run."""
    rv = view.residuals[key]
    return pd.DataFrame({"t_s": view.t, "t_min": view.t / 60.0, "r": rv.r, "z": rv.z})


def _x() -> alt.X:
    return alt.X(
        "t_min:Q",
        title="temps (min)",
        scale=alt.Scale(domain=[0.0, T_MAX_MIN], nice=False),
        axis=alt.Axis(values=list(range(0, int(T_MAX_MIN) + 1, 10)), labelExpr=_AXIS_FR),
    )


def _padded(values: NDArray[np.float64], pad: float = 0.06) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [-1.0, 1.0]
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    return [lo - pad * span, hi + pad * span]


def _z_limit(z: NDArray[np.float64], k: float) -> float:
    finite = np.abs(z[np.isfinite(z)])
    peak = float(finite.max()) if finite.size else 0.0
    return float(min(max(1.6 * k, 1.08 * peak), 60.0))


def _events(
    view: RunView, t_s: float, t_alarm: float | None, direction: int
) -> list[alt.LayerChart]:
    """Vertical rules with a text label: fault injection (muted) and persistent alarm (ink)."""
    marks: list[alt.LayerChart] = []
    items: list[tuple[float, str, str, float, int]] = []
    if view.onset_s is not None and view.onset_s <= t_s:
        items.append((view.onset_s, "injection", MUTED, 1.5, 4))
    if t_alarm is not None and t_alarm <= t_s:
        arrow = {1: " ↑", -1: " ↓"}.get(direction, "")
        items.append((t_alarm, "alarme" + arrow, INK, 2.0, 22))
    for t_event, text, color, width, y_px in items:
        t_min = t_event / 60.0
        right = t_min > 0.82 * T_MAX_MIN
        data = pd.DataFrame({"t_min": [t_min], "texte": [text]})
        rule = alt.Chart(data).mark_rule(color=color, strokeWidth=width).encode(x="t_min:Q")
        text_style = {
            "align": "right" if right else "left",
            "baseline": "top",
            "dx": -5 if right else 5,
            "fontSize": 14,
            "fontWeight": 600,
        }
        # Vega paints a text stroke over its fill, so the halo is its own layer underneath.
        halo = (
            alt.Chart(data)
            .mark_text(color=SURFACE, stroke=SURFACE, strokeWidth=4, **text_style)
            .encode(x="t_min:Q", y=alt.value(y_px), text="texte:N")
        )
        label = (
            alt.Chart(data)
            .mark_text(color=color, **text_style)
            .encode(x="t_min:Q", y=alt.value(y_px), text="texte:N")
        )
        marks.append(alt.LayerChart(layer=[rule, halo, label]))
    return marks


def _finish(chart: alt.LayerChart, height: int) -> alt.LayerChart:
    return (
        chart.properties(
            height=height, background=SURFACE, padding={"left": 2, "right": 14, "top": 16}
        )
        .configure(font=FONT)
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=14,
            titleFontSize=14,
            titleFontWeight=600,
            gridColor=SUNKEN,
            domainColor=LINE,
            tickColor=LINE,
            tickSize=4,
            labelPadding=4,
        )
        .configure_view(stroke=None)
    )


def signal_chart(view: RunView, panel: str, t_s: float, *, height: int = 180) -> alt.LayerChart:
    """Measured trace(s) and the twin up to t_s (s), with injection and alarm rules."""
    spec = SIGNAL_PANELS[panel]
    full = signal_frame(view, panel)
    domain = _padded(full[[s.column for s in spec.series]].to_numpy(dtype=float).ravel())
    data = _until(full, t_s)
    hover_data = _hover_rows(data)
    hover = alt.selection_point(
        nearest=True, on="pointerover", fields=["t_s"], empty=False, clear="pointerout"
    )
    y_scale = alt.Scale(domain=domain, nice=False, zero=False)
    y_axis = alt.Axis(labelExpr=_AXIS_FR, tickCount=4)
    layers: list[alt.Chart | alt.LayerChart] = []
    for s in spec.series:  # drawn in order: the twin last, on top
        y = alt.Y(f"{s.column}:Q", title=None, scale=y_scale, axis=y_axis)
        if s.column == "jumeau":
            layers.append(
                alt.Chart(minmax_decimate(data, [s.column]))
                .mark_line(color=s.color, strokeWidth=s.width, strokeJoin="round")
                .encode(x=_x(), y=y)
            )
        else:
            band_data = _bucket_band(data, s.column)
            layers.extend(
                [
                    alt.Chart(band_data)
                    .mark_area(color=s.color, opacity=0.35)
                    .encode(x=_x(), y=alt.Y("lo:Q", scale=y_scale, axis=y_axis), y2="hi:Q"),
                    alt.Chart(band_data)
                    .mark_line(
                        color=s.color,
                        strokeWidth=s.width,
                        strokeJoin="round",
                        strokeDash=list(s.dash) if s.dash else alt.Undefined,
                    )
                    .encode(x=_x(), y=alt.Y("mid:Q", scale=y_scale, axis=y_axis)),
                ]
            )
    for s in spec.series:
        layers.append(
            alt.Chart(hover_data)
            .mark_point(filled=True, size=40, color=s.color, opacity=1)
            .encode(
                y=alt.Y(f"{s.column}:Q", scale=y_scale),
                opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            )
        )
    calc = {"instant": _TIME_FR} | {
        f"{s.column}_fr": _num_fr(s.column, spec.digits) for s in spec.series
    }
    tooltip = [alt.Tooltip("instant:N", title="Instant")] + [
        alt.Tooltip(f"{s.column}_fr:N", title=f"{s.label} ({spec.unit})") for s in spec.series
    ]
    layers.append(
        alt.Chart(hover_data)
        .transform_calculate(**calc)
        .mark_rule(color=MUTED, strokeWidth=1)
        .encode(
            x=_x(),
            opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
            tooltip=tooltip,
        )
        .add_params(hover)
    )
    primary = view.residuals["r_i" if panel == "current" else "r_w" if panel == "speed" else "r_T"]
    layers.extend(_events(view, t_s, primary.t_alarm, primary.direction))
    return _finish(alt.LayerChart(layer=layers), height)


def residual_chart(view: RunView, key: str, t_s: float, *, height: int = 180) -> alt.LayerChart:
    """Normalised residual z up to t_s (s), the ±k band, injection and persistent-alarm rules."""
    rv = view.residuals[key]
    k = view.k
    limit = _z_limit(rv.z, k)
    full = residual_frame(view, key)
    data = _until(full, t_s)
    hover_data = _hover_rows(data)
    y_scale = alt.Scale(domain=[-limit, limit], nice=False, clamp=True)
    band = (
        alt.Chart(pd.DataFrame({"lo": [-k], "hi": [k]}))
        .mark_rect(color=SUNKEN)
        .encode(y=alt.Y("lo:Q", scale=y_scale), y2="hi:Q")
    )
    alarms = (
        alt.Chart(pd.DataFrame({"lo": [k, -limit], "hi": [limit, -k]}))
        .mark_rect(color="#FBE5E5", opacity=0.6)
        .encode(y=alt.Y("lo:Q", scale=y_scale), y2="hi:Q")
    )
    thresholds = (
        alt.Chart(pd.DataFrame({"z": [-k, k]}))
        .mark_rule(color=MUTED, strokeWidth=1)
        .encode(y="z:Q")
    )
    zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color=LINE).encode(y="z:Q")
    hover = alt.selection_point(
        nearest=True, on="pointerover", fields=["t_s"], empty=False, clear="pointerout"
    )
    # Min–max band per bucket (every excursion kept) and the bucket mean: noise reads as a
    # band, a step or a drift as the line leaving it.
    z_band = _bucket_band(data, "z")
    z_axis = alt.Axis(values=[-k, 0.0, k], labelExpr=_AXIS_FR, labelOverlap=False)
    trace = alt.LayerChart(
        layer=[
            alt.Chart(z_band)
            .mark_area(color=INK, opacity=0.25)
            .encode(x=_x(), y=alt.Y("lo:Q", title=None, scale=y_scale, axis=z_axis), y2="hi:Q"),
            alt.Chart(z_band)
            .mark_line(color=INK, strokeWidth=2, strokeJoin="round")
            .encode(x=_x(), y=alt.Y("mid:Q", title=None, scale=y_scale, axis=z_axis)),
        ]
    )
    unit = RESIDUAL_UNITS[key]
    rule = (
        alt.Chart(hover_data)
        .transform_calculate(instant=_TIME_FR, r_fr=_num_fr("r", 3), z_fr=_num_fr("z", 2))
        .mark_rule(color=MUTED, strokeWidth=1)
        .encode(
            x=_x(),
            opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
            tooltip=[
                alt.Tooltip("instant:N", title="Instant"),
                alt.Tooltip("r_fr:N", title=f"Résidu ({unit})"),
                alt.Tooltip("z_fr:N", title="Écart normalisé z"),
            ],
        )
        .add_params(hover)
    )
    layers = [
        alarms,
        band,
        thresholds,
        zero,
        trace,
        rule,
        *_events(view, t_s, rv.t_alarm, rv.direction),
    ]
    return _finish(alt.LayerChart(layer=layers), height)
