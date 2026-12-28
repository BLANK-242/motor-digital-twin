"""HTML pieces of the dashboard (pure functions returning strings; styled by style.css).

French user-facing text. Status colors are never the only signal: every state has an icon and
a word. Numbers use the French decimal comma.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from html import escape

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from motor_twin.diagnosis.runs import (
    LABEL_HEALTHY,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_SENSOR_SUSPECT,
    LABEL_UNDETERMINED,
)
from motor_twin.models.twin import TwinParams

from .model import RESIDUAL_COLUMNS, SIGNATURE_ROWS, matching_rows
from .pipeline import DiagnosisState, RunView, Scenario

__all__ = [
    "RESIDUAL_TITLES",
    "chart_heading",
    "csv_name",
    "describe",
    "diagnosis_card",
    "fmt",
    "fmt_time",
    "header",
    "legend",
    "matched_labels",
    "nameplate",
    "reading_note",
    "residual_heading",
    "residual_intro",
    "residual_table",
    "run_csv",
    "sample_table",
    "signature_table",
    "status_of",
    "steps",
]

RESIDUAL_TITLES = {
    "r_i": ("r<sub>i</sub>", "courant"),
    "r_w": ("r<sub>ω</sub>", "vitesse"),
    "r_T": ("r<sub>T</sub>", "température, courant prédit"),
    "r_Ts": ("r<sub>T*</sub>", "température, courant mesuré"),
    "d_AB": ("d<sub>AB</sub>", "écart entre les sondes T<sub>A</sub> − T<sub>B</sub>"),
}
COLUMN_HEADS = {key: RESIDUAL_TITLES[key] for key in RESIDUAL_COLUMNS}
SYMBOL = {"+": "+", "-": "−", "0": "0", "!": "≠ 0", "c": "c"}
STATE_WORD = {"+": "haut", "-": "bas", "0": "normal", "!": "haut ou bas", "c": "non utilisé"}

# Status icons: st.html strips inline <svg>, so each icon is a CSS mask drawn in style.css
# (24-unit grid, 2 px strokes, currentColor): one set, drawn for this dashboard.
ICONS = {
    status: f'<span class="ico ico--{status}" aria-hidden="true"></span>'
    for status in ("good", "warning", "serious", "critical")
}
STATUS_WORD = {
    "good": "Fonctionnement normal",
    "warning": "Problème de capteur",
    "serious": "Anomalie non attribuée",
    "critical": "Défaut de la machine",
}


MACHINE_FAULT_FR = {
    "overload": "couple de charge c<sub>L</sub>",
    "friction": "frottement visqueux b",
    "cooling": "résistance thermique R<sub>th</sub>",
}
SENSOR_FR = {
    "current": "du capteur de courant",
    "speed": "du capteur de vitesse",
    "temp_a": "de la sonde T<sub>A</sub>",
    "temp_b": "de la sonde T<sub>B</sub>",
}
SENSOR_UNIT = {"current": "A", "speed": "rad/s", "temp_a": "°C", "temp_b": "°C"}


def describe(scenario: Scenario) -> str:
    """French description of the injected fault (HTML), e.g. 'décalage du capteur de courant
    de 0,8 A'."""
    if scenario.family == "machine":
        return f"{MACHINE_FAULT_FR[scenario.kind]} +{fmt(100 * scenario.size, 0)} %"
    if scenario.family == "capteur" and scenario.channel is not None:
        who, unit = SENSOR_FR[scenario.channel], SENSOR_UNIT[scenario.channel]
        size = f"{fmt(scenario.size, 1)} {unit}"
        return {
            "offset": f"décalage {who} de {size}",
            "drift": f"dérive {who} ({size} en 1 h)",
            "stuck": f"blocage {who}",
            "saturation": f"saturation {who}",
            "noise": f"bruit anormal {who} ({size} efficace)",
        }[scenario.kind]
    return "aucun défaut injecté"


def fmt(x: float, digits: int = 2) -> str:
    """French number: decimal comma, narrow no-break space between thousands."""
    text = f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")
    return text.replace("-", "−")


def fmt_time(seconds: float) -> str:
    """'23 min 40 s' (or '45 s', or '20 min')."""
    total = round(seconds)
    minutes, sec = divmod(total, 60)
    if minutes and sec:
        return f"{minutes} min {sec} s"
    return f"{minutes} min" if minutes else f"{sec} s"


def status_of(label: str) -> str:
    """Status family of a diagnosis label: good, warning (sensor), serious, critical (machine)."""
    if label == LABEL_HEALTHY:
        return "good"
    if label == LABEL_UNDETERMINED:
        return "serious"
    if label in (LABEL_SENSOR_SUSPECT, LABEL_SENSOR_INCONSISTENT) or label.startswith("capteur"):
        return "warning"
    return "critical"


def header() -> str:
    return (
        '<header class="mt-head">'
        '<div class="mt-head__titles">'
        "<h1>Jumeau numérique d’un moteur à courant continu</h1>"
        "<p>Surveillance et diagnostic : la machine simulée tourne, le jumeau prédit, "
        "les résidus décident.</p>"
        "</div>"
        '<span class="mt-chip mt-chip--sim">Simulation logicielle</span>'
        "</header>"
    )


def nameplate(twin: TwinParams, variant: str = "joint") -> str:
    """The fitted twin's parameters, typeset like a motor nameplate: R20 (at 20 °C), R_th0 (at
    standstill) and the speed-cooling coefficient c_v of the twin's laws R(T) and G(ω)."""
    m, th = twin.motor, twin.thermal
    # c_v is FIXED at its nominal value when the frozen fit rule fell back (see identification)
    c_unit = "(sans unité)" if variant.startswith("joint") else "fixé (nominal)"
    items = [
        ("R<sub>20</sub>", fmt(m.r, 3), "Ω"),
        ("K", fmt(m.k, 4), "N·m/A"),
        ("b", fmt(m.b * 1e4, 2), "×10⁻⁴ N·m·s"),
        ("J", fmt(m.j, 4), "kg·m²"),
        ("c<sub>L</sub>", fmt(twin.c_load * 1e5, 2), "×10⁻⁵ N·m·s²"),
        ("R<sub>th0</sub>", fmt(th.r_th, 3), "K/W"),
        ("c<sub>v</sub>", fmt(twin.cooling, 2), c_unit),
        ("k<sub>ω</sub>", fmt(twin.k_w * 1e3, 2), "×10⁻³ W·s²"),
        # no-break space: the mono face has no narrow one, which switched the value's font
        ("C<sub>th</sub>", fmt(th.c_th, 0).replace("\u202f", "\u00a0"), "J/K"),
    ]
    cells = "".join(
        f'<div class="mt-plate__cell"><dt>{name}</dt><dd><span class="num">{value}</span>'
        f'<span class="unit">{unit}</span></dd></div>'
        for name, value, unit in items
    )
    return (
        '<section class="mt-plate" aria-label="Paramètres du jumeau recalé">'
        '<p class="mt-plate__title">Jumeau recalé sur un essai sain de 2 h</p>'
        f"<dl>{cells}</dl></section>"
    )


def diagnosis_card(state: DiagnosisState, view: RunView) -> str:
    status = status_of(state.label)
    if state.t_alarm is not None:
        when = f"Alarme persistante à {fmt_time(state.t_alarm)}"
        if view.onset_s is not None and state.t_alarm >= view.onset_s:
            when += f", {fmt_time(state.t_alarm - view.onset_s)} après l’injection"
        elif view.onset_s is not None:
            when += ", avant l’injection : fausse alarme"
    else:
        when = f"Aucune alarme persistante jusqu’à {fmt_time(state.t)}"
    if view.onset_s is None:
        truth = "Essai sain : aucun défaut injecté."
    else:
        truth = (
            f"Injecté à {fmt_time(view.onset_s)} : {describe(view.scenario)}. "
            f"Diagnostic attendu : {_sub(view.truth)}."
        )
    if view.onset_s is not None and state.t < view.onset_s:
        verdict, vclass = "défaut pas encore injecté", "pending"
    elif state.label == view.truth:
        verdict, vclass = "conforme", "ok"
    elif state.label == LABEL_HEALTHY:
        verdict, vclass = "pas encore détecté", "pending"
    elif state.label == LABEL_UNDETERMINED:
        verdict, vclass = "non attribué", "pending"
    elif view.onset_s is None:
        verdict, vclass = "fausse alarme", "bad"
    else:
        verdict, vclass = "différent du défaut injecté", "bad"
    return (
        f'<section class="mt-card mt-diag mt-diag--{status}" aria-live="polite">'
        f'<p class="mt-diag__status">{ICONS[status]}<span>{STATUS_WORD[status]}</span></p>'
        f'<p class="mt-diag__label">{_sub(state.label[:1].upper() + state.label[1:])}</p>'
        f'<p class="mt-diag__when">{when}</p>'
        f'<p class="mt-diag__truth">{truth} '
        f'<span class="mt-verdict mt-verdict--{vclass}">{verdict}</span></p>'
        "</section>"
    )


def steps(state: DiagnosisState) -> str:
    """The 3-step procedure of spec §7.6, with the result of each step at the cursor."""
    # A step that concludes shows its conclusion in the diagnosis' own status (amber for a
    # sensor problem), not as a red failed check.
    status = status_of(state.label)
    concluded = f"found mt-step--{status}"
    if state.quality_ok:
        q = ("ok", "conformes")
    else:
        q = (concluded, f"{ICONS[status]}<span>capteur suspect</span>")
    if not state.quality_ok:
        p = ("skip", "non évaluée : l’étape 1 a conclu")
    elif state.pair_ok:
        p = ("ok", "cohérentes")
    else:
        p = (concluded, f"{ICONS[status]}<span>{_sub(state.pair_detail)}</span>")
    if not state.quality_ok or not state.pair_ok:
        s = ("skip", "non lue : une étape précédente a conclu")
    elif state.settle_until is not None:
        s = ("skip", f"en cours de stabilisation, lue à {fmt_time(state.settle_until)}")
    elif state.t_alarm is None:
        s = ("ok", "aucun résidu en alarme")
    else:  # the signature names a fault: show it with its status, not as a failed check
        s = (concluded, f"{ICONS[status]}<span>{_sub(state.label)}</span>")
    rows = [
        ("Contrôles de qualité des capteurs", "saturation, blocage, bruit", q),
        ("Cohérence des sondes T<sub>A</sub> et T<sub>B</sub>", "même point du bobinage", p),
        ("Signature des résidus", "lue dans la table des signatures", s),
    ]
    items = "".join(
        f'<li class="mt-step mt-step--{kind}"><span class="mt-step__name">{name}'
        f'<small>{hint}</small></span><span class="mt-step__result">{result}</span></li>'
        for name, hint, (kind, result) in rows
    )
    return f'<ol class="mt-steps" aria-label="Procédure de diagnostic en trois étapes">{items}</ol>'


def matched_labels(state: DiagnosisState) -> set[str]:
    """Rows of the table that the observed signature satisfies: none once step 1 or step 2
    concluded, and none while step 3 waits for the signature to settle (a partial signature,
    e.g. r_i before r_w in an overload, would light the wrong row)."""
    if not (state.quality_ok and state.pair_ok) or state.settling:
        return set()
    return {r.label for r in matching_rows(state.observed)}


def signature_table(
    state: DiagnosisState,
    previous: Mapping[str, str] | None = None,
    previous_match: set[str] | None = None,
) -> str:
    """Decision table with the observed row; the matching rows light up. ``previous`` and
    ``previous_match`` (the last render's observed row and matched rows) mark what changed, for
    the arrival animation."""
    any_alarm = any(v != "0" for v in state.observed.values())
    matched = matched_labels(state)
    heads = "".join(
        f'<th scope="col"><span class="sym">{sym}</span><small>{word}</small></th>'
        for sym, word in (COLUMN_HEADS[c] for c in RESIDUAL_COLUMNS)
    )
    body = []
    for row in SIGNATURE_ROWS:
        cls = "is-match" if row.label in matched else ("is-dim" if any_alarm else "")
        if previous_match is not None and row.label in matched - previous_match:
            cls += " is-new"
        cells = "".join(
            f'<td class="exp exp--{_cls(row.expected[c])}" title="{STATE_WORD[row.expected[c]]}">'
            f"{SYMBOL[row.expected[c]]}</td>"
            for c in RESIDUAL_COLUMNS
        )
        body.append(
            f'<tr class="{cls}"><th scope="row">{_sub(row.label)}'
            f"<small>{_sub(row.detail)}</small></th>{cells}</tr>"
        )
    changed = {
        c for c in RESIDUAL_COLUMNS if previous is not None and previous.get(c) != state.observed[c]
    }
    observed = "".join(
        f'<td class="obs obs--{_cls(state.observed[c])}{" is-changed" if c in changed else ""}"'
        f' title="{STATE_WORD[state.observed[c]]}">{SYMBOL[state.observed[c]]}</td>'
        for c in RESIDUAL_COLUMNS
    )
    return (
        '<section class="mt-card mt-sig">'
        # The title stays outside the scroll area, so it wraps instead of scrolling away.
        '<h2 class="mt-sig__title" id="mt-sig-title">'
        "Table des signatures : état attendu de chaque résidu</h2>"
        # Focusable so that a keyboard can scroll it when it is wider than the screen.
        '<div class="mt-sig__scroll" tabindex="0" role="region" aria-labelledby="mt-sig-title">'
        '<table aria-labelledby="mt-sig-title">'
        f'<thead><tr><th scope="col">Diagnostic</th>{heads}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody>"
        f'<tfoot><tr><th scope="row">Observé à {fmt_time(state.t)}</th>{observed}</tr></tfoot>'
        "</table></div>"
        '<p class="mt-sig__legend"><b>+</b> haut · <b>−</b> bas · <b>0</b> normal · '
        "<b>≠ 0</b> haut ou bas · <b>c</b> non utilisé pour décider (dépend d’effets que le "
        "jumeau ne modélise pas)</p>"
        "</section>"
    )


_SUBSCRIPT = re.compile(r"\b([A-Za-z])_([A-Za-z]+)\b")


def _sub(text: str) -> str:
    """Escape element text, then typeset symbol subscripts: 'sonde T_A' -> 'sonde T<sub>A</sub>',
    'c_L' -> 'c<sub>L</sub>', 'R_th' -> 'R<sub>th</sub>'. Not for attribute values."""
    return _SUBSCRIPT.sub(r"\1<sub>\2</sub>", escape(text, quote=False))


def legend(items: Sequence[tuple[str, str]]) -> str:
    """Line-swatch legend from (label, color) pairs; the text stays in ink, the swatch carries
    the color."""
    entries = "".join(
        f'<li><span class="mt-sw" style="--sw: {color}"></span>{_sub(label)}</li>'
        for label, color in items
    )
    return f'<ul class="mt-legend" aria-label="Légende des courbes">{entries}</ul>'


def chart_heading(title: str, unit: str, items: Sequence[tuple[str, str]] = ()) -> str:
    """Chart title with its unit, and the chart's own legend on the same row."""
    key = legend(items) if items else ""
    unit_html = f'<span class="unit">({escape(unit)})</span>'
    return f'<div class="mt-ch"><h2>{escape(title)} {unit_html}</h2>{key}</div>'


def residual_heading(key: str, t_alarm: float | None, direction: int, t: float) -> str:
    """Name of the residual and its state at the cursor (alarm time and direction, or normal)."""
    sym, name = RESIDUAL_TITLES[key]
    if t_alarm is not None and t_alarm <= t:
        arrow, word = ("↑", "en hausse") if direction > 0 else ("↓", "en baisse")
        state = (
            f'<span class="mt-rstate mt-rstate--alarm"><span aria-hidden="true">{arrow}</span>'
            f" alarme à {fmt_time(t_alarm)}, {word}</span>"
        )
    else:
        state = '<span class="mt-rstate">normal</span>'
    return f'<div class="mt-ch"><h2><span class="sym">{sym}</span> {name}</h2>{state}</div>'


def residual_intro(view: RunView) -> str:
    return (
        '<p class="mt-note">Écart normalisé z = (r − μ)/σ ; μ et σ sont appris sur six essais '
        "sains d’une heure (σ compte aussi l’écart d’un essai à l’autre, borne à 95 %). "
        f"Bande grise : |z| ≤ k = {fmt(view.k, 0)}. Alarme persistante : "
        f"|z| &gt; k pendant T<sub>p</sub> = {fmt(view.t_p, 0)} s.</p>"
    )


def reading_note() -> str:
    return (
        '<section class="mt-card mt-read" aria-label="Lecture des résidus">'
        "<h2>Lire les résidus</h2>"
        "<p>Un résidu est l’écart entre la mesure et le jumeau : il reste dans la bande tant que "
        "la machine et ses capteurs sont sains.</p>"
        "<p>Le sens de chaque alarme (↑ hausse, ↓ baisse) remplit la ligne « Observé » de la "
        "table des signatures, qui désigne le défaut.</p>"
        "<p>d<sub>AB</sub> compare les deux sondes du bobinage : s’il sort de la bande, une "
        "sonde est en cause et le jumeau désigne laquelle.</p>"
        "</section>"
    )


RESIDUAL_TEXT = {
    "r_i": ("r_i, courant", "A"),
    "r_w": ("r_ω, vitesse", "rad/s"),
    "r_T": ("r_T, température (courant prédit)", "°C"),
    "r_Ts": ("r_T*, température (courant mesuré)", "°C"),
    "r_Ts_A": ("r_T* de la sonde T_A", "°C"),
    "r_Ts_B": ("r_T* de la sonde T_B", "°C"),
    "d_AB": ("d_AB, écart T_A − T_B", "°C"),
}


def _index(view: RunView, t: float) -> int:
    """Last sample at or before t (s)."""
    return int(np.clip(np.searchsorted(view.t, t, side="right") - 1, 0, view.t.size - 1))


def residual_table(view: RunView, t: float) -> pd.DataFrame:
    """Table view of the residual charts at the cursor (French text)."""
    n = _index(view, t)
    rows = []
    for key, (name, unit) in RESIDUAL_TEXT.items():
        rv = view.residuals[key]
        alarmed = rv.t_alarm is not None and rv.t_alarm <= t
        rows.append(
            {
                "Résidu": name,
                "Unité": unit,
                "r à l’instant": fmt(float(rv.r[n]), 3),
                "z à l’instant": fmt(float(rv.z[n]), 2),
                "|z| maximal jusqu’ici": fmt(float(np.nanmax(np.abs(rv.z[: n + 1]))), 1),
                "Alarme persistante": fmt_time(rv.t_alarm)
                if alarmed and rv.t_alarm is not None
                else "aucune",
                "Sens": ("hausse" if rv.direction > 0 else "baisse") if alarmed else "",
            }
        )
    return pd.DataFrame(rows)


def _series(view: RunView) -> dict[str, NDArray[np.float64]]:
    ch = view.channels

    def need(x: NDArray[np.float64] | None) -> NDArray[np.float64]:
        if x is None:
            raise ValueError("missing twin prediction")
        return x

    return {
        "Tension U (V)": ch["voltage"].measured,
        "Courant mesuré (A)": ch["current"].measured,
        "Courant du jumeau (A)": need(ch["current"].predicted),
        "Vitesse mesurée (rad/s)": ch["speed"].measured,
        "Vitesse du jumeau (rad/s)": need(ch["speed"].predicted),
        "Sonde T_A (°C)": ch["temp_a"].measured,
        "Sonde T_B (°C)": ch["temp_b"].measured,
        "T du jumeau (°C)": need(ch["temp_a"].predicted),
        "T* du jumeau, courant mesuré (°C)": need(ch["temp_a"].predicted_alt),
    }


def sample_table(view: RunView, t: float, every: int = 10) -> pd.DataFrame:
    """Recorded samples up to t (s), one every `every` samples, as French text."""
    idx = np.arange(0, _index(view, t) + 1, every)
    table: dict[str, list[str]] = {"Instant": [fmt_time(float(view.t[i])) for i in idx]}
    for name, x in _series(view).items():
        table[name] = [fmt(float(v), 2) for v in x[idx]]
    return pd.DataFrame(table)


def run_csv(view: RunView) -> bytes:
    """The whole run at 1 Hz: signals, twin, residuals and z (French CSV: ';' and ',')."""
    table: dict[str, NDArray[np.float64]] = {"t (s)": view.t, **_series(view)}
    for key, (name, unit) in RESIDUAL_TEXT.items():
        table[f"{name} ({unit})"] = view.residuals[key].r
        table[f"z de {name.split(',')[0]} (-)"] = view.residuals[key].z
    text = pd.DataFrame(table).to_csv(sep=";", decimal=",", index=False, float_format="%.5g")
    return text.encode("utf-8-sig")


def csv_name(scenario: Scenario) -> str:
    parts = ["simulation", scenario.family, scenario.kind]
    if scenario.channel:
        parts.append(scenario.channel)
    if scenario.family != "sain":
        parts += [f"{scenario.size:g}", f"{scenario.onset_min:g}min"]
    parts.append(f"graine{scenario.seed}")
    return "essai_" + "_".join(parts) + ".csv"


def _cls(state: str) -> str:
    return {"+": "plus", "-": "minus", "0": "zero", "!": "any", "c": "cond"}[state]
