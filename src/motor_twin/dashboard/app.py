"""Streamlit dashboard of the DC-motor twin (software simulation).

Run from the repository root::

    uv run streamlit run src/motor_twin/dashboard/app.py

Every control is bound to the URL by its displayed label, so a scenario can be shared as a link,
for example ``?famille=Capteur&capteur=Sonde de température A&defaut_capteur=Décalage&t=25 min``
(percent-encoded by the browser). Values equal to the default are left out of the URL.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import streamlit as st

from motor_twin.dashboard import charts, views
from motor_twin.dashboard.pipeline import (
    DURATION_S,
    MACHINE_SEED,
    CalibratedMachine,
    RunView,
    Scenario,
    prepare_machine,
    simulate,
)

HERE = Path(__file__).resolve().parent
MACHINE_CACHE = 2  # bump when the data layer changes, to drop the disk cache


def _source_key() -> str:
    """Hash of the code the cached machine is built from, so an edit drops the disk cache."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(MACHINE_CACHE).encode())
    files = [root / "dashboard" / "pipeline.py"]
    for package in ("models", "acquisition", "diagnosis"):
        files += sorted((root / package).glob("*.py"))
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


SOURCE_KEY = _source_key()
STEP_S = 10  # time-cursor resolution (s)
REPLAY_STEP_S = 60  # cursor advance per replay frame (s)
REPLAY_FRAME_S = 0.35  # pause between replay frames (s)
END_S = int(DURATION_S)

FAMILIES = {"sain": "Aucun", "machine": "Machine", "capteur": "Capteur"}
MACHINE_FAULTS = {
    "overload": "Surcharge (couple de charge)",
    "friction": "Frottement visqueux accru",
    "cooling": "Refroidissement dégradé",
}
MACHINE_PARAMS = {
    "overload": "couple de charge",
    "friction": "frottement visqueux",
    "cooling": "résistance thermique",
}
# Relative change of the parameter: options and default (illustrative, chosen).
MACHINE_SIZES = {
    "overload": ([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0], 0.4),
    "friction": ([0.5, 1.0, 1.5, 2.0, 3.0, 4.0], 3.0),
    "cooling": ([0.1, 0.2, 0.3, 0.5, 0.75, 1.0], 0.5),
}
SENSORS = {
    "current": "Capteur de courant",
    "speed": "Capteur de vitesse",
    "temp_a": "Sonde de température A",
    "temp_b": "Sonde de température B",
}
SENSOR_FAULTS = {
    "offset": "Décalage",
    "drift": "Dérive",
    "stuck": "Blocage",
    "noise": "Bruit anormal",
}
# Fault size in the sensor's unit (drift: value reached 1 h after the onset): options, default.
SENSOR_SIZES = {
    "current": ([0.4, 0.8, 1.2, 1.5, 2.0, 3.0], 1.5),
    "speed": ([2.0, 4.0, 6.0, 8.0, 12.0, 20.0], 8.0),
    "temp_a": ([0.5, 1.0, 2.0, 3.0, 5.0], 3.0),
    "temp_b": ([0.5, 1.0, 2.0, 3.0, 5.0], 3.0),
}
SIZE_LABELS = {
    "offset": "Ampleur du décalage",
    "drift": "Dérive atteinte 1 h après l’injection",
    "noise": "Bruit ajouté (valeur efficace)",
}
ONSETS_MIN = [5, 10, 15, 20, 25, 30, 35, 40]
TIMES_S = list(range(STEP_S, END_S + 1, STEP_S))  # from 10 s: the checks need two samples
RESIDUAL_GRID = (("r_i", "r_w"), ("r_T", "r_Ts"), ("d_AB",))

st.set_page_config(
    page_title="Jumeau numérique · diagnostic d’un moteur CC",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, closed on phones (it would cover the page)
)
# First element of the run, in the sidebar: the sidebar and the styles arrive together.
# st.html, not st.markdown: on a cold load both draw the elements empty until Streamlit's lazily
# loaded renderers arrive, and st.markdown measured the larger layout shift.
st.sidebar.html(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>")


@st.cache_data(
    persist="disk",
    show_spinner="Recalage du jumeau sur un essai sain de 2 h (une seule fois, environ 40 s)…",
)
def load_machine(seed: int, version: str) -> CalibratedMachine:
    del version  # part of the cache key only
    return prepare_machine(seed)


@st.cache_data(max_entries=24, show_spinner="Simulation d’une heure de fonctionnement…")
def load_run(
    family: str, kind: str, channel: str | None, size: float, onset_min: float, seed: int
) -> RunView:
    machine = load_machine(MACHINE_SEED, SOURCE_KEY)
    return simulate(machine, Scenario(family, kind, channel, size, onset_min, seed))


def scenario_controls() -> Scenario:
    """Sidebar: what to inject, when, and the run's seed."""
    with st.sidebar:
        st.html(
            '<p class="mt-side-title">Scénario de l’essai</p>'
            '<p class="mt-note">Une heure de fonctionnement simulée sous un profil de tension '
            "aléatoire ; le défaut est injecté à l’instant choisi.</p>"
        )
        family = (
            st.segmented_control(
                "Défaut injecté",
                list(FAMILIES),
                format_func=FAMILIES.__getitem__,
                default="machine",
                required=True,
                key="famille",
                bind="query-params",
            )
            or "machine"
        )
        channel: str | None = None
        size = 0.0
        onset = 20  # unused by a healthy run, which injects nothing
        if family == "machine":
            kind = (
                st.radio(
                    "Défaut de la machine",
                    list(MACHINE_FAULTS),
                    format_func=MACHINE_FAULTS.__getitem__,
                    key="defaut",
                    bind="query-params",
                )
                or "overload"
            )
            options, default = MACHINE_SIZES[kind]
            size = st.select_slider(
                f"Ampleur : {MACHINE_PARAMS[kind]}",
                options,
                value=default,
                format_func=lambda v: f"+{views.fmt(100 * v, 0)} %",
                key=f"ampleur_{kind}",
                bind="query-params",
            )
        elif family == "capteur":
            sensor = (
                st.radio(
                    "Capteur en défaut",
                    list(SENSORS),
                    format_func=SENSORS.__getitem__,
                    key="capteur",
                    bind="query-params",
                )
                or "current"
            )
            channel = sensor
            kind = (
                st.radio(
                    "Type de défaut",
                    list(SENSOR_FAULTS),
                    format_func=SENSOR_FAULTS.__getitem__,
                    key="defaut_capteur",
                    bind="query-params",
                )
                or "offset"
            )
            if kind != "stuck":
                options, default = SENSOR_SIZES[sensor]
                unit = views.SENSOR_UNIT[sensor]
                size = st.select_slider(
                    SIZE_LABELS[kind],
                    options,
                    value=default,
                    format_func=lambda v, u=unit: f"{views.fmt(v, 1)} {u}",
                    key=f"ampleur_{sensor}_{kind}",
                    bind="query-params",
                )
        else:
            kind = "none"
            st.html(
                '<p class="mt-note">Essai sain : aucun défaut n’est injecté, aucune alarme '
                "n’est attendue.</p>"
            )
        if family != "sain":
            onset = st.select_slider(
                "Instant d’injection",
                ONSETS_MIN,
                value=20,
                format_func=lambda m: f"{m} min",
                key="injection",
                bind="query-params",
            )
        seed = st.number_input(
            "Graine de l’essai (profil de tension et bruit)",
            min_value=1,
            max_value=999,
            value=7,
            step=1,
            key="graine",
            bind="query-params",
        )
    return Scenario(family, kind, channel, float(size), float(onset), int(seed))


def toggle_replay() -> None:
    """Start the replay (from 0 if the cursor is at the end) or pause it."""
    if st.session_state.get("replay"):
        st.session_state["replay"] = False
        return
    st.session_state["replay"] = True
    if st.session_state.get("t", END_S) >= END_S:
        st.session_state["t"] = 0


def signals_tab(view: RunView, t_s: int) -> None:
    for panel, spec in charts.SIGNAL_PANELS.items():
        with st.container(border=True):
            legend = [(s.label, s.color) for s in spec.series]
            st.html(views.chart_heading(spec.title, spec.unit, legend))
            st.altair_chart(
                charts.signal_chart(view, panel, t_s),
                width="stretch",
                theme=None,
                alt=f"{spec.title} : mesure et prédiction du jumeau jusqu’à {views.fmt_time(t_s)}.",
            )


def residuals_tab(view: RunView, t_s: int) -> None:
    st.html(views.residual_intro(view))
    for row in RESIDUAL_GRID:
        columns = st.columns(2, gap="medium")
        for column, key in zip(columns, row, strict=False):
            rv = view.residuals[key]
            with column, st.container(border=True):
                st.html(views.residual_heading(key, rv.t_alarm, rv.direction, t_s))
                st.altair_chart(
                    charts.residual_chart(view, key, t_s),
                    width="stretch",
                    theme=None,
                    alt=f"Écart normalisé du résidu {key} jusqu’à {views.fmt_time(t_s)}, "
                    f"avec la bande de seuil ±{views.fmt(view.k, 0)}.",
                )
        if len(row) == 1:
            with columns[1]:
                st.html(views.reading_note())


def data_tab(view: RunView, t_s: int) -> None:
    st.html('<div class="mt-ch"><h2>Résidus à l’instant observé</h2></div>')
    st.dataframe(views.residual_table(view, t_s), hide_index=True, width="stretch")
    st.html(
        '<div class="mt-ch"><h2>Échantillons enregistrés</h2>'
        f'<span class="mt-rstate">un toutes les 10 s jusqu’à {views.fmt_time(t_s)} '
        "(enregistrement à 1 Hz)</span></div>"
    )
    st.dataframe(views.sample_table(view, t_s), hide_index=True, width="stretch", height=320)
    st.download_button(
        "Télécharger l’essai complet (CSV)",
        data=views.run_csv(view),
        file_name=views.csv_name(view.scenario),
        mime="text/csv",
        icon=":material/download:",
    )


scenario = scenario_controls()
st.html(views.header())  # title and « simulation logicielle » before the run is computed
view = load_run(
    scenario.family,
    scenario.kind,
    scenario.channel,
    scenario.size,
    scenario.onset_min,
    scenario.seed,
)
pending = st.session_state.pop("next_t", None)  # replay: a drawn widget can't change this run
if pending is not None:
    st.session_state["t"] = pending

# The cursor sits above the card and the table, sticky, so dragging it shows the diagnosis change.
cursor_bar = st.container(key="mt-cursor")
cursor, action = cursor_bar.columns([5, 1.25], vertical_alignment="bottom", gap="medium")
status = st.container()
with cursor:
    t_s = int(
        st.select_slider(
            "Instant observé : le diagnostic ne lit que les échantillons reçus jusque-là",
            TIMES_S,
            value=END_S,
            format_func=views.fmt_time,
            key="t",
            bind="query-params",
        )
    )
replaying = bool(st.session_state.get("replay"))
with action:
    st.button(
        "Pause" if replaying else "Rejouer l’essai",
        icon=":material/pause:" if replaying else ":material/play_arrow:",
        on_click=toggle_replay,
        width="stretch",
    )
state = view.diagnosis_at(float(t_s))
# The table animates what changed since the last render of the same scenario (cursor moves).
last = st.session_state.get("last_signature")
previous, previous_match = (last[1], last[2]) if last and last[0] == view.scenario else (None, None)
st.session_state["last_signature"] = (
    view.scenario,
    dict(state.observed),
    views.matched_labels(state),
)
with status:
    left, right = st.columns([5, 7], gap="medium")
    with left:
        st.html(views.diagnosis_card(state, view) + views.steps(state))
    with right:
        st.html(views.signature_table(state, previous, previous_match))

tab_signals, tab_residuals, tab_data = st.tabs(
    ["Signaux", "Résidus", "Données"], key="onglet", on_change="rerun", bind="query-params"
)
with tab_signals:
    if tab_signals.open:
        signals_tab(view, t_s)
with tab_residuals:
    if tab_residuals.open:
        residuals_tab(view, t_s)
with tab_data:
    if tab_data.open:
        data_tab(view, t_s)

with st.sidebar:
    st.html(views.nameplate(view.twin, view.thermal_variant))

if replaying:
    time.sleep(REPLAY_FRAME_S)
    following = min(t_s + REPLAY_STEP_S, END_S)
    if following >= END_S:
        st.session_state["replay"] = False
    st.session_state["next_t"] = following
    st.rerun()
