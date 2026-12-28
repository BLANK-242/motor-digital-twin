"""HTML pieces and tables of the dashboard: French formatting, status, highlighting."""

from dataclasses import replace

import pytest
from dashboard_synth import make_view

from motor_twin.dashboard import views
from motor_twin.dashboard.pipeline import Scenario
from motor_twin.diagnosis.runs import (
    LABEL_COOLING,
    LABEL_HEALTHY,
    LABEL_OVERLOAD,
    LABEL_SENSOR_INCONSISTENT,
    LABEL_UNDETERMINED,
    label_sensor_faulty,
)


def test_fmt_uses_the_french_conventions() -> None:
    assert views.fmt(1234.5, 1) == "1 234,5"
    assert views.fmt(-0.5, 2) == "−0,50"
    assert views.fmt(40.0, 0) == "40"


@pytest.mark.parametrize(
    ("seconds", "text"), [(1420, "23 min 40 s"), (1200, "20 min"), (45, "45 s"), (0, "0 s")]
)
def test_fmt_time(seconds: float, text: str) -> None:
    assert views.fmt_time(seconds) == text


@pytest.mark.parametrize(
    ("label", "status"),
    [
        (LABEL_HEALTHY, "good"),
        (LABEL_UNDETERMINED, "serious"),
        (label_sensor_faulty("temp_a"), "warning"),
        (LABEL_SENSOR_INCONSISTENT, "warning"),
        (LABEL_OVERLOAD, "critical"),
        (LABEL_COOLING, "critical"),
    ],
)
def test_status_of(label: str, status: str) -> None:
    assert views.status_of(label) == status


def test_subscripts_are_typeset_after_escaping() -> None:
    assert views.legend([("Sonde T_A", "#000")]).count("T<sub>A</sub>") == 1
    html = views.signature_table(make_view().diagnosis_at(0.0))
    assert "c<sub>L</sub>" in html and "R<sub>th</sub>" in html
    assert "<script>" not in views.legend([("<script>", "#000")])


@pytest.mark.parametrize(
    ("scenario", "text"),
    [
        (Scenario("machine", "overload", None, 0.4), "couple de charge c<sub>L</sub> +40"),
        (Scenario("capteur", "offset", "current", 1.5), "décalage du capteur de courant de 1,5 A"),
        (Scenario("capteur", "drift", "temp_b", 3.0), "dérive de la sonde T<sub>B</sub> (3,0 °C"),
        (Scenario("capteur", "stuck", "speed", 0.0), "blocage du capteur de vitesse"),
        (Scenario(), "aucun défaut injecté"),
    ],
)
def test_describe(scenario: Scenario, text: str) -> None:
    assert text in views.describe(scenario)


def test_card_and_table_follow_the_cursor() -> None:
    view = make_view("surcharge")
    early, late = view.diagnosis_at(600.0), view.diagnosis_at(1800.0)
    assert "défaut pas encore injecté" in views.diagnosis_card(early, view)
    card = views.diagnosis_card(late, view)
    assert "mt-diag--critical" in card and "conforme" in card and "9 s après" in card
    table = views.signature_table(late)
    match = table.split('class="is-match"')
    assert len(match) == 2 and match[1].split("</tr>")[0].count("surcharge") == 1
    assert "Observé à 30 min" in table


def test_steps_skip_the_signature_once_the_probes_concluded() -> None:
    html = views.steps(make_view("sonde_a").diagnosis_at(1500.0))
    assert "mt-step--skip" in html and "T<sub>A</sub> s’écarte du jumeau" in html


def test_step_three_shows_the_named_fault_with_its_status() -> None:
    view = make_view("surcharge")
    html = views.steps(view.diagnosis_at(1800.0))
    third = html.split("<li")[3]
    assert "mt-step--found" in third and "mt-step--critical" in third
    assert "surcharge mécanique" in third and "ico ico--critical" in third
    assert "mt-step--bad" not in third


def test_signature_table_marks_only_what_changed() -> None:
    view = make_view("surcharge")
    before, after = view.diagnosis_at(1200.0), view.diagnosis_at(1300.0)
    first = views.signature_table(after)  # no previous render: nothing animates
    assert "is-changed" not in first and "is-new" not in first
    crossed = views.signature_table(after, before.observed, views.matched_labels(before))
    assert crossed.count("is-changed") == 2  # r_i and r_w filled in
    assert crossed.count("is-new") == 1  # the overload row lit up
    same = views.signature_table(after, after.observed, views.matched_labels(after))
    assert "is-changed" not in same and "is-new" not in same
    assert 'tabindex="0"' in first  # the scrollable table takes keyboard focus
    # The title sits outside the scroll area and labels both the region and the table.
    assert 'id="mt-sig-title"' in first and first.count('aria-labelledby="mt-sig-title"') == 2


def test_tables_and_csv() -> None:
    view = make_view("surcharge")
    table = views.residual_table(view, 1800.0)
    assert len(table) == 7
    assert table.loc[0, "Alarme persistante"] == "20 min 9 s"
    assert table.loc[0, "Sens"] == "hausse"
    samples = views.sample_table(view, 95.0)
    assert len(samples) == 10 and samples.loc[1, "Instant"] == "10 s"
    data = views.run_csv(view)
    assert data.startswith("﻿t (s);".encode())
    assert len(data.decode("utf-8-sig").splitlines()) == view.t.size + 1
    name = views.csv_name(Scenario("capteur", "offset", "temp_a", 3.0, 20.0, 7))
    assert name == "essai_simulation_capteur_offset_temp_a_3_20min_graine7.csv"


def test_no_row_lights_up_while_the_signature_settles() -> None:
    # A partial signature (r_i before r_w in an overload) must not light a row while the card
    # still says « indéterminé »; step 3 says when it will read the signature.
    state = replace(make_view("surcharge").diagnosis_at(1800.0), settle_until=1860.0)
    assert views.matched_labels(state) == set()
    assert "is-match" not in views.signature_table(state)
    third = views.steps(state).split("<li")[3]
    assert "mt-step--skip" in third and "lue à 31 min" in third


def test_step_two_is_not_evaluated_once_step_one_concluded() -> None:
    state = replace(
        make_view("surcharge").diagnosis_at(1800.0),
        failures=(("speed", "blocage", 1500.0),),
    )
    assert views.matched_labels(state) == set()
    second = views.steps(state).split("<li")[2]
    assert "mt-step--skip" in second and "cohérentes" not in second


def test_a_false_alarm_on_a_healthy_run_is_named_so() -> None:
    view = make_view("sain")
    assert view.onset_s is None
    state = replace(view.diagnosis_at(1800.0), label=LABEL_OVERLOAD, t_alarm=1700.0)
    card = views.diagnosis_card(state, view)
    assert "fausse alarme" in card and "différent du défaut injecté" not in card


def test_nameplate_shows_the_fitted_laws_parameters() -> None:
    from motor_twin.models.twin import ILLUSTRATIVE_TWIN

    html = views.nameplate(ILLUSTRATIVE_TWIN)
    for symbol in ("R<sub>20</sub>", "R<sub>th0</sub>", "c<sub>v</sub>", "C<sub>th</sub>"):
        assert symbol in html
    assert "0,30" in html  # c_v of the illustrative twin, French decimal comma


def test_nameplate_shows_the_loss_term_and_a_fixed_cooling_coefficient() -> None:
    from motor_twin.models.twin import ILLUSTRATIVE_TWIN

    assert "k<sub>ω</sub>" in views.nameplate(ILLUSTRATIVE_TWIN)
    assert "fixé" in views.nameplate(ILLUSTRATIVE_TWIN, "c_fixed")
    assert "fixé" not in views.nameplate(ILLUSTRATIVE_TWIN, "joint_no_loss")
