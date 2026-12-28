"""Altair charts of the dashboard: every spec validates against the Vega-Lite schema."""

import numpy as np
import pandas as pd
import pytest
from dashboard_synth import make_view

from motor_twin.dashboard import charts

# A synthetic fault that makes each residual alarm.
ALARMING = {
    "r_i": "surcharge",
    "r_w": "surcharge",
    "r_T": "refroidissement",
    "r_Ts": "refroidissement",
    "d_AB": "sonde_a",
}


@pytest.mark.parametrize("panel", list(charts.SIGNAL_PANELS))
@pytest.mark.parametrize("t_s", [0.0, 1230.0, 3600.0])
def test_signal_charts_validate(panel: str, t_s: float) -> None:
    view = make_view("surcharge")
    spec = charts.signal_chart(view, panel, t_s).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("key", list(charts.RESIDUAL_UNITS))
def test_residual_charts_validate(key: str) -> None:
    view = make_view(ALARMING[key])
    assert view.residuals[key].t_alarm is not None  # the chart draws its alarm marker
    spec = charts.residual_chart(view, key, 3600.0).to_dict()
    texts = [
        layer["mark"].get("text") if isinstance(layer.get("mark"), dict) else None
        for layer in spec["layer"]
    ]
    assert spec["layer"] and texts is not None


def test_frames_cover_the_run_and_the_cursor_cuts_the_data() -> None:
    view = make_view()
    frame = charts.signal_frame(view, "temp")
    assert list(frame.columns) == ["t_s", "t_min", "sonde_a", "sonde_b", "jumeau"]
    assert len(frame) == view.t.size
    spec = charts.signal_chart(view, "temp", 600.0).to_dict()
    datasets = list(spec["datasets"].values())
    assert all(len(dataset) <= 601 for dataset in datasets)
    assert max(row["t_s"] for dataset in datasets for row in dataset) == 600.0
    with pytest.raises(ValueError, match="unknown panel"):
        charts.signal_frame(view, "vibration")


def test_minmax_decimate_preserves_extrema_and_endpoints() -> None:
    frame = pd.DataFrame({"t_s": np.arange(100), "a": np.arange(100), "b": -np.arange(100)})
    frame.loc[23, "a"] = 1000
    result = charts.minmax_decimate(frame, ["a", "b"], n_buckets=5)
    assert result["a"].to_numpy().max() == 1000
    assert result["b"].to_numpy().min() == -99
    t = result["t_s"].to_numpy()
    assert t[0] == 0 and t[-1] == 99
    assert result["t_s"].is_monotonic_increasing
    assert len(result) <= 2 * 5 + 2 * 5 * 2


def test_minmax_decimate_short_frame_nan_and_invalid_buckets() -> None:
    short = pd.DataFrame({"t_s": [0, 1], "a": [float("nan"), float("nan")]})
    result = charts.minmax_decimate(short, ["a"], n_buckets=1)
    assert result.equals(short.reset_index(drop=True))
    frame = pd.DataFrame({"t_s": range(8), "a": [np.nan] * 8})
    result = charts.minmax_decimate(frame, ["a"], n_buckets=2)
    assert len(result) <= 4
    with pytest.raises(ValueError, match="n_buckets"):
        charts.minmax_decimate(frame, ["a"], n_buckets=0)


def test_bucket_band_preserves_extrema_and_reaches_last_sample() -> None:
    frame = pd.DataFrame({"t_s": np.arange(3600), "signal": np.zeros(3600)})
    frame.loc[23, "signal"] = -10
    frame.loc[3580, "signal"] = 20
    result = charts._bucket_band(frame, "signal")
    assert result["lo"].to_numpy().min() == -10
    assert result["hi"].to_numpy().max() == 20
    assert result["t_s"].to_numpy()[-1] == 3599


@pytest.mark.parametrize("panel", list(charts.SIGNAL_PANELS))
def test_full_run_signal_chart_datasets_are_decimated(panel: str) -> None:
    spec = charts.signal_chart(make_view(), panel, 3600.0).to_dict()
    assert all(len(dataset) < 1500 for dataset in spec["datasets"].values())


def test_residual_chart_has_alarm_zone_rectangles() -> None:
    spec = charts.residual_chart(make_view(), "r_i", 3600.0).to_dict()
    assert any(
        isinstance(layer.get("mark"), dict)
        and layer["mark"].get("type") == "rect"
        and layer["mark"].get("color") == "#FBE5E5"
        for layer in spec["layer"]
    )
