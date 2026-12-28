"""Tests of the CWRU evaluation (synthetic recordings; the real files only in the demo test)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from motor_twin.data.cwru import ManifestEntry
from motor_twin.diagnosis import cwru_eval as ce


def _entry(file: str, loc: str = "none", load: float = 0.0) -> ManifestEntry:
    return ManifestEntry(
        file,
        "u",
        "h",
        12000.0,
        ("DE",),
        load,
        1800.0,
        loc,
        None if loc == "none" else 0.007,
        f"load{int(load)}",
    )


def _rf(entry, log_amp, kurt):
    n = len(log_amp)
    return ce.RecordingFeatures(
        entry,
        log_amp,
        kurt,
        np.array(log_amp),
        np.array(log_amp),
        np.zeros((n, 3)),
        np.ones((n, 3)),
    )


def _feats(file: str, amps: np.ndarray, loc: str = "none", load: float = 0.0):
    return _rf(_entry(file, loc, load), np.log(amps), np.full(len(amps), 3.0))


def test_reference_weights_recordings_equally() -> None:
    a = _feats("1.mat", np.full((2, 3), 1.0))  # 2 windows at ln 1 = 0
    b = _feats("2.mat", np.full((8, 3), np.e))  # 8 windows at ln e = 1
    ref = ce.fit_reference([a, b])
    np.testing.assert_allclose(ref.mean, 0.5)  # not 0.8: equal weight per recording
    np.testing.assert_allclose(ref.sd, 0.5)


def test_reference_rejects_empty_and_degenerate() -> None:
    with pytest.raises(ValueError):
        ce.fit_reference([])
    with pytest.raises(ValueError, match="degenerate"):
        ce.fit_reference([_feats("1.mat", np.ones((3, 3)))])


def _ref() -> ce.Reference:
    return ce.Reference(
        np.zeros(3), np.ones(3), ("x",), np.zeros(3), np.ones(3), np.zeros(3), np.ones(3)
    )


def test_strict_majority_and_class_by_median_z() -> None:
    z = np.zeros((4, 3))
    z[:, 1] = 6.0  # BPFI strongly above k in every window
    rec = _rf(_entry("5.mat", "inner"), z, np.full(4, 3.0))
    out = ce.score_recording(rec, _ref(), k=4.0)
    assert out.detected and out.predicted == "BPFI" and out.truth == "BPFI"
    # exactly half of the windows alarm: not a strict majority
    z2 = np.zeros((4, 3))
    z2[:2, 0] = 9.0
    half = ce.score_recording(_rf(_entry("5.mat"), z2, np.zeros(4)), _ref())
    assert not half.detected and half.predicted == ce.NOT_DETECTED
    # z == k does not alarm (strict inequality)
    eq = ce.score_recording(_rf(_entry("5.mat"), np.full((3, 3), 4.0), np.zeros(3)), _ref())
    assert not eq.alarm.any()


def test_confusion_and_healthy_alarm_count() -> None:
    hit = ce.score_recording(
        _rf(_entry("5.mat", "ball"), np.full((3, 3), 5.0) + [0, 0, 1], np.zeros(3)),
        _ref(),
    )
    assert hit.predicted == "BSF"
    cm = ce.confusion([hit])
    assert cm.shape == (3, 4) and cm[2, 2] == 1 and cm.sum() == 1
    healthy = ce.score_recording(
        _rf(_entry("6.mat"), np.array([[5.0, 0, 0], [0, 0, 0], [0, 0, 0]]), np.zeros(3)),
        _ref(),
    )
    assert int(healthy.alarm.sum()) == 1 and not healthy.detected


def test_synthetic_window_features() -> None:
    """A band-limited carrier modulated at BPFO is seen at the BPFO state, not at the others."""
    fs, n = 12000.0, 4 * 12000
    t = np.arange(n) / fs
    fr = 30.0
    f_bpfo = ce.CWRU_DE_BEARING["bpfo_x"] * fr
    rng = np.random.default_rng(0)
    x = (1 + 0.8 * np.cos(2 * np.pi * f_bpfo * t)) * np.cos(2 * np.pi * 3000 * t)
    x = x + 0.05 * rng.normal(size=n)
    clean = 0.05 * rng.normal(size=n) + np.cos(2 * np.pi * 3000 * t)
    amps, kurt, ctrl, post, db, peak_x = ce._window_features(x, fr)
    base, *_ = ce._window_features(clean, fr)
    assert amps.shape == (4, 3) and kurt.shape == (4,) and ctrl.shape == (4, 3)
    assert post.shape == (4, 3) and db.shape == (4, 3) and peak_x.shape == (4, 3)
    assert abs(peak_x[0, 0] - ce.CWRU_DE_BEARING["bpfo_x"]) < 0.05 and np.all(db[:, 0] > 10)
    assert np.all(amps[:, 0] > base[:, 0] + 2.0)  # ln-amplitude at BPFO rises a lot
    assert np.all(amps[:, 0] > amps[:, 1]) and np.all(amps[:, 0] > amps[:, 2])


def test_specificity_counts_controls_and_other_lines() -> None:
    z = np.full((4, 3), 6.0)  # all three lines above k, own = BPFI
    z[:, 1] = 12.0
    rec = _rf(_entry("5.mat", "inner"), z, np.zeros(4))
    out = ce.score_recording(rec, _ref())
    out = dataclasses.replace(out, z_ctrl=np.array([[0.0, 5.0, 1.0]] * 4))
    sp = ce.specificity([out])
    assert sp.own == 12.0 and sp.others == 6.0
    assert sp.share_both_others.k == 1 and sp.share_control[1].k == 1
    assert sp.share_control[0].k == 0 and sp.share_any_control.k == 1


def _family_lines_hz(fr: float) -> list[float]:
    """Independent enumeration of the excluded bearing families (Hz) at shaft frequency fr."""
    b = ce.CWRU_DE_BEARING
    ftf = b["ftf_x"] * fr
    lines = [n * fr for n in range(1, 9)] + [n * ftf for n in range(1, 21)]
    for base in (b["bpfo_x"], b["bpfi_x"]):
        for mult in (1, 2):
            lines += [(mult * base + j) * fr for j in range(-4, 5)]
    for base in (b["bsf_x"], b["bsf_x"] / 2):
        lines += [base * fr + j * ftf for j in range(-4, 5)]
    return lines


def test_posthoc_controls_are_clear_of_the_bearing_families() -> None:
    assert len(ce.CONTROLS_POSTHOC) == 3 and all(1.0 <= c <= 7.0 for c in ce.CONTROLS_POSTHOC)
    for rpm in ce.RPM_RANGE:
        fr = rpm / 60.0
        for c in ce.CONTROLS_POSTHOC:
            f0 = c * fr
            for line in _family_lines_hz(fr):
                # the line's +-2 % plus 2 bins (1 s windows: 1 bin = 1 Hz) excludes the centre
                assert abs(f0 - line) > ce.TOL * line + 2.0, (rpm, c, line)


def test_a_priori_controls_were_on_combination_lines() -> None:
    """The a-priori controls hit bearing lines, so they cannot show a broadband rise."""
    b = ce.CWRU_DE_BEARING
    assert abs(6.83 - (2 * b["bpfi_x"] - 4)) < 0.01
    assert abs(2.75 - (b["bpfo_x"] - 2 * b["ftf_x"])) < 0.05
    assert abs(2.75 - (b["bsf_x"] / 2 + b["ftf_x"])) < 0.01
    assert abs(1.63 - 4 * b["ftf_x"]) < 0.05


def test_manifest_speeds_lie_in_the_rpm_range() -> None:
    from pathlib import Path

    from motor_twin.data.cwru import load_manifest

    manifest = Path(__file__).resolve().parents[1] / "data" / "manifest.csv"
    rpms = [e.rpm for e in load_manifest(manifest)]
    assert min(rpms) >= ce.RPM_RANGE[0] and max(rpms) <= ce.RPM_RANGE[1]


def test_unknown_fault_location_raises() -> None:
    bad = _entry("5.mat", "cage")
    with pytest.raises(ValueError, match="unknown fault_location"):
        ce.evaluate([bad], ".")
    out = ce.score_recording(_rf(bad, np.zeros((3, 3)), np.zeros(3)), _ref())
    with pytest.raises(ValueError, match="unknown fault_location"):
        _ = out.truth


def test_cached_features_must_match_the_manifest_entry() -> None:
    e1 = _entry("5.mat", "inner")
    cached = {"5.mat": _rf(_entry("5.mat", "ball"), np.zeros((3, 3)), np.zeros(3))}
    with pytest.raises(ValueError, match="do not match"):
        ce.evaluate([e1], ".", features=cached)


def test_bearing_groups_and_db_summary() -> None:
    ref = _ref()
    outs = [
        ce.score_recording(
            _rf(_entry(f"{i}.mat", "inner", float(i)), np.full((3, 3), 6.0), np.zeros(3)), ref
        )
        for i in range(4)
    ]
    outs.append(ce.score_recording(_rf(_entry("9.mat"), np.zeros((3, 3)), np.zeros(3)), ref))
    groups = ce.bearing_groups(outs)
    assert sorted(groups) == ["inner 0.007 in", "sain"] and len(groups["inner 0.007 in"]) == 4
    # the key splits by class AND by size, never by load
    mixed = [
        ce.score_recording(
            _rf(
                dataclasses.replace(_entry(f"{i}.mat", loc, 1.0), fault_size_in=size),
                np.full((3, 3), 6.0),
                np.zeros(3),
            ),
            ref,
        )
        for i, (loc, size) in enumerate(
            [("inner", 0.007), ("inner", 0.014), ("ball", 0.007), ("inner", 0.007)]
        )
    ]
    split = ce.bearing_groups(mixed)
    assert sorted(split) == ["ball 0.007 in", "inner 0.007 in", "inner 0.014 in"]
    assert len(split["inner 0.007 in"]) == 2
