"""Tests for the CWRU loader (synthetic .mat files, plus real files if present)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from motor_twin.data import cwru
from motor_twin.data.cwru import (
    CWRU_DE_BEARING,
    CwruRecord,
    ManifestEntry,
    load_entry,
    load_manifest,
    load_record,
)

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("MOTOR_TWIN_CWRU_DIR", REPO / "data" / "raw" / "cwru"))
MANIFEST = REPO / "data" / "manifest.csv"


def _write_mat(path: Path, **arrays: object) -> Path:
    savemat(str(path), arrays)
    return path


def test_load_record_finds_keys_by_suffix(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    de, fe, ba = (rng.normal(size=(500, 1)) for _ in range(3))
    p = _write_mat(
        tmp_path / "x.mat",
        X105_DE_time=de,
        X105_FE_time=fe,
        X105_BA_time=ba,
        X105RPM=np.array([[1797]], dtype=np.uint16),
    )
    rec = load_record(p, fs=12000.0, rpm=1000.0)
    assert isinstance(rec, CwruRecord)
    assert rec.de.shape == (500,) and rec.fe is not None and rec.ba is not None
    np.testing.assert_allclose(rec.de, de.ravel())
    assert rec.fs == 12000.0
    assert rec.rpm == 1797.0  # file value wins over the fallback
    assert not rec.de.flags.writeable


def test_load_record_optional_channels_and_rpm_fallback(tmp_path: Path) -> None:
    p = _write_mat(tmp_path / "n.mat", X097_DE_time=np.ones((10, 1)))
    rec = load_record(p, fs=48000, rpm=1796.0)
    assert rec.fe is None and rec.ba is None
    assert rec.rpm == 1796.0
    assert load_record(p, fs=48000).rpm is None


def test_load_record_missing_de(tmp_path: Path) -> None:
    p = _write_mat(tmp_path / "fe_only.mat", X1_FE_time=np.ones((10, 1)))
    with pytest.raises(ValueError, match="drive-end"):
        load_record(p, fs=12000)


@pytest.mark.parametrize(
    "bad",
    [np.array([[1.0, np.nan, 2.0]]).T, np.ones((4, 4)), np.empty((0, 1))],
    ids=["nan", "2d", "empty"],
)
def test_load_record_rejects_invalid_arrays(tmp_path: Path, bad: np.ndarray) -> None:
    p = _write_mat(tmp_path / "bad.mat", X1_DE_time=bad)
    with pytest.raises(ValueError):
        load_record(p, fs=12000)


def test_load_record_rejects_bad_fs_and_missing_file(tmp_path: Path) -> None:
    p = _write_mat(tmp_path / "ok.mat", X1_DE_time=np.ones((5, 1)))
    with pytest.raises(ValueError, match="fs"):
        load_record(p, fs=0)
    with pytest.raises(ValueError, match="rpm"):
        load_record(p, fs=12000, rpm=-1.0)
    with pytest.raises(FileNotFoundError):
        load_record(tmp_path / "absent.mat", fs=12000)


def test_load_manifest_parsing(tmp_path: Path) -> None:
    csv_path = tmp_path / "m.csv"
    csv_path.write_text(
        "file,url,sha256,fs_hz,channels,load_hp,rpm,fault_location,fault_size_in,split\n"
        "1.mat,http://x/1.mat,abc,12000,DE|FE,0,1796,none,,load0\n"
        "2.mat,http://x/2.mat,def,12000,DE|FE|BA,0,1797,inner,0.007,load0\n",
        encoding="utf-8",
    )
    healthy, faulty = load_manifest(csv_path)
    assert healthy.fault_size_in is None and healthy.channels == ("DE", "FE")
    assert faulty.fault_size_in == 0.007 and faulty.fs_hz == 12000.0
    assert faulty.fault_location == "inner" and faulty.split == "load0"


def test_load_manifest_missing_column_and_bad_number(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text("file,url\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_manifest(p)
    p.write_text(
        "file,url,sha256,fs_hz,channels,load_hp,rpm,fault_location,fault_size_in,split\n"
        "1.mat,u,h,notanumber,DE,0,1796,none,,x\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line 2"):
        load_manifest(p)


def test_repo_manifest_is_consistent() -> None:
    entries = load_manifest(MANIFEST)
    assert len(entries) == 52 and len({e.file for e in entries}) == 52
    main = [e for e in entries if not e.split.startswith("r48_")]
    r48 = [e for e in entries if e.split.startswith("r48_")]
    assert len(main) == 40 and len(r48) == 12
    healthy = [e for e in main if e.fault_location == "none"]
    assert sorted(e.load_hp for e in healthy) == [0, 1, 2, 3]
    assert all(e.split == f"load{int(e.load_hp)}" for e in main)
    faults = [e for e in main if e.fault_location != "none"]
    assert len(faults) == 36 and all(e.fs_hz == 12000.0 for e in faults)
    assert {e.fault_location for e in faults} == {"inner", "ball", "outer@6"}
    assert {e.fault_size_in for e in faults} == {0.007, 0.014, 0.021}
    # robustness set: 48 kHz drive-end faults, 0.007 in, kept out of the main analysis
    assert all(e.fs_hz == 48000.0 and e.fault_size_in == 0.007 for e in r48)
    assert all(e.split == f"r48_load{int(e.load_hp)}" for e in r48)
    assert CWRU_DE_BEARING["bpfo_x"] == 3.5848


def _two_recordings(tmp_path: Path) -> Path:
    """99.mat-like file: its own X099_* arrays plus a copy of X098_* and a stray 'ans'."""
    return _write_mat(
        tmp_path / "99.mat",
        X098_DE_time=np.full((20, 1), 98.0),
        X098_FE_time=np.full((20, 1), -98.0),
        X099_DE_time=np.full((30, 1), 99.0),
        X099_FE_time=np.full((30, 1), -99.0),
        X099RPM=np.array([[1750]]),
        X098RPM=np.array([[1772]]),
        ans=np.ones((2, 2)),
    )


def test_find_key_prefers_the_files_own_number(tmp_path: Path) -> None:
    rec = load_record(_two_recordings(tmp_path), fs=48000.0)
    assert rec.de.size == 30 and rec.de[0] == 99.0
    assert rec.fe is not None and rec.fe[0] == -99.0
    assert rec.rpm == 1750.0


def test_find_key_still_raises_when_ambiguous(tmp_path: Path) -> None:
    p = _write_mat(tmp_path / "7.mat", X098_DE_time=np.ones((5, 1)), X099_DE_time=np.ones((5, 1)))
    with pytest.raises(ValueError, match="several keys"):
        load_record(p, fs=12000.0)


def _entry(file: str, sha: str, **kw: object) -> ManifestEntry:
    base = {
        "url": "http://x",
        "fs_hz": 12000.0,
        "channels": ("DE",),
        "load_hp": 0.0,
        "rpm": 1796.0,
        "fault_location": "none",
        "fault_size_in": None,
        "split": "load0",
    }
    return ManifestEntry(file=file, sha256=sha, **{**base, **kw})  # type: ignore[arg-type]


def test_load_entry_checks_sha256(tmp_path: Path) -> None:
    p = _write_mat(tmp_path / "5.mat", X005_DE_time=np.arange(10.0).reshape(-1, 1))
    good = hashlib.sha256(p.read_bytes()).hexdigest()
    rec = load_entry(_entry("5.mat", good), tmp_path)
    assert rec.de.size == 10 and rec.rpm == 1796.0
    with pytest.raises(ValueError, match=r"5\.mat.*SHA-256"):
        load_entry(_entry("5.mat", "0" * 64), tmp_path)


def test_load_entry_rejects_paths_in_file_name(tmp_path: Path) -> None:
    for bad in ("../5.mat", "sub/5.mat", "..\\5.mat", "x.mat", "5.mat.exe"):
        with pytest.raises(ValueError, match="bare"):
            load_entry(_entry(bad, "0" * 64), tmp_path)


def test_size_cap_reads_at_most_cap_plus_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write_mat(tmp_path / "5.mat", X005_DE_time=np.ones((1000, 1)))
    monkeypatch.setattr(cwru, "MAX_MAT_BYTES", 100)
    requested: list[int] = []
    returned: list[int] = []
    real_open = Path.open

    def spy_open(self: Path, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        fh = real_open(self, *args, **kwargs)
        real_read = fh.read

        def read(size: int = -1) -> bytes:
            requested.append(size)
            data = real_read(size)
            returned.append(len(data))
            return data

        fh.read = read
        return fh

    monkeypatch.setattr(Path, "open", spy_open)
    with pytest.raises(ValueError, match="exceeds"):
        load_record(p, fs=12000.0)
    assert requested and all(0 <= n <= 101 for n in requested)  # never an unbounded read
    assert sum(returned) <= 101


def test_element_cap_checked_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write_mat(tmp_path / "5.mat", X005_DE_time=np.ones((1000, 1)))
    monkeypatch.setattr(cwru, "MAX_MAT_ELEMENTS", 999)

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("loadmat must not be called")

    monkeypatch.setattr(cwru, "loadmat", boom)
    with pytest.raises(ValueError, match="elements"):
        load_record(p, fs=12000.0)


def test_site_bsf_is_twice_the_ball_spin_frequency_of_the_site_geometry() -> None:
    g = CWRU_DE_BEARING
    d, big_d = g["ball_diameter_in"], g["pitch_diameter_in"]
    spin = big_d / (2 * d) * (1 - (d / big_d) ** 2)  # contact angle 0
    assert spin == pytest.approx(2.357, abs=1e-3)
    assert g["bsf_x"] == pytest.approx(2 * spin, rel=1e-3)


def test_only_needed_variables_are_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _two_recordings(tmp_path)
    seen: list[list[str]] = []
    real = cwru.loadmat

    def spy(*args: object, **kw: object) -> object:
        seen.append(list(kw["variable_names"]))  # type: ignore[call-overload]
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(cwru, "loadmat", spy)
    load_record(p, fs=48000.0)
    assert sorted(seen[0]) == ["X099RPM", "X099_DE_time", "X099_FE_time"]


def test_manifest_rejects_bad_file_names_and_missing_fields(tmp_path: Path) -> None:
    head = "file,url,sha256,fs_hz,channels,load_hp,rpm,fault_location,fault_size_in,split\n"
    p = tmp_path / "m.csv"
    p.write_text(head + "../1.mat,u,h,12000,DE,0,1796,none,,load0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bare"):
        load_manifest(p)
    p.write_text(head + "1.mat,u,h,12000,DE,0\n", encoding="utf-8")  # short row
    with pytest.raises(ValueError, match="empty fields"):
        load_manifest(p)
    p.write_text(head + "1.mat,u,h,12000,DE,0,1796,none\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_manifest(p)


@pytest.mark.skipif(not (RAW_DIR / "97.mat").exists(), reason="real CWRU files not downloaded")
def test_real_files_match_manifest() -> None:
    for entry in load_manifest(MANIFEST):
        if not (RAW_DIR / entry.file).exists():
            continue
        rec = load_entry(entry, RAW_DIR)  # checks the SHA-256
        assert np.all(np.isfinite(rec.de)) and rec.de.size > 100_000
        assert rec.rpm is not None
        assert abs(rec.rpm - entry.rpm) < 1e-9 or entry.file in {"98.mat", "99.mat"}
        assert (rec.fe is not None) == ("FE" in entry.channels)
        assert (rec.ba is not None) == ("BA" in entry.channels)


@pytest.mark.skipif(not (RAW_DIR / "99.mat").exists(), reason="real CWRU files not downloaded")
def test_real_99_loads_its_own_arrays_not_the_98_copy() -> None:
    entry = next(e for e in load_manifest(MANIFEST) if e.file == "99.mat")
    rec = load_entry(entry, RAW_DIR)
    assert rec.de.size == 485063  # X099_DE_time; the X098 copy has 483903 samples
