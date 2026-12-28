"""Loader for the Case Western Reserve University (CWRU) bearing dataset.

Origin: public dataset, physical experiment recorded by others (CWRU Bearing
Data Center). The site states no licence or terms of use. Downloaded ``.mat``
files are untrusted data: they are only read with
:func:`scipy.io.loadmat` (no pickle, no code execution).

Each file's sampling rate is never assumed: ``fs`` is an explicit argument of
:func:`load_record` and a column of ``data/manifest.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat, whosmat

__all__ = [
    "CWRU_BEARING_INFO_URL",
    "CWRU_DE_BEARING",
    "CWRU_FE_BEARING",
    "CWRU_GEOMETRY_DATE",
    "CwruRecord",
    "ManifestEntry",
    "MAX_MAT_BYTES",
    "MAX_MAT_ELEMENTS",
    "load_entry",
    "load_manifest",
    "load_record",
]

# --- CWRU bearing geometry -------------------------------------------------
# Source: https://engineering.case.edu/bearingdatacenter/bearing-information
# (read 2026-12-02). Dimensions are in inches as given by the site; the defect
# frequencies are "multiple of running speed" (dimensionless ratios f_defect /
# f_shaft, the site labels the unit "Hz"). Values copied from the page, not
# recomputed.
CWRU_BEARING_INFO_URL = "https://engineering.case.edu/bearingdatacenter/bearing-information"
CWRU_GEOMETRY_DATE = "2026-12-02"

# Drive end: "6205-2RS JEM SKF, deep groove ball bearing".
CWRU_DE_BEARING: dict[str, float] = {
    "inside_diameter_in": 0.9843,
    "outside_diameter_in": 2.0472,
    "thickness_in": 0.5906,
    "ball_diameter_in": 0.3126,
    "pitch_diameter_in": 1.537,
    "bpfi_x": 5.4152,  # inner race, multiple of shaft rate
    "bpfo_x": 3.5848,  # outer race, multiple of shaft rate
    "ftf_x": 0.39828,  # cage train, multiple of shaft rate
    # Rolling element: the site's value is TWICE the ball-spin frequency computed from the site's
    # geometry, (D / 2d)(1 - (d/D)^2) = 2.357 x: a ball defect strikes both races once per spin.
    "bsf_x": 4.7135,
}

# Fan end: "6203-2RS JEM SKF, deep groove ball bearing".
CWRU_FE_BEARING: dict[str, float] = {
    "inside_diameter_in": 0.6693,
    "outside_diameter_in": 1.5748,
    "thickness_in": 0.4724,
    "ball_diameter_in": 0.2656,
    "pitch_diameter_in": 1.122,
    "bpfi_x": 4.9469,
    "bpfo_x": 3.0530,
    "ftf_x": 0.3817,
    "bsf_x": 3.9874,
}

_CHANNELS = ("DE", "FE", "BA")
MAX_MAT_BYTES = 64 * 1024 * 1024  # a CWRU file is below 10 MB; refuse anything bigger (untrusted)
MAX_MAT_ELEMENTS = 5_000_000  # per loaded variable (the largest CWRU channel has ~0.5 M)
_FILE_NAME = re.compile(r"[0-9]+\.mat")  # bare name, no directory part


@dataclass(frozen=True, eq=False)
class CwruRecord:
    """One CWRU recording (arrays are read-only copies, float64, 1-D).

    Attributes:
        file: Path of the ``.mat`` file.
        de: Drive-end accelerometer signal (acceleration, as stored in the file).
        fe: Fan-end accelerometer signal, or ``None``.
        ba: Base-plate accelerometer signal, or ``None``.
        fs: Sampling rate in Hz (given by the caller / manifest).
        rpm: Shaft speed in rev/min (from the file if present, else the argument),
            or ``None`` if unknown.
    """

    file: Path
    de: NDArray[np.float64]
    fe: NDArray[np.float64] | None
    ba: NDArray[np.float64] | None
    fs: float
    rpm: float | None


@dataclass(frozen=True)
class ManifestEntry:
    """One row of ``data/manifest.csv``."""

    file: str
    url: str
    sha256: str
    fs_hz: float
    channels: tuple[str, ...]
    load_hp: float
    rpm: float
    fault_location: str
    fault_size_in: float | None
    split: str


def _clean_channel(name: str, value: object) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"channel {name}: expected a non-empty 1-D signal, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"channel {name}: contains NaN or infinite values")
    arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _find_key(keys: list[str], suffix: str, path: Path, prefix: str | None = None) -> str | None:
    """Key ending with ``suffix``. Several matches: keep the one starting with ``prefix``.

    Some files hold the arrays of another recording (99.mat also contains X098_*): the file's
    own number (``X{n:03d}``) decides. Still ambiguous: ValueError.
    """
    found = [k for k in keys if k.endswith(suffix)]
    if len(found) > 1 and prefix is not None:
        own = [k for k in found if k.startswith(prefix)]
        if len(own) == 1:
            return own[0]
    if len(found) > 1:
        raise ValueError(f"{path.name}: several keys end with {suffix!r}: {found}")
    return found[0] if found else None


def _read_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as fh:
        raw = fh.read(MAX_MAT_BYTES + 1)  # never read more than the cap
    if len(raw) > MAX_MAT_BYTES:
        raise ValueError(f"{path.name}: exceeds the {MAX_MAT_BYTES} bytes limit")
    return raw


def _record_from_bytes(raw: bytes, path: Path, fs: float, rpm: float | None) -> CwruRecord:
    if not (math.isfinite(fs) and fs > 0):
        raise ValueError(f"fs must be a positive finite number, got {fs!r}")
    if rpm is not None and not (math.isfinite(rpm) and rpm > 0):
        raise ValueError(f"rpm must be a positive finite number, got {rpm!r}")

    # List the variables first, then load only the ones needed (no pickle, no big extras).
    listing = {n: shape for n, shape, _ in whosmat(io.BytesIO(raw)) if not n.startswith("__")}
    all_keys = list(listing)
    prefix = f"X{int(path.stem):03d}" if path.stem.isdigit() else None
    chan_prefix = None if prefix is None else prefix + "_"
    chosen: dict[str, str | None] = {
        ch: _find_key(all_keys, f"_{ch}_time", path, chan_prefix) for ch in _CHANNELS
    }
    rpm_key = _find_key(all_keys, "RPM", path, None if prefix is None else prefix + "RPM")
    if chosen["DE"] is None:
        raise ValueError(
            f"{path.name}: no drive-end channel (key ending '_DE_time'); keys: {all_keys}"
        )
    wanted = [k for k in (*chosen.values(), rpm_key) if k is not None]
    for key in wanted:  # element-count cap checked on the header, before any array is built
        if math.prod(listing[key]) > MAX_MAT_ELEMENTS:
            raise ValueError(
                f"{path.name}: variable {key!r} has more than {MAX_MAT_ELEMENTS} elements"
            )
    mat = loadmat(io.BytesIO(raw), variable_names=wanted)

    arrays: dict[str, NDArray[np.float64] | None] = {}
    for ch, key in chosen.items():
        arrays[ch] = None if key is None else _clean_channel(f"{ch} ({key})", mat[key])
    file_rpm: float | None = None
    if rpm_key is not None:
        values = np.asarray(mat[rpm_key], dtype=np.float64).reshape(-1)
        if values.size != 1 or not math.isfinite(values[0]) or values[0] <= 0:
            raise ValueError(f"{path.name}: invalid RPM value in key {rpm_key!r}")
        file_rpm = float(values[0])
    return CwruRecord(
        file=path,
        de=arrays["DE"],  # type: ignore[arg-type]  # checked above
        fe=arrays["FE"],
        ba=arrays["BA"],
        fs=float(fs),
        rpm=file_rpm if file_rpm is not None else rpm,
    )


def load_record(path: str | Path, fs: float, rpm: float | None = None) -> CwruRecord:
    """Load one CWRU ``.mat`` file.

    Args:
        path: ``.mat`` file (at most :data:`MAX_MAT_BYTES` bytes).
        fs: Sampling rate in Hz (from the manifest; never assumed).
        rpm: Fallback shaft speed in rev/min, used if the file has no ``RPM`` key.

    When a file holds several recordings (99.mat also contains X098_*), the keys prefixed with
    the file's own number are used (``X{n:03d}_``, ``X{n:03d}RPM``).

    Raises:
        ValueError: invalid ``fs`` or ``rpm``, file too large, no ``*_DE_time`` channel, an
            ambiguous key, or an invalid (non-1-D, empty, non-finite) array.
        FileNotFoundError: the file does not exist.
    """
    path = Path(path)
    return _record_from_bytes(_read_bytes(path), path, fs, rpm)


def load_entry(entry: ManifestEntry, raw_dir: str | Path) -> CwruRecord:
    """Load the file of a manifest row after checking its SHA-256 (hash of the bytes read).

    Raises:
        ValueError: ``entry.file`` is not a bare ``<digits>.mat`` name, the file is too large,
            or its SHA-256 differs from the manifest (the message names the file).
        FileNotFoundError: the file does not exist.
    """
    if not _FILE_NAME.fullmatch(entry.file):
        raise ValueError(f"manifest file {entry.file!r} is not a bare '<digits>.mat' name")
    path = Path(raw_dir) / entry.file
    raw = _read_bytes(path)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry.sha256.lower():
        raise ValueError(f"{entry.file}: SHA-256 {digest} differs from the manifest")
    return _record_from_bytes(raw, path, entry.fs_hz, entry.rpm)


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    """Parse ``data/manifest.csv`` (channels separated by ``|``).

    ``fault_size_in`` is empty for healthy recordings and parsed to ``None``.

    Raises:
        ValueError: a required column is missing or a number is invalid.
    """
    required = [
        "file",
        "url",
        "sha256",
        "fs_hz",
        "channels",
        "load_hp",
        "rpm",
        "fault_location",
        "fault_size_in",
        "split",
    ]
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, restval="")
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest {path}: missing columns {missing}")
        entries: list[ManifestEntry] = []
        for line, row in enumerate(reader, start=2):
            blanks = [c for c in required if c != "fault_size_in" and not (row[c] or "").strip()]
            if blanks:
                raise ValueError(f"manifest {path}, line {line}: empty fields {blanks}")
            if not _FILE_NAME.fullmatch(row["file"].strip()):
                raise ValueError(
                    f"manifest {path}, line {line}: file {row['file']!r} is not a bare "
                    "'<digits>.mat' name"
                )
            try:
                size = (row["fault_size_in"] or "").strip()
                entries.append(
                    ManifestEntry(
                        file=row["file"].strip(),
                        url=row["url"].strip(),
                        sha256=row["sha256"].strip(),
                        fs_hz=float(row["fs_hz"]),
                        channels=tuple(c for c in row["channels"].strip().split("|") if c),
                        load_hp=float(row["load_hp"]),
                        rpm=float(row["rpm"]),
                        fault_location=row["fault_location"].strip(),
                        fault_size_in=float(size) if size else None,
                        split=row["split"].strip(),
                    )
                )
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"manifest {path}, line {line}: {exc}") from exc
    return entries
