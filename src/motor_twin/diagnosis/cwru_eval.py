# ruff: noqa: E501  (long French report strings)
"""Detection and false-alarm evaluation on the CWRU bearing dataset (leave-one-load-out).

Origin of the data: public dataset, physical experiment recorded by others (CWRU Bearing Data
Center; the site states no licence).

Protocol, fixed in advance (no tuning on any fault data):

* windows: 1 s, non-overlapping, at 12 kHz (healthy 48 kHz files decimated by 4 first with an
  anti-aliasing FIR, zero phase); drive-end channel only, mean of the recording removed;
* features per window: PEAK amplitude of the envelope spectrum (after the fixed 2-4 kHz
  band-pass) at BPFO, BPFI and BSF (site multiples x shaft frequency of the manifest, search
  window ±2 %), taken in log; plus the band kurtosis (reported, not used by the decision);
* healthy reference of a fold: mean and standard deviation of the log-amplitude per envelope
  state over the healthy windows of the three training-load healthy recordings, each recording
  weighted equally; no speed model;
* decision: window alarm if any z > k (k = 4, z = (log amplitude - mean) / SD, upper side
  only); a recording is "détecté" if a strict majority of its windows alarm; its class is the
  state with the largest median z over its alarmed windows;
* leave-one-load-out: the held-out load's recordings (healthy and faulty) never enter the fit.

Honesty note: the 2-4 kHz band was chosen on 2026-12-02 while looking at the 0 hp recordings, so
the 0 hp fold is not fully untouched; the 1-3 hp folds are.

Statistical assumptions: windows of one recording are correlated (same recording, same
conditions): rates per window are descriptive only; the inference unit is the recording.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, decimate, sosfiltfilt

from motor_twin.data.cwru import CWRU_DE_BEARING, ManifestEntry, load_entry
from motor_twin.diagnosis.evaluation import clopper_pearson
from motor_twin.signal.envelope import envelope_spectrum
from motor_twin.signal.indicators import kurtosis, line_amplitude

__all__ = [
    "BAND_HZ",
    "FS_ANALYSIS",
    "K_ALARM",
    "STATES",
    "TRUTH_STATE",
    "CONTROLS",
    "CONTROLS_POSTHOC",
    "CwruEvaluation",
    "FoldResult",
    "RecordingFeatures",
    "RecordingOutcome",
    "Reference",
    "RateCI",
    "evaluate",
    "extract_features",
    "fit_reference",
    "format_report",
    "score_recording",
]

FS_ANALYSIS = 12_000.0  # Hz, analysis sampling frequency (the fault files' rate)
WINDOW_S = 1.0  # s
BAND_HZ = (2_000.0, 4_000.0)  # Hz, fixed band-pass (see the honesty note)
TOL = 0.02  # ±2 % search window around each expected defect frequency
K_ALARM = 4.0  # alarm threshold (-), same k as level A
STATES = ("BPFO", "BPFI", "BSF")
_STATE_KEY = {"BPFO": "bpfo_x", "BPFI": "bpfi_x", "BSF": "bsf_x"}
TRUTH_STATE = {"outer@6": "BPFO", "inner": "BPFI", "ball": "BSF"}
# Control lines (specificity check, NOT used by the decision): multiples of the shaft frequency
# chosen in advance away from integer harmonics and from BPFO, BPFI, BSF, FTF and their harmonics.
CONTROLS = (1.63, 2.75, 6.83)
RPM_RANGE = (1721.0, 1797.0)  # slowest and fastest speed (rev/min) among the manifest files
NOT_DETECTED = "non détecté"
_AMP_FLOOR = 1e-15  # smallest amplitude used in a log ratio (keeps the dB finite)
R48_PREFIX = (
    "r48_"  # manifest split of the 48 kHz same-chain robustness set (outside the main analysis)
)
HONESTY_NOTE = (
    "Réserve : la bande 2–4 kHz a été choisie le 2026-12-02 en regardant les enregistrements "
    "à 0 hp ; le pli 0 hp n'est donc pas totalement vierge, les plis 1 à 3 hp le sont."
)


@dataclass(frozen=True)
class RateCI:
    """A proportion k/n with its exact Clopper-Pearson 95 % interval (dimensionless)."""

    k: int
    n: int

    @property
    def value(self) -> float:
        return self.k / self.n if self.n else math.nan

    @property
    def interval(self) -> tuple[float, float]:
        return clopper_pearson(self.k, self.n) if self.n else (math.nan, math.nan)

    def __str__(self) -> str:
        if not self.n:
            return "n/a"
        lo, hi = self.interval
        return f"{self.k}/{self.n} = {self.value:.0%} [IC95 {lo:.0%}–{hi:.0%}]"


@dataclass(frozen=True)
class RecordingFeatures:
    """Per-window features of one recording (n windows)."""

    entry: ManifestEntry
    log_amp: NDArray[np.float64]  # (n, 3): ln of the PEAK envelope-line amplitude, STATES order
    kurt: NDArray[np.float64]  # (n,): kurtosis of the band-passed window (-)
    log_ctrl: NDArray[np.float64]  # (n, 3): same at the CONTROLS frequencies (not in the decision)
    log_post: NDArray[np.float64]  # (n, 3): same at CONTROLS_POSTHOC (a posteriori, exploratory)
    db: NDArray[np.float64]  # (n, 3): line peak over its local floor (dB), STATES order
    peak_x: NDArray[np.float64]  # (n, 3): frequency of the peak of each window, in x fr

    @property
    def n_windows(self) -> int:
        return int(self.log_amp.shape[0])


@dataclass(frozen=True)
class Reference:
    """Healthy reference of one fold: mean and SD of the log-amplitude per state."""

    mean: NDArray[np.float64]
    sd: NDArray[np.float64]
    train_files: tuple[str, ...]
    ctrl_mean: NDArray[np.float64]
    ctrl_sd: NDArray[np.float64]
    post_mean: NDArray[np.float64]
    post_sd: NDArray[np.float64]


@dataclass(frozen=True)
class RecordingOutcome:
    """Decision for one recording."""

    entry: ManifestEntry
    z: NDArray[np.float64]  # (n, 3)
    z_ctrl: NDArray[np.float64]  # (n, 3) at the control frequencies, same reference
    z_post: NDArray[np.float64]  # (n, 3) at CONTROLS_POSTHOC (a posteriori, exploratory)
    db: NDArray[np.float64]  # (n, 3) line peak over local floor (dB)
    peak_x: NDArray[np.float64]  # (n, 3) peak frequency in x fr
    alarm: NDArray[np.bool_]  # (n,)
    detected: bool
    predicted: str  # a state of STATES, or NOT_DETECTED
    median_kurtosis: float

    @property
    def truth(self) -> str | None:
        """True state (BPFO/BPFI/BSF) of a faulty recording, ``None`` if healthy."""
        loc = self.entry.fault_location
        if loc == "none":
            return None
        if loc not in TRUTH_STATE:
            raise ValueError(f"{self.entry.file}: unknown fault_location {loc!r}")
        return TRUTH_STATE[loc]


@dataclass(frozen=True)
class FoldResult:
    """One leave-one-load-out fold."""

    load_hp: float
    reference: Reference
    outcomes: tuple[RecordingOutcome, ...]  # the held-out load's recordings (main analysis)
    robustness: tuple[RecordingOutcome, ...] = ()  # 48 kHz same-chain faults of that load


@dataclass(frozen=True)
class CwruEvaluation:
    folds: tuple[FoldResult, ...]
    k: float

    @property
    def outcomes(self) -> tuple[RecordingOutcome, ...]:
        return tuple(o for f in self.folds for o in f.outcomes)

    def r48(self) -> list[RecordingOutcome]:
        """48 kHz same-chain fault recordings (robustness set, outside the main analysis)."""
        return [o for f in self.folds for o in f.robustness]

    def faulty(self) -> list[RecordingOutcome]:
        return [o for o in self.outcomes if o.truth is not None]

    def healthy(self) -> list[RecordingOutcome]:
        return [o for o in self.outcomes if o.truth is None]


# ------------------------------------------------------ controls clear of the bearing families


def fault_family_multiples() -> list[float]:
    """Multiples of the shaft frequency occupied by the bearing families (a posteriori rule).

    n*fr (n <= 8), n*FTF (n <= 20), BPFO and BPFI +- j*fr, 2*BPFO and 2*BPFI +- j*fr (j <= 4),
    BSF and BSF/2 +- j*FTF (j <= 4).
    """
    b = CWRU_DE_BEARING
    ftf, bsf = b["ftf_x"], b["bsf_x"]
    lines = [float(n) for n in range(1, 9)] + [n * ftf for n in range(1, 21)]
    for base in (b["bpfo_x"], b["bpfi_x"]):
        lines += [m * base + j for m in (1, 2) for j in range(-4, 5)]
    lines += [base + j * ftf for base in (bsf, bsf / 2) for j in range(-4, 5)]
    return sorted(x for x in lines if x > 0)


def clear_control_multiples(
    rpm_range: tuple[float, float] = RPM_RANGE,
    n: int = 3,
    lo: float = 1.0,
    hi: float = 7.0,
    step: float = 0.0005,
) -> tuple[float, ...]:
    """Centres of the ``n`` widest gaps of [lo, hi] x fr clear of every family line.

    A family line L is excluded over L*(1 +- TOL) widened by 2 bins (2/WINDOW_S Hz, i.e. 2/fr in
    multiples), at the slowest and the fastest speed. A control c is clear if its centre lies in
    no excluded interval (the gaps are too narrow to also keep the control's own +-TOL window
    clear: it may graze the edge of an excluded interval). Rule: centres of the n widest runs.
    """
    lines = fault_family_multiples()
    grid = np.arange(lo, hi + step / 2, step)
    clear = np.ones(grid.size, dtype=bool)
    for rpm in rpm_range:
        margin = 2.0 / WINDOW_S / (rpm / 60.0)
        for line in lines:
            low, high = line * (1 - TOL) - margin, line * (1 + TOL) + margin
            clear &= ~((grid >= low) & (grid <= high))
    runs: list[tuple[float, float]] = []
    start = None
    for i, ok in enumerate(clear):
        if ok and start is None:
            start = i
        if start is not None and (not ok or i == clear.size - 1):
            end = i if ok else i - 1
            runs.append((grid[end] - grid[start], (grid[start] + grid[end]) / 2))
            start = None
    widest = sorted(runs, reverse=True)[:n]
    if len(widest) < n:
        raise ValueError("not enough clear gaps for the control frequencies")
    return tuple(round(float(c), 3) for _, c in sorted(widest, key=lambda r: r[1]))


CONTROLS_POSTHOC = clear_control_multiples()  # a posteriori, exploratory


# --------------------------------------------------------------------------- features


def _prepare_signal(entry: ManifestEntry, raw_dir: Path) -> NDArray[np.float64]:
    """Drive-end signal at 12 kHz, mean removed (48 kHz files decimated by 4 first)."""
    rec = load_entry(entry, raw_dir)
    x = rec.de - float(np.mean(rec.de))
    if entry.fs_hz == 48_000.0:
        x = np.asarray(decimate(x, 4, ftype="fir", zero_phase=True), dtype=float)
    elif entry.fs_hz != FS_ANALYSIS:
        raise ValueError(f"{entry.file}: unexpected fs {entry.fs_hz} Hz")
    return x


def _window_features(x: NDArray[np.float64], fr: float) -> tuple[NDArray[np.float64], ...]:
    """(log_amp, kurt, log_ctrl, log_post, db, peak_x) of every 1 s window of ``x``."""
    n = int(round(WINDOW_S * FS_ANALYSIS))
    count = x.size // n
    if count < 1:
        raise ValueError("recording shorter than one window")
    sos = butter(4, BAND_HZ, btype="bandpass", output="sos", fs=FS_ANALYSIS)
    amps = np.empty((count, len(STATES)))
    db = np.empty((count, len(STATES)))
    peak_x = np.empty((count, len(STATES)))
    ctrl = np.empty((count, len(CONTROLS)))
    post = np.empty((count, len(CONTROLS_POSTHOC)))
    kurt = np.empty(count)
    for i in range(count):
        w = x[i * n : (i + 1) * n]
        f, a = envelope_spectrum(w, FS_ANALYSIS, BAND_HZ)
        for j, state in enumerate(STATES):
            f0 = CWRU_DE_BEARING[_STATE_KEY[state]] * fr
            inside = np.abs(f - f0) <= TOL * f0
            amps[i, j] = line_amplitude(f, a, f0, TOL * f0)
            peak_x[i, j] = f[inside][int(np.argmax(a[inside]))] / fr
            near = (np.abs(f - f0) <= 0.10 * f0) & ~inside  # local floor, outside the window
            floor = max(float(np.median(a[near])), _AMP_FLOOR)  # an all-zero floor stays finite
            db[i, j] = 20.0 * np.log10(max(amps[i, j], _AMP_FLOOR) / floor)
        for j, mult in enumerate(CONTROLS):
            f0 = mult * fr
            ctrl[i, j] = line_amplitude(f, a, f0, TOL * f0)
        for j, mult in enumerate(CONTROLS_POSTHOC):
            f0 = mult * fr
            post[i, j] = line_amplitude(f, a, f0, TOL * f0)
        kurt[i] = kurtosis(sosfiltfilt(sos, w))
    tiny = np.finfo(float).tiny
    return (
        np.log(np.maximum(amps, tiny)),
        kurt,
        np.log(np.maximum(ctrl, tiny)),
        np.log(np.maximum(post, tiny)),
        db,
        peak_x,
    )


def extract_features(entry: ManifestEntry, raw_dir: str | Path) -> RecordingFeatures:
    """Per-window features of one manifest recording (SHA-256 checked by ``load_entry``)."""
    if entry.fault_location != "none" and entry.fault_location not in TRUTH_STATE:
        raise ValueError(f"{entry.file}: unknown fault_location {entry.fault_location!r}")
    x = _prepare_signal(entry, Path(raw_dir))
    return RecordingFeatures(entry, *_window_features(x, entry.rpm / 60.0))


# ----------------------------------------------------------------- reference and decision


def fit_reference(healthy: Sequence[RecordingFeatures]) -> Reference:
    """Mean and SD of the log-amplitude per state, each recording weighted equally.

    Weights: 1/n_r for every window of recording r (normalised); SD = weighted standard
    deviation about the weighted mean (population form).
    """
    if not healthy:
        raise ValueError("need at least one healthy recording")
    values = np.vstack([np.hstack([r.log_amp, r.log_ctrl, r.log_post]) for r in healthy])
    weights = np.concatenate([np.full(r.n_windows, 1.0 / r.n_windows) for r in healthy])
    weights = weights / weights.sum()
    mean = weights @ values
    var = weights @ (values - mean) ** 2
    sd = np.sqrt(var)
    if not np.all(sd > 0):
        raise ValueError("degenerate healthy reference (zero spread)")
    n = len(STATES)
    return Reference(
        mean[:n],
        sd[:n],
        tuple(r.entry.file for r in healthy),
        mean[n : n + 3],
        sd[n : n + 3],
        mean[n + 3 :],
        sd[n + 3 :],
    )


def score_recording(rec: RecordingFeatures, ref: Reference, k: float = K_ALARM) -> RecordingOutcome:
    """Apply the fixed decision rule to one recording."""
    z = (rec.log_amp - ref.mean) / ref.sd
    alarm = np.any(z > k, axis=1)
    detected = int(alarm.sum()) * 2 > alarm.size  # strict majority of windows
    predicted = NOT_DETECTED
    if detected:
        med = np.median(z[alarm], axis=0)
        predicted = STATES[int(np.argmax(med))]
    z_ctrl = (rec.log_ctrl - ref.ctrl_mean) / ref.ctrl_sd
    z_post = (rec.log_post - ref.post_mean) / ref.post_sd
    return RecordingOutcome(
        rec.entry,
        z,
        z_ctrl,
        z_post,
        rec.db,
        rec.peak_x,
        alarm,
        detected,
        predicted,
        float(np.median(rec.kurt)),
    )


def evaluate(
    entries: Sequence[ManifestEntry],
    raw_dir: str | Path,
    k: float = K_ALARM,
    features: dict[str, RecordingFeatures] | None = None,
) -> CwruEvaluation:
    """Leave-one-load-out evaluation of all ``entries``.

    ``features`` may hold precomputed features (key = file name); missing ones are extracted.
    """
    for e in entries:
        if e.fault_location != "none" and e.fault_location not in TRUTH_STATE:
            raise ValueError(f"{e.file}: unknown fault_location {e.fault_location!r}")
    feats = dict(features or {})
    by_file = {e.file: e for e in entries}
    for name, cached in feats.items():
        if name in by_file and cached.entry != by_file[name]:
            raise ValueError(f"{name}: cached features do not match the manifest entry")
    for e in entries:
        if e.file not in feats:
            feats[e.file] = extract_features(e, raw_dir)
    main = [e for e in entries if not e.split.startswith(R48_PREFIX)]
    extra = [e for e in entries if e.split.startswith(R48_PREFIX)]
    folds = []
    for load in sorted({e.load_hp for e in main}):
        train = [feats[e.file] for e in main if e.fault_location == "none" and e.load_hp != load]
        ref = fit_reference(train)
        held = [feats[e.file] for e in main if e.load_hp == load]
        rob = [feats[e.file] for e in extra if e.load_hp == load]
        folds.append(
            FoldResult(
                load,
                ref,
                tuple(score_recording(r, ref, k) for r in held),
                tuple(score_recording(r, ref, k) for r in rob),
            )
        )
    return CwruEvaluation(tuple(folds), k)


# ------------------------------------------------------------------------------ report


def _detect_rate(outs: Sequence[RecordingOutcome]) -> RateCI:
    return RateCI(sum(o.detected for o in outs), len(outs))


def confusion(outs: Sequence[RecordingOutcome]) -> NDArray[np.int64]:
    """Rows: true state (BPFO, BPFI, BSF); columns: STATES then NOT_DETECTED."""
    cm = np.zeros((len(STATES), len(STATES) + 1), dtype=np.int64)
    for o in outs:
        if o.truth is None:
            continue
        col = len(STATES) if o.predicted == NOT_DETECTED else STATES.index(o.predicted)
        cm[STATES.index(o.truth), col] += 1
    return cm


def _cm_text(cm: NDArray[np.int64]) -> list[str]:
    head = f"{'vrai \\ prédit':<16}" + "".join(f"{c:>13}" for c in (*STATES, NOT_DETECTED))
    lines = [head]
    for i, s in enumerate(STATES):
        lines.append(f"{s:<16}" + "".join(f"{int(v):>13}" for v in cm[i]))
    return lines


@dataclass(frozen=True)
class Specificity:
    """Median (over recordings) of the per-recording median-over-windows z, by line type."""

    n: int
    own: float  # own fault line (NaN for healthy recordings)
    others: float  # the two other fault lines (pooled)
    controls: tuple[float, ...]  # one per control frequency
    share_both_others: RateCI  # both non-own lines above k (median z over windows)
    share_control: tuple[RateCI, ...]  # per control: median z above k
    share_any_control: RateCI


def _control_set(which: str) -> tuple[tuple[float, ...], str]:
    if which == "a_priori":
        return CONTROLS, "z_ctrl"
    if which == "post_hoc":
        return CONTROLS_POSTHOC, "z_post"
    raise ValueError(f"unknown control set {which!r}")


def specificity(
    outs: Sequence[RecordingOutcome], k: float = K_ALARM, which: str = "a_priori"
) -> Specificity:
    """Own / other / control z of faulty recordings (own = true state); healthy: own = NaN.

    ``which``: "a_priori" (CONTROLS, later found to lie on bearing combination lines) or
    "post_hoc" (CONTROLS_POSTHOC, a posteriori, exploratory). For healthy recordings the
    "others" are all three fault lines. Controls are never used by the decision rule.
    """
    mults, attr = _control_set(which)
    own, oth, both = [], [], []
    ctrl = np.empty((len(outs), len(mults)))
    for i, o in enumerate(outs):
        med = np.median(o.z, axis=0)
        ctrl[i] = np.median(getattr(o, attr), axis=0)
        if o.truth is None:
            oth.extend(med)
            continue
        j = STATES.index(o.truth)
        own.append(med[j])
        rest = np.delete(med, j)
        oth.extend(rest)
        both.append(bool(np.all(rest > k)))
    over = ctrl > k
    return Specificity(
        len(outs),
        float(np.median(own)) if own else math.nan,
        float(np.median(oth)),
        tuple(float(np.median(ctrl[:, c])) for c in range(len(mults))),
        RateCI(sum(both), len(both)) if both else RateCI(0, 0),
        tuple(RateCI(int(over[:, c].sum()), len(outs)) for c in range(len(mults))),
        RateCI(int(over.any(axis=1).sum()), len(outs)),
    )


def _spec_lines(
    title: str, outs: Sequence[RecordingOutcome], k: float, which: str = "a_priori"
) -> list[str]:
    sp = specificity(outs, k, which)
    mults, _ = _control_set(which)
    names = ", ".join(f"{m:g}×fr" for m in mults)
    lines = [f"-- {title} ({sp.n} enregistrements)"]
    if not math.isnan(sp.own):
        lines.append(f"  z médian, raie propre : {sp.own:.1f}")
    lines.append(f"  z médian, autres raies de défaut : {sp.others:.1f}")
    lines.append(
        "  z médian, fréquences témoins ("
        + names
        + ") : "
        + ", ".join(f"{c:.1f}" for c in sp.controls)
    )
    if sp.share_both_others.n:
        lines.append(f"  les deux autres raies au-dessus de k : {sp.share_both_others}")
    for m, r in zip(mults, sp.share_control, strict=True):
        lines.append(f"  témoin {m:g}×fr au-dessus de k (z médian des fenêtres) : {r}")
    lines.append(f"  au moins un témoin au-dessus de k : {sp.share_any_control}")
    return lines


def own_line_db(outs: Sequence[RecordingOutcome]) -> tuple[float, float, float, int]:
    """(median, 25th, 75th percentile, n): peak over local floor (dB), per-recording medians.

    Faulty recordings: the own line (one value each); healthy ones: the three fault lines
    (three values each).
    """
    vals = own_line_db_values(outs)
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return float(q50), float(q25), float(q75), len(vals)


def own_line_db_values(outs: Sequence[RecordingOutcome]) -> NDArray[np.float64]:
    vals: list[float] = []
    for o in outs:
        med = np.median(o.db, axis=0)
        if o.truth is None:
            vals.extend(float(v) for v in med)
        else:
            vals.append(float(med[STATES.index(o.truth)]))
    return np.array(vals)


def bsf_peak_multiples(outs: Sequence[RecordingOutcome], location: str = "outer@6") -> list[float]:
    """Median over windows of the BSF-window peak position (x fr) of the given fault class."""
    j = STATES.index("BSF")
    return [float(np.median(o.peak_x[:, j])) for o in outs if o.entry.fault_location == location]


def bearing_groups(outs: Sequence[RecordingOutcome]) -> dict[str, list[RecordingOutcome]]:
    """PROBABLE bearing mapping (the site gives none): fault class x size = one bearing, its
    four loads = repeated measures; all healthy recordings = one bearing."""
    groups: dict[str, list[RecordingOutcome]] = {}
    for o in outs:
        loc = o.entry.fault_location
        key = "sain" if loc == "none" else f"{loc} {o.entry.fault_size_in:.3f} in"
        groups.setdefault(key, []).append(o)
    return groups


def _bearing_lines(outs: Sequence[RecordingOutcome], title: str) -> list[str]:
    lines = [f"-- {title}"]
    for name, group in bearing_groups(outs).items():
        loads = ", ".join(f"{o.entry.load_hp:g}" for o in group)
        if name == "sain":
            flagged = sum(o.detected for o in group)
            verdict = f"{flagged} enregistrement(s) signalé(s) sur {len(group)}"
        else:
            verdict = (
                "détecté" if all(o.detected for o in group) else "NON détecté"
            ) + " (règle : tous détectés)"
        lines.append(
            f"  roulement probable « {name} » : {len(group)} enregistrements (charges {loads} hp), "
            + verdict
        )
    return lines


def format_report(ev: CwruEvaluation) -> str:
    """French text report of the whole evaluation (same numbers as the figures)."""
    out: list[str] = []
    add = out.append
    faulty, healthy, r48 = ev.faulty(), ev.healthy(), ev.r48()
    add("EXPÉRIENCE PHYSIQUE (données CWRU enregistrées par d'autres) : leave-one-load-out")
    add(f"Fenêtres de {WINDOW_S:g} s à {FS_ANALYSIS:g} Hz, voie côté entraînement, passe-bande ")
    add(f"{BAND_HZ[0]:g}–{BAND_HZ[1]:g} Hz, raies BPFO/BPFI/BSF à ±{TOL:.0%}, seuil k = {ev.k:g}.")
    add(
        "Règle fixée à l'avance : alarme de fenêtre si un z > k ; enregistrement « détecté » si une"
    )
    add("majorité stricte de fenêtres alarme ; classe = état de plus grand z médian (en alarme).")
    add(HONESTY_NOTE)
    add("STATUT : résultats sur CES enregistrements, pas des performances générales ; le résultat")
    add("principal à 12 kHz est EXPLORATOIRE : les sains passent par une chaîne 48 kHz décimée,")
    add("les défauts sont natifs à 12 kHz, donc une partie du contraste peut venir de la chaîne.")
    add("LIMITE : les témoins fixés à l'avance (1,63 ; 2,75 ; 6,83 × fr) sont placés sur des raies")
    add("de combinaison du roulement (6,83 = 2 BPFI − 4 fr ; 2,75 ≈ 7 FTF ≈ BPFO − 2 FTF ;")
    add(
        "1,63 voisin de 4 FTF) : ils ne mesurent donc pas un plancher large bande. Avec les témoins"
    )
    add(
        "hors familles choisis a posteriori par la règle ci-dessous, une majorité de défauts dépasse"
    )
    add("encore k, mais ce résultat dépend du choix des témoins. La question « raie spécifique ou")
    add("élévation large » est donc NON TRANCHÉE (analyses a posteriori, exploratoires).")
    add("Les fenêtres d'un même enregistrement sont corrélées : taux par fenêtre = descriptifs")
    add("seulement ; unité d'inférence = l'enregistrement (Clopper-Pearson, IC à 95 %).")
    add("Licence CWRU : non indiquée sur le site.")
    add("")
    add("== Détection au niveau de l'enregistrement (défauts, résultat principal) ==")
    add(f"Global : {_detect_rate(faulty)}")
    groups = (
        ("par classe", lambda o: o.entry.fault_location),
        ("par taille (in)", lambda o: f"{o.entry.fault_size_in:.3f}"),
        ("par charge (hp)", lambda o: f"{o.entry.load_hp:g}"),
    )
    for title, key in groups:
        add(f"-- {title}")
        for g in sorted({key(o) for o in faulty}):
            add(f"  {g:<10} {_detect_rate([o for o in faulty if key(o) == g])}")
    add("-- par classe et taille")
    for loc in TRUTH_STATE:
        for size in sorted({o.entry.fault_size_in for o in faulty if o.entry.fault_size_in}):
            sub = [
                o for o in faulty if o.entry.fault_location == loc and o.entry.fault_size_in == size
            ]
            add(f"  {loc:<8} {size:.3f} in : {_detect_rate(sub)}")
    add("")
    add("== Enregistrements sains testés hors apprentissage ==")
    add(f"Enregistrements sains signalés : {_detect_rate(healthy)}")
    for o in healthy:
        add(
            f"  {o.entry.file:<8} {o.entry.load_hp:g} hp : {int(o.alarm.sum())}/{o.alarm.size} "
            f"fenêtres en alarme, détecté = {'oui' if o.detected else 'non'}"
        )
    events = int(sum(o.alarm.sum() for o in healthy))
    seconds = sum(o.alarm.size for o in healthy) * WINDOW_S
    add(
        f"{events} fenêtre(s) saine(s) en alarme en {seconds:.0f} s d'enregistrements sains "
        "(un roulement sain, probablement). Pas de taux par heure : exposition trop courte et"
    )
    add("fenêtres corrélées.")
    add("")
    add("== Vue secondaire par roulement (correspondance PROBABLE, non donnée par le site) ==")
    add("Le site ne dit pas quel roulement correspond à quel fichier : on suppose classe × taille")
    add("= un roulement, ses 4 charges = mesures répétées ; sains = un roulement. Un roulement est")
    add(
        "« détecté » si tous ses enregistrements le sont. Fenêtres et charges ne sont pas indépendantes."
    )
    groups_b = bearing_groups(ev.outcomes)
    out.extend(_bearing_lines(ev.outcomes, "analyse principale"))
    fb = [g for n, g in groups_b.items() if n != "sain"]
    nb = sum(all(o.detected for o in g) for g in fb)
    add(f"Roulements défectueux détectés : {RateCI(nb, len(fb))}")
    hb = groups_b.get("sain", [])
    if hb:
        add(f"Roulement sain signalé : {RateCI(int(any(o.detected for o in hb)), 1)}")
    if r48:
        out.extend(
            _bearing_lines(
                r48, "jeu 48 kHz (le site ne dit pas s'il partage des roulements avec le 12 kHz)"
            )
        )
        g48 = list(bearing_groups(r48).values())
        add(
            f"Roulements 48 kHz détectés : {RateCI(sum(all(o.detected for o in g) for g in g48), len(g48))}"
        )
    add("")
    add("== Identification de la classe (tous les enregistrements défectueux) ==")
    cm = confusion(faulty)
    correct = int(sum(cm[i, i] for i in range(len(STATES))))
    add(f"Classe correcte / enregistrements défectueux : {RateCI(correct, len(faulty))}")
    det = [o for o in faulty if o.detected]
    ok_det = sum(o.predicted == o.truth for o in det)
    add(f"Classe correcte parmi les détectés : {RateCI(ok_det, len(det))}")
    add("Matrice de confusion groupée :")
    out.extend("  " + ln for ln in _cm_text(cm))
    add("Limite connue : un défaut de bille (BSF) dépend du glissement ; la fenêtre ±2 % n'est pas")
    add("élargie dans l'analyse principale. Le multiple BSF du site (4,7135) vaut 2 fois la")
    add("fréquence de rotation de bille calculée avec la géométrie du site (2,357) : un défaut de")
    add("bille frappe les deux bagues une fois par tour de bille.")
    peaks = bsf_peak_multiples(faulty)
    near = sum(4.77 <= v <= 4.80 for v in peaks)
    edge = sum(v <= 4.66 for v in peaks)
    add(
        "Observation (a posteriori) : défauts de bague extérieure, position du pic dans la fenêtre "
        f"BSF (médiane des fenêtres) : {near}/{len(peaks)} enregistrements à 4,77–4,80 × fr "
        f"(12 FTF = BPFO + 3 FTF = 4,779), {edge}/{len(peaks)} au bord inférieur de la fenêtre "
        "(≤ 4,66 × fr : la raie est hors fenêtre). La coïncidence avec 12 FTF n'est donc confirmée "
        "que pour une minorité ; l'explication des confusions BPFO -> BSF reste une hypothèse."
    )
    add("")
    add(
        "== Spécificité a priori : témoins 1,63 ; 2,75 ; 6,83 × fr (INVALIDÉS : raies de combinaison) =="
    )
    add("Chiffres conservés pour mémoire ; aucune conclusion large bande n'en est tirée.")
    out.extend(_spec_lines("défauts 12 kHz (analyse principale)", faulty, ev.k))
    out.extend(_spec_lines("sains (chaîne 48 kHz décimée)", healthy, ev.k))
    add("")
    add(
        "== A posteriori, EXPLORATOIRE (non confirmatoire) : témoins hors des familles du roulement =="
    )
    add(
        f"Règle fixée après coup par script (cwru_eval.clear_control_multiples) : exclure n·fr (n ≤ 8), "
        f"n·FTF (n ≤ 20), BPFO et BPFI ± j·fr, 2 BPFO et 2 BPFI ± j·fr (j ≤ 4), BSF et BSF/2 ± j·FTF "
        f"(j ≤ 4), chacune à ±2 % plus 2 bins, aux vitesses {RPM_RANGE[0]:g} et {RPM_RANGE[1]:g} tr/min ; "
        "témoins = centres des 3 plus larges intervalles libres entre 1 et 7 × fr."
    )
    out.extend(_spec_lines("défauts 12 kHz", faulty, ev.k, "post_hoc"))
    out.extend(_spec_lines("sains (chaîne 48 kHz décimée)", healthy, ev.k, "post_hoc"))
    if r48:
        out.extend(_spec_lines("défauts 48 kHz même chaîne", r48, ev.k, "post_hoc"))
    add("")
    add(
        "== A posteriori, EXPLORATOIRE (non confirmatoire) : raie propre au-dessus de son plancher local =="
    )
    add(
        "Plancher = médiane du spectre d'enveloppe à ±10 % de la raie, hors de la fenêtre ±2 % ; en dB."
    )
    for title, outs in (
        ("défauts 12 kHz (raie propre)", faulty),
        ("sains (3 raies)", healthy),
        ("défauts 48 kHz (raie propre)", r48),
    ):
        if outs:
            med, q25, q75, n = own_line_db(outs)
            add(f"  {title} : médiane {med:.1f} dB [quartiles {q25:.1f} ; {q75:.1f}], n = {n}")
    if r48:
        add("")
        add("== Contrôle même chaîne : 12 défauts côté entraînement NATIFS à 48 kHz (0,007 in) ==")
        add("Règle gelée, décimation par 4 (même FIR que les sains), même référence saine du pli.")
        add(f"Détection : {_detect_rate(r48)}")
        cm48 = confusion(r48)
        ok48 = int(sum(cm48[i, i] for i in range(len(STATES))))
        add(f"Identification : {RateCI(ok48, len(r48))}")
        out.extend("  " + ln for ln in _cm_text(cm48))
        for o in r48:
            add(
                f"  {o.entry.file:<8} {o.entry.fault_location:<8} {o.entry.load_hp:g} hp : "
                f"{int(o.alarm.sum())}/{o.alarm.size} fenêtres en alarme, prédit {o.predicted}"
            )
        out.extend(
            _spec_lines("défauts 48 kHz même chaîne, témoins a priori (invalidés)", r48, ev.k)
        )
        spp = specificity(r48, ev.k, "post_hoc")
        add(
            "Lecture (exploratoire) : le jeu 48 kHz est détecté avec la même chaîne que les sains, "
            "donc la chaîne seule n'explique pas le contraste ; "
            f"avec les témoins hors familles, {spp.share_any_control.k}/{spp.share_any_control.n} "
            "enregistrements ont au moins un témoin au-dessus de k : la spécificité par raie n'est "
            "ni démontrée ni réfutée."
        )
    add("")
    add("== Par pli (charge retenue en test) ==")
    for fold in ev.folds:
        fo = [o for o in fold.outcomes if o.truth is not None]
        ho = [o for o in fold.outcomes if o.truth is None]
        cmf = confusion(fo)
        add(f"-- pli {fold.load_hp:g} hp (référence : {', '.join(fold.reference.train_files)})")
        add(f"  détection : {_detect_rate(fo)} ; sains signalés : {_detect_rate(ho)}")
        add(f"  identification : {RateCI(int(sum(cmf[i, i] for i in range(3))), len(fo))}")
        out.extend("  " + ln for ln in _cm_text(cmf))
        wa = sum(int(o.alarm.sum()) for o in fo)
        wn = sum(o.alarm.size for o in fo)
        add(f"  (descriptif) fenêtres en alarme, défauts : {wa}/{wn} = {wa / wn:.0%}")
    return "\n".join(out)
