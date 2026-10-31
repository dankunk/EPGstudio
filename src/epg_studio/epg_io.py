"""
Stylet+ EPG file I/O, waveform definitions, and annotation helpers.

Conventions (matching Stylet+ and the DiscoEPG reference implementation):

* Raw recordings are split into hourly files ``name.D01 ... name.D08`` (binary) or
  ``name.A01 ...`` (ASCII). Binary files start with three text header lines followed
  by little-endian float32 samples.
* ``.ANA`` files are tab separated rows of ``code  time_sec  [voltage]``. Code 3 is
  E1e (extracellular E1), codes 9/10 are pd subphases (II-2, II-3), 11 is D, and
  12 or 99 marks the end of the recording.
* Model class order follows DiscoEPG: NP, C, E1, E2, F, G, pd.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Waveform definitions
# ---------------------------------------------------------------------------

# Colorblind-safe palette (variant of Paul Tol "muted", lightened for a dark UI).
WAVEFORM_SPECS: Dict[int, Dict[str, str]] = {
    1: {"name": "NP", "desc": "Non-probing", "color": "#8C96A3"},
    2: {"name": "C", "desc": "Pathway", "color": "#88CCEE"},
    3: {"name": "E1e", "desc": "Extracellular E1", "color": "#7FD1C2"},
    4: {"name": "E1", "desc": "Phloem salivation", "color": "#44AA99"},
    5: {"name": "E2", "desc": "Phloem ingestion", "color": "#C9C25B"},
    6: {"name": "F", "desc": "Derailed stylet mechanics", "color": "#CC6677"},
    7: {"name": "G", "desc": "Xylem ingestion", "color": "#B5487F"},
    8: {"name": "pd", "desc": "Potential drop", "color": "#E0A3D6"},
    9: {"name": "pd-II2", "desc": "pd subphase II-2", "color": "#C98FC0"},
    10: {"name": "pd-II3", "desc": "pd subphase II-3", "color": "#B57DAC"},
    11: {"name": "D", "desc": "Waveform D", "color": "#D9A066"},
    12: {"name": "End", "desc": "End of recording", "color": "#FFFFFF"},
    99: {"name": "End", "desc": "End of recording", "color": "#FFFFFF"},
}

END_CODES = frozenset({12, 99})
SUBPHASE_CODES = frozenset({9, 10, 11})   # dropped before labelling (as in DiscoEPG)
# Codes offered as annotation shortcuts (key == Stylet+ code).
ANNOTATION_CODES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)

# Model classes (DiscoEPG order).
CLASS_CODES: Tuple[int, ...] = (1, 2, 4, 5, 6, 7, 8)
CLASS_NAMES: Tuple[str, ...] = ("NP", "C", "E1", "E2", "F", "G", "pd")
NUM_CLASSES = len(CLASS_CODES)
CODE_TO_CLASS: Dict[int, int] = {c: i for i, c in enumerate(CLASS_CODES)}
CLASS_TO_CODE: Dict[int, int] = {i: c for i, c in enumerate(CLASS_CODES)}
CLASS_COLORS: Tuple[str, ...] = tuple(WAVEFORM_SPECS[c]["color"] for c in CLASS_CODES)
IGNORE_LABEL = -1

NAME_TO_CODE: Dict[str, int] = {v["name"].lower(): k for k, v in WAVEFORM_SPECS.items() if k != 99}
NAME_TO_CODE.update({"np": 1, "e1e": 3, "t": 99, "end": 99})


def waveform_name(code: int) -> str:
    spec = WAVEFORM_SPECS.get(int(code))
    return spec["name"] if spec else f"#{code}"


def waveform_color(code: int) -> str:
    spec = WAVEFORM_SPECS.get(int(code))
    return spec["color"] if spec else "#BDBDBD"


# Allowed transitions between model classes, derived from the DiscoEPG
# annotation guidelines (NP->C; E2 only after E1; pd, F and G only after C and
# followed by C or NP; E1 followed by E2, C or NP).  Rows = from, cols = to.
#                     NP C  E1 E2 F  G  pd
GRAMMAR = np.array([
    [1, 1, 0, 0, 0, 0, 0],  # NP
    [1, 1, 1, 0, 1, 1, 1],  # C
    [1, 1, 1, 1, 0, 0, 0],  # E1
    [1, 1, 1, 1, 0, 0, 0],  # E2
    [1, 1, 0, 0, 1, 0, 0],  # F
    [1, 1, 0, 0, 0, 1, 0],  # G
    [1, 1, 0, 0, 0, 0, 1],  # pd
], dtype=bool)


# ---------------------------------------------------------------------------
# Annotation points
# ---------------------------------------------------------------------------

@dataclass
class AnnotationPoint:
    """A single transition row of a Stylet+ .ANA file."""
    code: int
    time_sec: float
    voltage: float = 0.0

    @property
    def label(self) -> str:
        return waveform_name(self.code)

    @property
    def is_end(self) -> bool:
        return self.code in END_CODES

    def copy(self) -> "AnnotationPoint":
        return AnnotationPoint(self.code, self.time_sec, self.voltage)


@dataclass
class AnaFile:
    points: List[AnnotationPoint]
    encoding: str = "utf-8"
    end_code: int = 12


def _decode_text(raw: bytes) -> Tuple[str, str]:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore"), "utf-16"
    if b"\x00" in raw[:200]:
        return raw.decode("utf-16-le", errors="ignore"), "utf-16-le"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="ignore"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def read_ana(path: str) -> AnaFile:
    """Parse a Stylet+ .ANA file.

    Rows are kept as written (including E1e, subphase and end codes) except that
    rows repeating an earlier timestamp are dropped, as DiscoEPG does.
    """
    with open(path, "rb") as f:
        text, encoding = _decode_text(f.read())
    text = text.replace("\x00", "").replace("﻿", "")

    points: List[AnnotationPoint] = []
    seen_times = set()
    end_code = 12
    for line in text.splitlines():
        parts = line.replace(";", "\t").split()
        if len(parts) < 2:
            continue
        raw_code, raw_time = parts[0], parts[1]
        try:
            code = int(float(raw_code.replace(",", ".")))
        except ValueError:
            code = NAME_TO_CODE.get(raw_code.lower(), -1)
            if code < 0:
                continue
        try:
            t = float(raw_time.replace(",", "."))
        except ValueError:
            continue
        volt = 0.0
        if len(parts) >= 3:
            try:
                volt = float(parts[2].replace(",", "."))
            except ValueError:
                volt = 0.0
        key = round(t, 4)
        if key in seen_times:
            continue
        seen_times.add(key)
        if code in END_CODES:
            end_code = code
        points.append(AnnotationPoint(code, t, volt))

    points.sort(key=lambda p: p.time_sec)
    # Anything after the first end marker is ignored.
    for i, p in enumerate(points):
        if p.is_end:
            points = points[: i + 1]
            break
    return AnaFile(points=points, encoding=encoding, end_code=end_code)


def write_ana(path: str, points: Sequence[AnnotationPoint], end_time_sec: float,
              encoding: str = "utf-8", end_code: int = 12) -> None:
    """Write a Stylet+ .ANA file. Consecutive duplicate codes are merged and a
    single end marker is written at ``end_time_sec``."""
    body = merge_consecutive([p for p in points if not p.is_end])
    enc = "utf-16" if encoding.startswith("utf-16") else encoding
    with open(path, "w", encoding=enc, newline="\r\n") as f:
        for p in body:
            f.write(f"{p.code}\t{p.time_sec:.2f}\t{p.voltage:.2f}\n")
        f.write(f"{end_code}\t{end_time_sec:.2f}\t0\n")


def merge_consecutive(points: Sequence[AnnotationPoint]) -> List[AnnotationPoint]:
    """Sort by time and drop rows that repeat the previous code."""
    out: List[AnnotationPoint] = []
    for p in sorted(points, key=lambda q: q.time_sec):
        if out and out[-1].code == p.code:
            continue
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Raw signal files
# ---------------------------------------------------------------------------

_HOUR_EXT = re.compile(r"^\.([DdAa])(\d+)$")
SIGNAL_EXTS = (".csv", ".txt", ".asc", ".dat")


def is_signal_file(fname: str) -> bool:
    ext = os.path.splitext(fname)[1]
    return bool(_HOUR_EXT.match(ext)) or ext.lower() in SIGNAL_EXTS


def hour_number(path: str) -> Optional[int]:
    m = _HOUR_EXT.match(os.path.splitext(path)[1])
    return int(m.group(2)) if m else None


def hourly_sequence(path: str) -> Tuple[List[str], int]:
    """Return all hourly files belonging to the same recording as ``path`` (sorted
    by hour) and the index of ``path`` in that list."""
    folder = os.path.dirname(path) or "."
    base, ext = os.path.splitext(os.path.basename(path))
    m = _HOUR_EXT.match(ext)
    if not m:
        return [path], 0
    kind = m.group(1).lower()
    pattern = re.compile(r"^" + re.escape(base) + r"\.[" + kind + kind.upper() + r"](\d+)$")
    found: List[Tuple[int, str]] = []
    try:
        for fname in os.listdir(folder):
            pm = pattern.match(fname)
            if pm:
                found.append((int(pm.group(1)), os.path.join(folder, fname)))
    except OSError:
        pass
    if not found:
        return [path], 0
    found.sort()
    paths = [p for _, p in found]
    target = os.path.normcase(os.path.abspath(path))
    idx = next((i for i, p in enumerate(paths) if os.path.normcase(os.path.abspath(p)) == target), 0)
    return paths, idx


def read_binary_d0x(path: str) -> np.ndarray:
    """Stylet+ binary hour file: three header lines, then float32 samples."""
    with open(path, "rb") as f:
        f.readline(); f.readline(); f.readline()
        data = np.fromfile(f, dtype="<f4")
    return data


def read_ascii_a0x(path: str) -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(path, delimiter=";", header=None, low_memory=False, engine="c")
    col = df.iloc[:, 1] if df.shape[1] > 1 else df.iloc[:, 0]
    vals = pd.to_numeric(col.astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return vals.dropna().to_numpy(dtype=np.float32)


def read_text_signal(path: str) -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(path, sep=None, engine="python", header=None, comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    col = df.iloc[:, 1] if df.shape[1] >= 2 else df.iloc[:, 0]
    return col.to_numpy(dtype=np.float32)


def read_signal_file(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1]
    m = _HOUR_EXT.match(ext)
    if m:
        data = read_binary_d0x(path) if m.group(1).lower() == "d" else read_ascii_a0x(path)
    elif ext.lower() in SIGNAL_EXTS:
        data = read_text_signal(path)
    else:
        raise ValueError(f"Unsupported EPG file type: {ext}")
    return sanitize(data)


def sanitize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    bad = ~np.isfinite(v) | (np.abs(v) > 1e5)
    if bad.any():
        v = v.copy()
        v[bad] = 0.0
    return v


def read_signal_files(paths: Sequence[str]) -> np.ndarray:
    chunks = [read_signal_file(p) for p in paths]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Recordings (signal + annotation pairs)
# ---------------------------------------------------------------------------

@dataclass
class Recording:
    name: str
    signal_paths: List[str]
    ana_path: Optional[str] = None
    _ana: Optional[AnaFile] = field(default=None, repr=False)

    def load_signal(self) -> np.ndarray:
        return read_signal_files(self.signal_paths)

    def load_ana(self) -> Optional[AnaFile]:
        if self._ana is None and self.ana_path:
            self._ana = read_ana(self.ana_path)
        return self._ana


def discover_recordings(folder: str, require_ana: bool = True) -> List[Recording]:
    """Find recordings in ``folder``.

    Supports both layouts used in practice:
      * signal and ``.ANA`` files side by side, and
      * the DiscoEPG layout, where annotations live in a sibling ``<folder>_ANA``
        directory (or ``folder`` contains ``<set>`` and ``<set>_ANA`` subfolders).
    Files named ``*_pred.ANA`` are predictions and are never used as labels.
    """
    if not folder or not os.path.isdir(folder):
        return []

    sig_dirs = [folder]
    ana_dirs = [folder]
    sibling = folder.rstrip("/\\") + "_ANA"
    if os.path.isdir(sibling):
        ana_dirs.append(sibling)
    try:
        for sub in sorted(os.listdir(folder)):
            full = os.path.join(folder, sub)
            if os.path.isdir(full):
                (ana_dirs if sub.upper().endswith("_ANA") else sig_dirs).append(full)
    except OSError:
        return []

    signals: Dict[str, List[str]] = {}
    display: Dict[str, str] = {}
    for d in sig_dirs:
        for fname in os.listdir(d):
            if not is_signal_file(fname):
                continue
            base = os.path.splitext(fname)[0]
            key = base.lower()
            signals.setdefault(key, []).append(os.path.join(d, fname))
            display.setdefault(key, base)

    anas: Dict[str, str] = {}
    for d in ana_dirs:
        for fname in os.listdir(d):
            base, ext = os.path.splitext(fname)
            if ext.lower() != ".ana" or base.lower().endswith("_pred"):
                continue
            anas.setdefault(base.lower(), os.path.join(d, fname))

    recs: List[Recording] = []
    for key in sorted(signals):
        paths = signals[key]
        hourly = sorted((p for p in paths if hour_number(p) is not None), key=lambda p: (hour_number(p), p))
        chosen = hourly if hourly else sorted(paths)[:1]
        ana = anas.get(key)
        if require_ana and not ana:
            continue
        recs.append(Recording(name=display[key], signal_paths=chosen, ana_path=ana))
    return recs


# ---------------------------------------------------------------------------
# Dense label conversions
# ---------------------------------------------------------------------------

def points_to_dense(points: Sequence[AnnotationPoint], n_samples: int, fs: int = 100,
                    t0: float = 0.0) -> np.ndarray:
    """Per-sample class labels (DiscoEPG order). Samples before the first row,
    after the end marker, or under codes without a model class (e.g. E1e) are
    ``IGNORE_LABEL``. Subphase rows (codes 9-11) are dropped so the preceding
    waveform continues, as in DiscoEPG."""
    dense = np.full(n_samples, IGNORE_LABEL, dtype=np.int64)
    pts = [p for p in sorted(points, key=lambda q: q.time_sec) if p.code not in SUBPHASE_CODES]
    for i, p in enumerate(pts):
        if p.is_end:
            break
        s = int(round((p.time_sec - t0) * fs))
        e_t = pts[i + 1].time_sec if i + 1 < len(pts) else t0 + n_samples / fs
        e = int(round((e_t - t0) * fs))
        s, e = max(0, s), min(n_samples, e)
        if e > s:
            dense[s:e] = CODE_TO_CLASS.get(p.code, IGNORE_LABEL)
    return dense


def runs(dense: np.ndarray) -> List[Tuple[int, int, int]]:
    """Contiguous runs ``(label, start, end)``."""
    n = len(dense)
    if n == 0:
        return []
    change = np.flatnonzero(np.diff(dense)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    return [(int(dense[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def dense_to_points(dense: np.ndarray, voltage: Optional[np.ndarray] = None, fs: int = 100,
                    t0: float = 0.0, end_code: int = 12) -> List[AnnotationPoint]:
    """Convert per-sample class labels back to .ANA transition rows."""
    pts: List[AnnotationPoint] = []
    for lab, s, _ in runs(dense):
        if lab < 0:
            continue
        code = CLASS_TO_CODE.get(lab, 1)
        if pts and pts[-1].code == code:
            continue
        v = float(voltage[min(len(voltage) - 1, s)]) if voltage is not None and len(voltage) else 0.0
        pts.append(AnnotationPoint(code, round(t0 + s / fs, 2), v))
    pts.append(AnnotationPoint(end_code, round(t0 + len(dense) / fs, 2), 0.0))
    return pts


# ---------------------------------------------------------------------------
# Annotation rule checks (DiscoEPG guidelines)
# ---------------------------------------------------------------------------

GUIDELINES: Tuple[str, ...] = (
    "Recording starts with NP",
    "NP is followed by C (or the end)",
    "E2 is preceded by E1",
    "pd is preceded by C and followed by C or NP",
    "F is preceded by C and followed by C or NP",
    "G is preceded by C and followed by C or NP",
    "E1 is followed by E1e, E2, C or NP",
    "Recording ends with an end marker (12 or 99)",
)


@dataclass
class RuleViolation:
    row: int
    rule: int
    message: str


def check_rules(points: Sequence[AnnotationPoint]) -> List[RuleViolation]:
    """Check an annotation against the DiscoEPG guidelines. Row indices refer to
    ``points`` sorted by time. pd subphase rows (9, 10) count as part of pd."""
    pts = sorted(points, key=lambda p: p.time_sec)
    out: List[RuleViolation] = []
    if not pts:
        return out

    main = [(i, p.code) for i, p in enumerate(pts) if p.code not in (9, 10)]

    def nxt(k: int) -> Optional[int]:
        return main[k + 1][1] if k + 1 < len(main) else None

    def prv(k: int) -> Optional[int]:
        return main[k - 1][1] if k > 0 else None

    if main and main[0][1] != 1:
        out.append(RuleViolation(main[0][0], 0, f"Starts with {waveform_name(main[0][1])}, not NP"))
    for k, (row, code) in enumerate(main):
        n, p = nxt(k), prv(k)
        if code == 1 and n is not None and n not in (2, *END_CODES):
            out.append(RuleViolation(row, 1, f"NP followed by {waveform_name(n)}"))
        elif code == 5 and p not in (4, 5):
            out.append(RuleViolation(row, 2, f"E2 preceded by {waveform_name(p) if p else 'nothing'}"))
        elif code in (8, 6, 7):
            rule = {8: 3, 6: 4, 7: 5}[code]
            name = waveform_name(code)
            if p != 2:
                out.append(RuleViolation(row, rule, f"{name} preceded by {waveform_name(p) if p else 'nothing'}"))
            if n is not None and n not in (1, 2, *END_CODES):
                out.append(RuleViolation(row, rule, f"{name} followed by {waveform_name(n)}"))
        elif code == 4 and n is not None and n not in (3, 5, 2, 1, *END_CODES):
            out.append(RuleViolation(row, 6, f"E1 followed by {waveform_name(n)}"))
    if not pts[-1].is_end:
        out.append(RuleViolation(len(pts) - 1, 7, "No end marker"))
    return out
