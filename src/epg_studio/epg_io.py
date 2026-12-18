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
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Waveform definitions
# ---------------------------------------------------------------------------

END_CODES = frozenset({12, 99})

# Model classes (DiscoEPG order). Models always predict these seven waveforms.
CLASS_CODES: Tuple[int, ...] = (1, 2, 4, 5, 6, 7, 8)
CLASS_NAMES: Tuple[str, ...] = ("NP", "C", "E1", "E2", "F", "G", "pd")
NUM_CLASSES = len(CLASS_CODES)
CODE_TO_CLASS: Dict[int, int] = {c: i for i, c in enumerate(CLASS_CODES)}
CLASS_TO_CODE: Dict[int, int] = {i: c for i, c in enumerate(CLASS_CODES)}
IGNORE_LABEL = -1
LABEL_CONTINUE = -2       # row is part of the preceding waveform (e.g. pd subphases)

TRAIN_CONTINUE = "continue"
TRAIN_IGNORE = "ignore"


@dataclass
class WaveformDef:
    """A waveform the user can annotate.

    ``train_as`` says how the code is treated when building model labels: one of
    ``CLASS_NAMES``; ``"continue"`` (the row is dropped so the preceding waveform
    carries on, as DiscoEPG does for pd subphases); or ``"ignore"`` (unlabelled)."""
    code: int
    name: str
    desc: str = ""
    color: str = "#BDBDBD"
    key: str = ""             # portable QKeySequence text, e.g. "1" or "F10"
    button: bool = True
    train_as: str = TRAIN_IGNORE

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "WaveformDef":
        return WaveformDef(**{k: v for k, v in d.items() if k in WaveformDef.__dataclass_fields__})


# Colorblind-aware defaults (Paul Tol "muted", lightened for a dark UI); pd
# subphases use violet hues next to pd so they read as part of the same event.
DEFAULT_WAVEFORMS: Tuple[WaveformDef, ...] = (
    WaveformDef(1, "NP", "Non-probing", "#8C96A3", "1", True, "NP"),
    WaveformDef(2, "C", "Pathway", "#88CCEE", "2", True, "C"),
    WaveformDef(3, "E1e", "Extracellular E1", "#7FD1C2", "3", True, TRAIN_IGNORE),
    WaveformDef(4, "E1", "Phloem salivation", "#44AA99", "4", True, "E1"),
    WaveformDef(5, "E2", "Phloem ingestion", "#C9C25B", "5", True, "E2"),
    WaveformDef(6, "F", "Derailed stylet mechanics", "#CC6677", "6", True, "F"),
    WaveformDef(7, "G", "Xylem ingestion", "#B5487F", "7", True, "G"),
    WaveformDef(8, "pd", "Potential drop", "#E0A3D6", "8", True, "pd"),
    WaveformDef(9, "pd-II2", "pd subphase II-2", "#B48BEA", "9", True, TRAIN_CONTINUE),
    WaveformDef(10, "pd-II3", "pd subphase II-3", "#8C77E0", "F10", True, TRAIN_CONTINUE),
    WaveformDef(11, "D", "Psyllid waveform D", "#D9A066", "", False, TRAIN_IGNORE),
    WaveformDef(12, "End", "End of recording", "#D9665B", "F12", True, TRAIN_IGNORE),
)

# Extra colours offered for user-defined waveforms (Tol "light" + "vibrant").
EXTRA_COLORS: Tuple[str, ...] = ("#EE8866", "#EEDD88", "#FFAABB", "#99DDFF", "#BBCC33", "#AAAA00",
                                 "#77AADD", "#EE7733", "#33BBEE", "#EE3377", "#009988", "#DDDDDD")

_REGISTRY: Dict[int, WaveformDef] = {w.code: w for w in DEFAULT_WAVEFORMS}


def waveforms(include_end: bool = True) -> List[WaveformDef]:
    """User-annotatable waveforms, sorted by code."""
    return [_REGISTRY[c] for c in sorted(_REGISTRY) if include_end or c not in END_CODES]


def end_waveform() -> WaveformDef:
    """Return the configured end-of-recording waveform definition (default code 12, F12)."""
    for c in sorted(_REGISTRY):
        if c in END_CODES:
            return _REGISTRY[c]
    return WaveformDef(12, "End", "End of recording", "#D9665B", "F12", True, TRAIN_IGNORE)


def default_end_code() -> int:
    """Default end-of-recording code from the waveform registry (12 unless changed to 99)."""
    return int(end_waveform().code)


def set_waveforms(defs: Sequence[WaveformDef]) -> None:
    global _REGISTRY
    reg: Dict[int, WaveformDef] = {}
    for w in defs:
        c = int(w.code)
        if c in END_CODES and w.train_as != TRAIN_IGNORE:
            w = WaveformDef(**{**asdict(w), "train_as": TRAIN_IGNORE})
        reg[c] = w
    _REGISTRY = reg


def default_waveforms() -> List[WaveformDef]:
    return [WaveformDef(**asdict(w)) for w in DEFAULT_WAVEFORMS]


def get_waveform(code: int) -> Optional[WaveformDef]:
    return _REGISTRY.get(int(code))


def waveform_name(code: int) -> str:
    c = int(code)
    w = _REGISTRY.get(c)
    if w is not None:
        return w.name
    if c in END_CODES:
        return end_waveform().name
    return f"#{c}"


def waveform_color(code: int) -> str:
    c = int(code)
    w = _REGISTRY.get(c)
    if w is not None:
        return w.color
    if c in END_CODES:
        return end_waveform().color
    return "#BDBDBD"


def get_class_colors() -> Tuple[str, ...]:
    return tuple(waveform_color(c) for c in CLASS_CODES)


class_colors = get_class_colors


def label_rule(code: int) -> int:
    """Model label for an annotation code: a class index, ``LABEL_CONTINUE`` or
    ``IGNORE_LABEL``. Codes not in the registry fall back to the standard map."""
    w = _REGISTRY.get(int(code))
    if w is None:
        return CODE_TO_CLASS.get(int(code), IGNORE_LABEL)
    if w.train_as == TRAIN_CONTINUE:
        return LABEL_CONTINUE
    if w.train_as in CLASS_NAMES:
        return CLASS_NAMES.index(w.train_as)
    return IGNORE_LABEL


def label_map() -> Dict[int, str]:
    return {w.code: w.train_as for w in waveforms()}


def name_to_code(name: str) -> int:
    n = name.strip().lower()
    if n in ("t", "end"):
        return 99
    for w in _REGISTRY.values():
        if w.name.lower() == n:
            return w.code
    return {"np": 1, "e1e": 3}.get(n, -1)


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
            code = name_to_code(raw_code)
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


def signal_file_dialog_filter() -> str:
    """Qt file-dialog filter matching any numbered Stylet+ hour file (.D01, .D30, .A01, ...)
    plus numeric text signal files, without hardcoding an upper hour limit."""
    hour_globs = " ".join(f"*.{p}{d}*" for p in ("D", "d", "A", "a") for d in range(10))
    text_globs = " ".join(f"*{ext}" for ext in SIGNAL_EXTS)
    return f"EPG recordings ({hour_globs} {text_globs});;All files (*)"


def is_signal_file(fname: str) -> bool:
    ext = os.path.splitext(fname)[1]
    return bool(_HOUR_EXT.match(ext)) or ext.lower() in SIGNAL_EXTS


_NUM_RE = re.compile(r"^[\s,;]*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?([\s,;]+[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?)*[\s,;]*$")


def looks_like_signal_text(path: str) -> bool:
    """Cheap check that a .txt/.csv/.asc/.dat file holds numeric samples rather
    than, say, a Stylet+ ``*_log.txt`` session log: after up to 10 header lines,
    most lines in the first 8 KB must be numbers."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    if name.endswith("_log") or name.endswith(" log"):
        return False
    try:
        with open(path, "rb") as f:
            raw = f.read(8192)
    except OSError:
        return False
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("latin-1", errors="ignore")
    lines = [ln for ln in text.splitlines()[:-1] if ln.strip()]   # last line may be cut off
    body = lines[10:] if len(lines) > 20 else lines[3:]
    if len(body) < 5:
        return False
    return sum(1 for ln in body if _NUM_RE.match(ln)) >= 0.8 * len(body)


def hour_number(path: str) -> Optional[int]:
    m = _HOUR_EXT.match(os.path.splitext(path)[1])
    return int(m.group(2)) if m else None


def _hour_kind(path: str) -> Optional[str]:
    m = _HOUR_EXT.match(os.path.splitext(path)[1])
    return m.group(1).lower() if m else None


_SMPL_FRQ_RE = re.compile(r"smpl\.frq\s*=\s*([0-9]+(?:[.,][0-9]+)?)", re.IGNORECASE)


def read_recording_fs(paths: Sequence[str] | str) -> float:
    """Detect sampling rate (Hz) from the first recording file header, falling back to 100.0."""
    seq = [paths] if isinstance(paths, str) else list(paths)
    if not seq:
        return 100.0
    p0 = seq[0]
    kind = _hour_kind(p0)
    if kind == "d":
        try:
            with open(p0, "rb") as f:
                head = b"".join(f.readline() for _ in range(3)).decode("latin-1", errors="ignore")
            m = _SMPL_FRQ_RE.search(head)
            if m:
                fs = float(m.group(1).replace(",", "."))
                if 0.1 <= fs <= 100000.0:
                    return fs
        except (OSError, ValueError):
            pass
        return 100.0
    if kind == "a":
        try:
            times: List[float] = []
            with open(p0, "r", encoding="latin-1", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    parts = re.split(r"[;\s]+", s)
                    if parts:
                        times.append(float(parts[0].replace(",", ".")))
                        if len(times) >= 2:
                            break
            if len(times) == 2:
                dt = times[1] - times[0]
                if 1e-4 <= dt <= 1.0:
                    return round(1.0 / dt, 4)
        except (OSError, ValueError):
            pass
        return 100.0
    return 100.0


def hourly_sequence(path: str) -> Tuple[List[str], int]:
    """Return all hourly files belonging to the same recording as ``path`` (sorted
    by hour) and the index of ``path`` in that list."""
    folder = os.path.dirname(path) or "."
    base, ext = os.path.splitext(os.path.basename(path))
    m = _HOUR_EXT.match(ext)
    if not m:
        return [path], 0
    kind = m.group(1).lower()
    pattern = re.compile(r"^" + re.escape(base) + r"\." + kind + r"(\d+)$", re.IGNORECASE)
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
    fs: float = 100.0
    _ana: Optional[AnaFile] = field(default=None, repr=False)

    @property
    def uid(self) -> str:
        """Stable identifier: the recording's path without hour extension."""
        return os.path.normcase(os.path.abspath(os.path.splitext(self.signal_paths[0])[0]))

    def load_signal(self) -> np.ndarray:
        return read_signal_files(self.signal_paths)

    def load_ana(self) -> Optional[AnaFile]:
        if self._ana is None and self.ana_path:
            self._ana = read_ana(self.ana_path)
        return self._ana

    def to_dict(self) -> dict:
        return {"name": self.name, "signals": list(self.signal_paths), "ana": self.ana_path, "fs": float(self.fs)}

    @staticmethod
    def from_dict(d: dict) -> "Recording":
        signals = list(d["signals"])
        fs = float(d["fs"]) if d.get("fs") is not None else read_recording_fs(signals)
        return Recording(d["name"], signals, d.get("ana"), fs=fs)


def match_key(base: str) -> str:
    """Name used to pair signals with annotations. Stylet+ sometimes saves the
    .ANA with a trailing underscore (``rec_.ANA`` for ``rec.D01``), so trailing
    underscores are ignored when an exact match is not available."""
    return re.sub(r"_+$", "", base.strip().lower())


ANA_PARENT_LEVELS = 2   # also look in <ancestor>_ANA up to this many folders above the recording


def _ana_dirs_for(sig_dir: str) -> List[str]:
    """Where annotations for recordings in ``sig_dir`` may live, in order: next to
    them, in a sibling ``<dir>_ANA`` folder (DiscoEPG layout), in an ``ANA``
    subfolder, or in an ``<ancestor>_ANA`` folder one or two levels up (session
    folders nested inside e.g. ``0zt/`` with annotations in ``0zt_ANA/``)."""
    base = os.path.normpath(sig_dir)
    dirs = [sig_dir, base + "_ANA", os.path.join(sig_dir, "ANA"), os.path.join(sig_dir, "_ANA")]
    cur = base
    for _ in range(ANA_PARENT_LEVELS):
        parent = os.path.dirname(cur)
        if not parent or parent == cur or os.path.dirname(parent) == parent:
            break                               # stop at the drive / filesystem root
        cur = parent
        dirs.append(cur + "_ANA")
    seen, out = set(), []
    for d in dirs:
        k = os.path.normcase(os.path.abspath(d))
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def _ana_index(d: str, cache: Dict[str, Tuple[Dict[str, str], Dict[str, str]]]):
    if d not in cache:
        exact: Dict[str, str] = {}
        loose: Dict[str, str] = {}
        try:
            names = os.listdir(d) if os.path.isdir(d) else []
        except OSError:
            names = []
        for fname in sorted(names):
            b, ext = os.path.splitext(fname)
            if ext.lower() != ".ana" or b.lower().endswith("_pred"):
                continue
            full = os.path.join(d, fname)
            exact.setdefault(b.lower(), full)
            loose.setdefault(match_key(b), full)
        cache[d] = (exact, loose)
    return cache[d]


def find_ana(signal_path: str, cache: Optional[dict] = None) -> Optional[str]:
    """Annotation file belonging to a signal file (exact name first, then
    ignoring Stylet+'s trailing underscore)."""
    cache = {} if cache is None else cache
    base = os.path.splitext(os.path.basename(signal_path))[0]
    dirs = _ana_dirs_for(os.path.dirname(signal_path) or ".")
    for d in dirs:
        exact, _ = _ana_index(d, cache)
        if base.lower() in exact:
            return exact[base.lower()]
    for d in dirs:
        _, loose = _ana_index(d, cache)
        if match_key(base) in loose:
            return loose[match_key(base)]
    return None


@dataclass
class DiscoveryReport:
    recordings: List[Recording]
    unmatched_signals: List[str]      # recordings without an annotation
    unmatched_anas: List[str]         # annotations without a recording
    folders_scanned: int


def _signal_dirs(folders: Sequence[str], recursive: bool) -> List[str]:
    out: List[str] = []
    for root in folders:
        if not root or not os.path.isdir(root):
            continue
        if recursive:
            for d, subdirs, _ in os.walk(root):
                subdirs[:] = sorted(x for x in subdirs if not x.startswith("."))
                out.append(d)
        else:
            out.append(root)
            try:
                out.extend(os.path.join(root, x) for x in sorted(os.listdir(root))
                           if os.path.isdir(os.path.join(root, x)))
            except OSError:
                pass
    seen, uniq = set(), []
    for d in out:
        k = os.path.normcase(os.path.abspath(d))
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    return uniq


def scan_recordings(folders, recursive: bool = True, require_ana: bool = True) -> DiscoveryReport:
    """Find recordings under one or more folders (and, if ``recursive``, all of
    their subfolders) and pair each with its .ANA file.

    Hourly files ``name.D01 ... name.D0n`` form one recording. Annotations are
    looked for next to the signals, in a sibling ``<folder>_ANA`` folder, or in an
    ``ANA`` subfolder, by exact name and then ignoring trailing underscores.
    Files named ``*_pred.ANA`` are predictions and are never used as labels."""
    if isinstance(folders, str):
        folders = [folders]
    dirs = _signal_dirs(folders, recursive)
    cache: dict = {}
    groups: Dict[Tuple[str, str], List[str]] = {}
    display: Dict[Tuple[str, str], str] = {}
    for d in dirs:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for fname in names:
            if not is_signal_file(fname) or not os.path.isfile(os.path.join(d, fname)):
                continue
            if hour_number(fname) is None and not looks_like_signal_text(os.path.join(d, fname)):
                continue        # logs, notes and other non-signal text files
            base = os.path.splitext(fname)[0]
            key = (os.path.normcase(os.path.abspath(d)), base.lower())
            groups.setdefault(key, []).append(os.path.join(d, fname))
            display.setdefault(key, base)

    recs: List[Recording] = []
    unmatched: List[str] = []
    used: set = set()
    for key in sorted(groups):
        paths = groups[key]
        d_hourly = sorted((p for p in paths if _hour_kind(p) == "d"), key=lambda p: (hour_number(p), p))
        a_hourly = sorted((p for p in paths if _hour_kind(p) == "a"), key=lambda p: (hour_number(p), p))
        chosen = d_hourly or a_hourly or sorted(paths)[:1]
        ana = find_ana(chosen[0], cache)
        if ana:
            used.add(os.path.normcase(os.path.abspath(ana)))
        elif require_ana:
            unmatched.append(chosen[0])
            continue
        recs.append(Recording(name=display[key], signal_paths=chosen, ana_path=ana, fs=read_recording_fs(chosen)))

    # disambiguate duplicate names from different folders
    counts: Dict[str, int] = {}
    for r in recs:
        counts[r.name.lower()] = counts.get(r.name.lower(), 0) + 1
    roots = [(os.path.abspath(f), os.path.normcase(os.path.abspath(f))) for f in folders if f and os.path.isdir(f)]
    for r in recs:
        if counts[r.name.lower()] > 1:
            d = os.path.abspath(os.path.dirname(r.signal_paths[0]))
            d_norm = os.path.normcase(d)
            rel = None
            for rt_raw, rt_norm in roots:
                try:
                    if os.path.commonpath([d_norm, rt_norm]) == rt_norm:
                        rel = os.path.relpath(d, rt_raw)
                        break
                except ValueError:
                    continue
            if rel is None:
                rel = os.path.basename(d)
            rel = rel.replace("\\", "/")
            r.name = f"{rel}/{r.name}" if rel not in (".", "") else r.name

    for d in dirs:                      # also report .ANA files sitting in folders without signals
        _ana_index(d, cache)
    all_anas = set()
    for (exact, _) in cache.values():
        all_anas.update(os.path.normcase(os.path.abspath(p)) for p in exact.values())
    unmatched_anas = sorted(p for p in all_anas if p not in used)
    return DiscoveryReport(recs, unmatched, unmatched_anas, len(dirs))


def discover_recordings(folders, require_ana: bool = True, recursive: bool = False) -> List[Recording]:
    """Recordings in ``folders`` (a path or list of paths). See ``scan_recordings``."""
    return scan_recordings(folders, recursive=recursive, require_ana=require_ana).recordings


# ---------------------------------------------------------------------------
# Dense label conversions
# ---------------------------------------------------------------------------

def points_to_dense(points: Sequence[AnnotationPoint], n_samples: int, fs: float = 100.0,
                    t0: float = 0.0) -> np.ndarray:
    """Per-sample class labels (DiscoEPG order) using the waveform registry's
    training labels. Rows marked "continue" (pd subphases by default) are dropped
    so the preceding waveform carries on, as in DiscoEPG. Samples before the first
    row, after an end marker, or under ignored codes (e.g. E1e) are ``IGNORE_LABEL``."""
    dense = np.full(n_samples, IGNORE_LABEL, dtype=np.int64)
    pts = [p for p in sorted(points, key=lambda q: q.time_sec)
           if p.is_end or label_rule(p.code) != LABEL_CONTINUE]
    for i, p in enumerate(pts):
        if p.is_end:            # unlabelled until the next row (if any)
            continue
        s = int(round((p.time_sec - t0) * fs))
        e_t = pts[i + 1].time_sec if i + 1 < len(pts) else t0 + n_samples / fs
        e = int(round((e_t - t0) * fs))
        s, e = max(0, s), min(n_samples, e)
        if e > s:
            dense[s:e] = label_rule(p.code)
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


def dense_to_points(dense: np.ndarray, voltage: Optional[np.ndarray] = None, fs: float = 100.0,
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
    ``points`` sorted by time. Codes whose training label is "continue" (pd
    subphases by default) count as part of the preceding waveform, and custom
    codes mapped to a model class are checked as that class."""
    pts = sorted(points, key=lambda p: p.time_sec)
    out: List[RuleViolation] = []
    if not pts:
        return out

    def rule_code(code: int) -> Optional[int]:
        if code in END_CODES:
            return code
        r = label_rule(code)
        if r == LABEL_CONTINUE:
            return None                       # part of the preceding waveform
        if r >= 0:
            return CLASS_TO_CODE[r]           # e.g. custom pathway A/B -> C
        return code                           # ignored codes keep their own identity (E1e)

    main = [(i, rc) for i, p in enumerate(pts) if (rc := rule_code(p.code)) is not None]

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
