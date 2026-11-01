#!/usr/bin/env python3
"""
epg_inventory.py - read-only inventory of Stylet+ EPG datasets.

Scans one or more folders (recursively) and writes a report describing every
recording (.D0x / .A0x), every annotation (.ANA), how they pair up, what is
missing, what looks misnamed or misplaced, and which files are duplicated across
dataset copies.

    python epg_inventory.py  PATH [PATH ...]  [-o OUTPUT_DIR]

Nothing inside the scanned folders is modified, moved or created. All output
goes to OUTPUT_DIR (default: ./epg_inventory_<date>_<time>) plus a .zip of it.

Requires Python 3.8+. numpy is optional (enables quick signal-quality checks).
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

try:
    import numpy as np
except ImportError:  # signal statistics are skipped without numpy
    np = None

VERSION = "1.0"
FS = 100
HOUR_SAMPLES = 3600 * FS
END_CODES = {12, 99}
CODE_NAMES = {1: "NP", 2: "C", 3: "E1e", 4: "E1", 5: "E2", 6: "F", 7: "G", 8: "pd", 9: "pd-II2", 10: "pd-II3",
              11: "D", 12: "End", 99: "End"}
HOUR_RE = re.compile(r"^\.([DdAa])(\d{1,3})$")
TEXT_SIGNAL_EXT = {".csv", ".txt", ".asc", ".dat"}
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "$RECYCLE.BIN", "System Volume Information"}
JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}


# --------------------------------------------------------------------------- utilities

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return str(n)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def classify(fname: str) -> str:
    low = fname.lower()
    base, ext = os.path.splitext(fname)
    if low in JUNK_NAMES or low.startswith("._") or low.startswith("~$"):
        return "junk"
    if HOUR_RE.match(ext):
        return "signal_binary" if ext[1].lower() == "d" else "signal_ascii"
    if ext.lower() == ".ana":
        return "pred_annotation" if base.lower().endswith("_pred") else "annotation"
    if ext.lower() in TEXT_SIGNAL_EXT:
        return "text_maybe_signal"
    if ext.lower() in (".zip", ".7z", ".rar", ".tar", ".gz"):
        return "archive"
    if ext.lower() in (".xlsx", ".xls", ".csv"):
        return "spreadsheet"
    return "other"


def normalize_name(stem: str) -> str:
    """Aggressive name normalisation for fuzzy pairing of recordings and annotations."""
    s = stem.strip().lower()
    for _ in range(3):  # strip stacked extensions like name.D01.ANA or name.ana.ana
        s = re.sub(r"\.(ana|d\d{1,3}|a\d{1,3}|txt|csv)$", "", s)
    s = re.sub(r"\s*\(\d+\)$", "", s)                    # "name (1)"
    s = re.sub(r"^(copy of |copy_of_)", "", s)
    s = re.sub(r"([ _-]copy(\d*)?)$", "", s)
    s = re.sub(r"[ _.-]*(ana|anal|analysis|pred|edited|final|corrected|new)$", "", s)
    s = re.sub(r"[\s_.\-]+", "_", s).strip("_")
    s = re.sub(r"(?<![0-9])0+(?=\d)", "", s)             # ch03 -> ch3, 007 -> 7
    return s


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


# --------------------------------------------------------------------------- signals

def read_binary_header(path: str):
    """Stylet+ binary hour file: three text header lines, then float32 samples."""
    with open(path, "rb") as f:
        lines = [f.readline() for _ in range(3)]
        data_offset = f.tell()
    size = os.path.getsize(path)
    header = [ln.decode("latin-1", errors="replace").strip()[:200] for ln in lines]
    payload = size - data_offset
    return header, data_offset, payload // 4, payload % 4


def signal_stats(path: str, offset: int):
    if np is None:
        return {}
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            v = np.fromfile(f, dtype="<f4")
    except (OSError, ValueError):
        return {"read_error": True}
    n = len(v)
    if n == 0:
        return {"n": 0}
    finite = np.isfinite(v)
    vf = v[finite] if not finite.all() else v
    out = {"n": int(n), "nan_or_inf": int(n - finite.sum())}
    if len(vf) == 0:
        return out
    out.update(min=float(vf.min()), max=float(vf.max()), mean=float(vf.mean()), std=float(vf.std()))
    d = np.abs(np.diff(vf)) if len(vf) > 1 else np.zeros(1)
    out["flat_frac"] = float((d < 1e-6).mean())
    rng = out["max"] - out["min"]
    if rng > 0:
        out["at_rail_frac"] = float(((vf >= out["max"] - 1e-6 * max(1, abs(out["max"]))) |
                                     (vf <= out["min"] + 1e-6 * max(1, abs(out["min"])))).mean())
    w = 10 * FS  # 10 s windows
    k = len(vf) // w
    if k:
        sd = vf[: k * w].reshape(k, w).std(axis=1)
        out["dead_10s_windows_frac"] = float((sd < 1e-4).mean())
    return out


class SignalCache:
    """Loads whole recordings (hour files concatenated) on demand, keeping a few in memory."""

    def __init__(self, keep: int = 6):
        self.keep, self.data, self.order = keep, {}, []

    def get(self, rec):
        if np is None:
            return None
        rid = rec["id"]
        if rid not in self.data:
            parts = []
            for name in rec["files"]:
                path = os.path.join(rec["dir"], name)
                try:
                    if HOUR_RE.match(os.path.splitext(name)[1]).group(1).lower() == "d":
                        _, off, _, _ = read_binary_header(path)
                        with open(path, "rb") as f:
                            f.seek(off)
                            parts.append(np.fromfile(f, dtype="<f4"))
                    else:
                        vals = []
                        with open(path, "r", errors="replace") as f:
                            for line in f:
                                bits = line.replace(",", ".").split(";")
                                try:
                                    vals.append(float(bits[1] if len(bits) > 1 else bits[0]))
                                except (ValueError, IndexError):
                                    pass
                        parts.append(np.asarray(vals, dtype=np.float32))
                except (OSError, AttributeError):
                    return None
            self.data[rid] = np.concatenate(parts) if parts else np.zeros(0, np.float32)
            self.order.append(rid)
            while len(self.order) > self.keep:
                self.data.pop(self.order.pop(0), None)
        return self.data[rid]


def voltage_fingerprint(rows, sig, t_offset: float = 0.0):
    """Agreement between the voltages written in an .ANA (3rd column, Stylet+ records
    the signal level at each transition) and the recording's signal at those times.
    Returns (pearson_r, n_rows_used) or (None, n)."""
    if np is None or sig is None or len(sig) == 0:
        return None, 0
    pts = [(t, v) for c, t, v in rows if v != 0.0 and c not in END_CODES]
    idx = np.array([int(round((t - t_offset) * FS)) for t, _ in pts], dtype=np.int64)
    ok = (idx >= 5) & (idx < len(sig) - 5)
    if ok.sum() < 5:
        return None, int(ok.sum())
    idx = idx[ok]
    ana_v = np.array([v for (t, v), k in zip(pts, ok) if k], dtype=np.float64)
    win = np.stack([sig[idx + d] for d in range(-5, 6)], axis=1).astype(np.float64)
    sig_v = np.median(win, axis=1)
    if ana_v.std() < 1e-9 or sig_v.std() < 1e-9:
        return None, int(len(idx))
    return float(np.corrcoef(ana_v, sig_v)[0, 1]), int(len(idx))


# --------------------------------------------------------------------------- annotations

def decode_text(raw: bytes):
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace"), "utf-16"
    if b"\x00" in raw[:200]:
        return raw.decode("utf-16-le", errors="replace"), "utf-16-le"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def parse_ana(path: str):
    info = {"encoding": "", "rows": 0, "bad_lines": 0, "codes": {}, "first_time": None, "last_time": None,
            "end_marker": None, "end_time": None, "duplicate_times": 0, "non_monotonic": 0, "unknown_codes": [],
            "rule_issues": [], "parse_error": ""}
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        info["parse_error"] = str(exc)
        return info, []
    text, enc = decode_text(raw)
    info["encoding"] = enc
    text = text.replace("\x00", "").replace("﻿", "")
    rows = []
    for line in text.splitlines():
        parts = line.replace(";", "\t").split()
        if not parts:
            continue
        if len(parts) < 2:
            info["bad_lines"] += 1
            continue
        try:
            code = int(float(parts[0].replace(",", ".")))
            t = float(parts[1].replace(",", "."))
        except ValueError:
            info["bad_lines"] += 1
            continue
        try:
            v = float(parts[2].replace(",", ".")) if len(parts) > 2 else 0.0
        except ValueError:
            v = 0.0
        rows.append((code, t, v))
    info["rows"] = len(rows)
    if not rows:
        info["parse_error"] = info["parse_error"] or "no readable rows"
        return info, rows
    info["codes"] = {str(k): v for k, v in sorted(Counter(r[0] for r in rows).items())}
    info["first_time"], info["last_time"] = rows[0][1], max(r[1] for r in rows)
    times = [r[1] for r in rows]
    info["duplicate_times"] = len(times) - len(set(times))
    info["non_monotonic"] = sum(1 for a, b in zip(times, times[1:]) if b < a)
    info["unknown_codes"] = sorted({r[0] for r in rows if r[0] not in CODE_NAMES})
    ends = [(r[0], r[1]) for r in rows if r[0] in END_CODES]
    if ends:
        info["end_marker"], info["end_time"] = ends[-1]

    # DiscoEPG annotation guidelines (pd subphases 9/10 count as part of pd)
    seq = [(i, r[0]) for i, r in enumerate(rows) if r[0] not in (9, 10)]
    issues = []
    if seq and seq[0][1] != 1:
        issues.append(f"starts with {CODE_NAMES.get(seq[0][1], seq[0][1])}, not NP")
    for k, (i, c) in enumerate(seq):
        nxt = seq[k + 1][1] if k + 1 < len(seq) else None
        prv = seq[k - 1][1] if k > 0 else None
        if c == 1 and nxt is not None and nxt not in (2, 12, 99):
            issues.append(f"row {i + 1}: NP followed by {CODE_NAMES.get(nxt, nxt)}")
        if c == 5 and prv not in (4, 5):
            issues.append(f"row {i + 1}: E2 preceded by {CODE_NAMES.get(prv, prv)}")
        if c in (6, 7, 8) and prv != 2:
            issues.append(f"row {i + 1}: {CODE_NAMES[c]} preceded by {CODE_NAMES.get(prv, prv)}")
    if not ends:
        issues.append("no end marker (12/99)")
    info["rule_issues"] = issues
    return info, rows


# --------------------------------------------------------------------------- scanning

def walk(roots, progress=True):
    files = []
    for root in roots:
        root_abs = os.path.abspath(root)
        for d, subdirs, names in os.walk(root_abs):
            subdirs[:] = sorted(s for s in subdirs if s not in SKIP_DIRS and not s.startswith("."))
            for n in sorted(names):
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                files.append({"root": root_abs, "path": p, "rel": os.path.relpath(p, root_abs), "dir": d,
                              "name": n, "ext": os.path.splitext(n)[1], "size": st.st_size,
                              "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                              "kind": classify(n)})
            if progress and len(files) and len(files) % 2000 < len(names):
                print(f"  … {len(files)} files", flush=True)
    return files


def build(roots, do_hash=True, do_stats=True, progress=True):
    t0 = time.time()
    say = print if progress else (lambda *a, **k: None)
    say(f"Scanning {len(roots)} folder(s)…")
    files = walk(roots, progress)
    say(f"  {len(files)} files found")

    # ---- hashes and per-file details
    for i, f in enumerate(files):
        if f["kind"] in ("signal_binary", "signal_ascii", "annotation", "pred_annotation") and do_hash:
            try:
                f["sha256"] = sha256_file(f["path"])
            except OSError:
                f["sha256"] = ""
        if progress and i and i % 500 == 0:
            say(f"  hashed {i}/{len(files)}")

    # ---- recordings: group hour files by (dir, stem)
    groups = defaultdict(list)
    for f in files:
        if f["kind"] in ("signal_binary", "signal_ascii"):
            groups[(f["dir"], os.path.splitext(f["name"])[0])].append(f)
    recordings = []
    for (d, stem), fs in sorted(groups.items()):
        fs.sort(key=lambda x: int(HOUR_RE.match(x["ext"]).group(2)))
        hours = [int(HOUR_RE.match(x["ext"]).group(2)) for x in fs]
        kinds = {x["kind"] for x in fs}
        rec = {"id": f"R{len(recordings) + 1:04d}", "root": fs[0]["root"], "dir": d,
               "rel_dir": os.path.relpath(d, fs[0]["root"]), "stem": stem, "norm": normalize_name(stem),
               "format": "binary" if kinds == {"signal_binary"} else ("ascii" if kinds == {"signal_ascii"} else "mixed"),
               "hours": hours, "n_files": len(fs), "files": [x["name"] for x in fs],
               "missing_hours": sorted(set(range(1, max(hours) + 1)) - set(hours)),
               "size": sum(x["size"] for x in fs), "samples": 0, "duration_s": None, "header": [],
               "short_hours": [], "odd_byte_files": [], "stats": {}, "issues": []}
        total = 0
        stat_rows = []
        for x in fs:
            if x["kind"] == "signal_binary":
                hdr, off, n, rem = read_binary_header(x["path"])
                if not rec["header"]:
                    rec["header"] = hdr
                total += n
                if rem:
                    rec["odd_byte_files"].append(x["name"])
                h = int(HOUR_RE.match(x["ext"]).group(2))
                if n < HOUR_SAMPLES * 0.98 and h != max(hours):
                    rec["short_hours"].append(f"{x['name']} ({n / FS / 60:.1f} min)")
                if n > HOUR_SAMPLES * 1.02:
                    rec["issues"].append(f"{x['name']} longer than 1 h at 100 Hz ({n / FS / 60:.1f} min): check sampling rate")
                if do_stats and np is not None:
                    s = signal_stats(x["path"], off)
                    s["file"] = x["name"]
                    stat_rows.append(s)
            else:
                try:
                    with open(x["path"], "rb") as fh:
                        n_lines = sum(1 for _ in fh)
                    total += n_lines
                except OSError:
                    pass
        rec["samples"] = total
        rec["duration_s"] = round(total / FS, 2) if total else 0.0
        if stat_rows:
            dead = [s for s in stat_rows if s.get("dead_10s_windows_frac", 0) > 0.5 or s.get("std", 1) < 1e-4]
            rail = [s for s in stat_rows if s.get("at_rail_frac", 0) > 0.05]
            nans = sum(s.get("nan_or_inf", 0) for s in stat_rows)
            rec["stats"] = {
                "std_median": float(np.median([s.get("std", 0) for s in stat_rows])),
                "min": min(s.get("min", 0) for s in stat_rows), "max": max(s.get("max", 0) for s in stat_rows),
                "dead_hours": [s["file"] for s in dead], "clipped_hours": [s["file"] for s in rail],
                "nan_or_inf": int(nans),
                "dead_frac": float(np.mean([s.get("dead_10s_windows_frac", 0) for s in stat_rows])),
            }
            if dead:
                rec["issues"].append(f"flat/dead signal in {len(dead)} hour file(s): {', '.join(rec['stats']['dead_hours'][:4])}")
            if rail:
                rec["issues"].append(f"signal at amplifier rail >5% in {', '.join(rec['stats']['clipped_hours'][:4])}")
            if nans:
                rec["issues"].append(f"{nans} NaN/inf samples")
        if rec["missing_hours"]:
            rec["issues"].append("missing hour file(s): " + ", ".join(f"{x:02d}" for x in rec["missing_hours"]))
        if rec["short_hours"]:
            rec["issues"].append("short hour file(s) before the last: " + "; ".join(rec["short_hours"]))
        if rec["odd_byte_files"]:
            rec["issues"].append("payload not a multiple of 4 bytes: " + ", ".join(rec["odd_byte_files"]))
        h = hashlib.sha256()
        for x in fs:
            h.update((x.get("sha256") or f"{x['name']}:{x['size']}").encode())
        rec["content_hash"] = h.hexdigest()[:16]
        recordings.append(rec)
    say(f"  {len(recordings)} recordings")

    # ---- annotations
    annotations = []
    for f in files:
        if f["kind"] not in ("annotation", "pred_annotation"):
            continue
        info, rows = parse_ana(f["path"])
        stem = os.path.splitext(f["name"])[0]
        a = {"id": f"A{len(annotations) + 1:04d}", "root": f["root"], "dir": f["dir"],
             "rel_dir": os.path.relpath(f["dir"], f["root"]), "file": f["name"], "stem": stem,
             "norm": normalize_name(stem), "is_prediction": f["kind"] == "pred_annotation", "size": f["size"],
             "mtime": f["mtime"], "sha256": f.get("sha256", ""), **info,
             "has_voltages": sum(1 for r in rows if r[2] != 0.0) >= 5}
        a["_rows"] = rows
        if rows:
            norm_rows = "\n".join(f"{r[0]}\t{r[1]:.2f}" for r in rows)
            a["content_hash"] = hashlib.sha256(norm_rows.encode()).hexdigest()[:16]
        else:
            a["content_hash"] = ""
        annotations.append(a)
    say(f"  {len(annotations)} annotation files")

    # ---- matching
    matches = match(recordings, annotations)
    if np is not None and do_stats:
        say("  checking annotation voltages against the signals…")
        fingerprint(recordings, annotations, matches, say)
    resolve_conflicts(matches)

    # ---- duplicates across copies
    rec_dupes = defaultdict(list)
    for r in recordings:
        rec_dupes[r["content_hash"]].append(r["id"])
    ana_dupes = defaultdict(list)
    for a in annotations:
        if a["content_hash"]:
            ana_dupes[a["content_hash"]].append(a["id"])
    for r in recordings:
        r["identical_copies"] = [x for x in rec_dupes[r["content_hash"]] if x != r["id"]]
    for a in annotations:
        a["identical_copies"] = [x for x in ana_dupes.get(a["content_hash"], []) if x != a["id"]]

    for a in annotations:
        a.pop("_rows", None)
    other = [f for f in files if f["kind"] not in ("signal_binary", "signal_ascii", "annotation", "pred_annotation")]
    say(f"Done in {time.time() - t0:.1f} s")
    return {"meta": {"tool": "epg_inventory.py", "version": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
                     "roots": [os.path.abspath(r) for r in roots], "python": sys.version.split()[0],
                     "numpy": bool(np), "hashed": do_hash, "signal_stats": bool(do_stats and np)},
            "files": files, "recordings": recordings, "annotations": annotations, "matches": matches,
            "other_files": other}


def fingerprint(recordings, annotations, matches, say):
    """1) For each best pairing, does the .ANA voltage column agree with the signal?
    2) For annotations without a name match (in any folder), search recordings that
       have no annotation yet, in every scanned folder, by voltage agreement."""
    cache = SignalCache()
    rec_by_id = {r["id"]: r for r in recordings}
    ana_by_id = {a["id"]: a for a in annotations}
    for m in sorted(matches, key=lambda m: m["recording_id"]):
        if m["choice"] > 3:
            continue
        a = ana_by_id[m["annotation_id"]]
        if not a["has_voltages"]:
            m["voltage_r"] = None
            continue
        r, n = voltage_fingerprint(a["_rows"], cache.get(rec_by_id[m["recording_id"]]))
        m["voltage_r"] = None if r is None else round(r, 3)
    # re-rank an annotation's name candidates when the voltage check is decisive
    by_ana = defaultdict(list)
    for m in matches:
        by_ana[m["annotation_id"]].append(m)
    for ms in by_ana.values():
        if any((m.get("voltage_r") or -1) >= 0.9 for m in ms):
            ms.sort(key=lambda m: -(m.get("voltage_r") if m.get("voltage_r") is not None else -1))
            for i, m in enumerate(ms):
                m["choice"] = i + 1
    best = {m["annotation_id"]: m for m in matches if m["choice"] == 1}
    contradicted = {aid for aid, m in best.items() if m.get("voltage_r") is not None and m["voltage_r"] < 0.5}
    paired = {m["recording_id"] for aid, m in best.items() if aid not in contradicted}
    orphans = [a for a in annotations if not a["is_prediction"] and a["has_voltages"]
               and (a["id"] not in best or a["id"] in contradicted)]
    pool = [r for r in recordings if r["id"] not in paired]
    if orphans and pool:
        say(f"  searching {len(pool)} unannotated recording(s) for {len(orphans)} unmatched annotation(s)…")
    hits_by_ana = defaultdict(list)
    for r in pool:                       # each recording is read once
        sig = None
        for a in orphans:
            end = a["end_time"] if a["end_time"] is not None else (a["last_time"] or 0)
            if r["duration_s"] and end > r["duration_s"] + 120:
                continue
            if sig is None:
                sig = cache.get(r)
            rr, n = voltage_fingerprint(a["_rows"], sig)
            if rr is not None and rr >= 0.9:
                hits_by_ana[a["id"]].append((rr, r))
    for a in orphans:
        hits = hits_by_ana.get(a["id"], [])
        hits.sort(key=lambda x: -x[0])
        if hits and a["id"] in contradicted:       # the signal evidence outranks the misleading name
            n_hits = min(3, len(hits))
            for m in by_ana[a["id"]]:
                m["choice"] += n_hits
                m["note"] = "name matches but .ANA voltages do not fit this recording"
        for i, (rr, r) in enumerate(hits[:3]):
            dur, delta = duration_check(r, a)
            matches.append({"annotation_id": a["id"], "recording_id": r["id"], "choice": i + 1, "tier": "signal",
                            "name_score": round(similarity(a["norm"], r["norm"]), 3), "duration_check": dur,
                            "end_minus_length_s": delta, "folder_distance": None,
                            "epg_studio_finds_it": epg_studio_would_find(r, a), "voltage_r": round(rr, 3),
                            "other_folder": r["root"] != a["root"],
                            "note": ("signal fits this recording; the file name points elsewhere"
                                     if a["id"] in contradicted else "")})


TIER_ORDER = {"exact": 0, "case": 1, "underscore": 2, "normalized": 3, "fuzzy": 4, "signal": 5}


def resolve_conflicts(matches):
    """When several annotations pick the same recording, keep the strongest claim
    (voltage agreement first, then name tier, then duration) and flag the others."""
    best = [m for m in matches if m["choice"] == 1]
    claimed = defaultdict(list)
    for m in best:
        m.pop("conflict", None)
        claimed[m["recording_id"]].append(m)
    for rid, ms in claimed.items():
        if len(ms) > 1:
            ms.sort(key=lambda m: (-(m.get("voltage_r") if m.get("voltage_r") is not None else 0),
                                   TIER_ORDER[m["tier"]], m["duration_check"] != "ok"))
            for m in ms[1:]:
                m["conflict"] = f"recording also claimed by {ms[0]['annotation_id']}"


def epg_studio_would_find(rec, ana) -> bool:
    """Mirror of EPG Studio's search: same folder, sibling <dir>_ANA, or ANA/_ANA subfolder,
    exact name or trailing underscores ignored."""
    rd = os.path.normcase(rec["dir"])
    candidates = {rd, os.path.normcase(rec["dir"].rstrip("/\\") + "_ANA"),
                  os.path.normcase(os.path.join(rec["dir"], "ANA")), os.path.normcase(os.path.join(rec["dir"], "_ANA"))}
    if os.path.normcase(ana["dir"]) not in candidates:
        return False
    return ana["stem"].lower() == rec["stem"].lower() or ana["stem"].lower().rstrip("_") == rec["stem"].lower().rstrip("_")


def duration_check(rec, ana):
    """Compare an annotation's time span with the recording length."""
    if not rec["duration_s"]:
        return "unknown", None
    end = ana["end_time"] if ana["end_time"] is not None else ana["last_time"]
    if end is None:
        return "unknown", None
    delta = round(end - rec["duration_s"], 2)
    if abs(delta) <= 60:
        return "ok", delta
    if end < rec["duration_s"]:
        return "ana_shorter", delta          # annotated only part (or ended early)
    return "ana_longer", delta               # annotation beyond recording: wrong pairing or missing hours


def match(recordings, annotations):
    """Pair annotations with recordings. Tiers, best first:
    exact, case, underscore, normalized, fuzzy (name similarity >= 0.80). Ties are
    broken by duration agreement and by proximity in the folder tree."""
    by_root_stem = defaultdict(list)
    for r in recordings:
        by_root_stem[r["root"]].append(r)
    out = []
    for a in annotations:
        if a["is_prediction"]:
            continue
        cands = []
        for r in recordings:
            if r["root"] != a["root"]:
                continue          # pair within the same dataset copy; cross-copy duplicates handled separately
            if a["stem"] == r["stem"]:
                tier, score = "exact", 1.0
            elif a["stem"].lower() == r["stem"].lower():
                tier, score = "case", 0.99
            elif a["stem"].lower().rstrip("_ ") == r["stem"].lower().rstrip("_ "):
                tier, score = "underscore", 0.98
            elif a["norm"] and a["norm"] == r["norm"]:
                tier, score = "normalized", 0.95
            else:
                score = similarity(a["norm"], r["norm"])
                if score < 0.80:
                    continue
                tier = "fuzzy"
            dur, delta = duration_check(r, a)
            # folder distance: 0 same dir, 1 sibling/child, 2+ further
            ca, cr = a["dir"].split(os.sep), r["dir"].split(os.sep)
            common = len(os.path.commonprefix([ca, cr]))
            dist = (len(ca) - common) + (len(cr) - common)
            rank = score + (0.03 if dur == "ok" else 0) - 0.005 * dist
            cands.append({"rec": r, "tier": tier, "score": round(score, 3), "dur": dur, "delta": delta, "dist": dist,
                          "rank": rank})
        if not cands:                      # nothing in its own dataset copy: look in the other folders
            for r in recordings:
                if r["root"] == a["root"]:
                    continue
                if a["norm"] and a["norm"] == r["norm"]:
                    tier, score = "normalized", 0.95
                elif a["stem"].lower().rstrip("_ ") == r["stem"].lower().rstrip("_ "):
                    tier, score = "underscore", 0.98
                else:
                    continue
                dur, delta = duration_check(r, a)
                cands.append({"rec": r, "tier": tier, "score": score, "dur": dur, "delta": delta, "dist": None,
                              "rank": score - 0.1, "other_folder": True})
        cands.sort(key=lambda c: -c["rank"])
        for i, c in enumerate(cands[:3]):
            r = c["rec"]
            out.append({"annotation_id": a["id"], "recording_id": r["id"], "choice": i + 1, "tier": c["tier"],
                        "name_score": c["score"], "duration_check": c["dur"], "end_minus_length_s": c["delta"],
                        "folder_distance": c["dist"], "epg_studio_finds_it": epg_studio_would_find(r, a),
                        "other_folder": c.get("other_folder", False)})
    return out


# --------------------------------------------------------------------------- reporting

def collapse_hours(names):
    """['a.D01','a.D02','a.D03','b.D01'] -> ['a.D01–D03 (3 files)', 'b.D01']"""
    groups = defaultdict(list)
    singles = []
    for n in names:
        base, ext = os.path.splitext(n)
        m = HOUR_RE.match(ext)
        if m:
            groups[(base, m.group(1))].append(int(m.group(2)))
        else:
            singles.append(n)
    out = []
    for (base, k), hs in sorted(groups.items()):
        hs.sort()
        gap = sorted(set(range(1, hs[-1] + 1)) - set(hs))
        label = f"{base}.{k}{hs[0]:02d}" if len(hs) == 1 else f"{base}.{k}{hs[0]:02d}–{k}{hs[-1]:02d} ({len(hs)} files)"
        if gap:
            label += "  [missing " + ",".join(f"{k}{g:02d}" for g in gap) + "]"
        out.append(label)
    return out + singles


def write_tree(path, inv, max_entries=400):
    by_dir = defaultdict(list)
    for f in inv["files"]:
        by_dir[f["dir"]].append(f)
    with open(path, "w", encoding="utf-8") as out:
        for root in inv["meta"]["roots"]:
            out.write(f"{root}\n")
            for d, subdirs, _ in os.walk(root):
                subdirs[:] = sorted(s for s in subdirs if s not in SKIP_DIRS and not s.startswith("."))
                depth = 0 if d == root else os.path.relpath(d, root).count(os.sep) + 1
                ind = "    " * depth
                fs = by_dir.get(d, [])
                if d != root:
                    n_sig = sum(1 for f in fs if f["kind"].startswith("signal"))
                    n_ana = sum(1 for f in fs if f["kind"] in ("annotation", "pred_annotation"))
                    out.write(f"{'    ' * (depth - 1)}{os.path.basename(d)}/   "
                              f"[{len(fs)} files, {n_sig} signal, {n_ana} .ANA, {human(sum(f['size'] for f in fs))}]\n")
                entries = collapse_hours([f["name"] for f in fs])
                for e in entries[:max_entries]:
                    out.write(f"{ind}  {e}\n")
                if len(entries) > max_entries:
                    out.write(f"{ind}  … {len(entries) - max_entries} more\n")
            out.write("\n")


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def write_summary(path, inv):
    recs, anas, ms = inv["recordings"], inv["annotations"], inv["matches"]
    rec_by_id = {r["id"]: r for r in recs}
    ana_by_id = {a["id"]: a for a in anas}
    best = {m["annotation_id"]: m for m in ms if m["choice"] == 1}
    paired_recs = {m["recording_id"] for m in best.values() if not m.get("conflict")}
    L = [f"# EPG dataset inventory", "",
         f"Created {inv['meta']['created']} with epg_inventory.py {VERSION} "
         f"(hashing {'on' if inv['meta']['hashed'] else 'off'}, signal checks {'on' if inv['meta']['signal_stats'] else 'off'})", ""]

    # per root overview
    L += ["## Folders scanned", "", "| Folder | Files | Recordings | Hours of signal | .ANA (manual) | _pred.ANA | Paired | Recordings without .ANA | .ANA without recording |",
          "|---|---|---|---|---|---|---|---|---|"]
    for root in inv["meta"]["roots"]:
        rr = [r for r in recs if r["root"] == root]
        aa = [a for a in anas if a["root"] == root]
        man = [a for a in aa if not a["is_prediction"]]
        prs = [a for a in aa if a["is_prediction"]]
        paired = [a for a in man if a["id"] in best and not best[a["id"]].get("conflict")]
        unpaired_r = [r for r in rr if r["id"] not in paired_recs]
        L.append(f"| `{root}` | {sum(1 for f in inv['files'] if f['root'] == root)} | {len(rr)} | "
                 f"{sum(r['duration_s'] or 0 for r in rr) / 3600:.1f} | {len(man)} | {len(prs)} | {len(paired)} | "
                 f"{len(unpaired_r)} | {len(man) - len(paired)} |")
    L.append("")

    # pairing quality
    tiers = Counter(m["tier"] for m in best.values())
    L += ["## How annotations were paired", "",
          "Tiers: exact name → different case → trailing underscore → normalized name (separators, leading zeros, "
          "suffixes like `_ANA`, `(1)`, `copy`, stacked extensions) → fuzzy name (similarity ≥ 0.80). "
          "Each pairing is also checked against duration (ANA end time vs recording length).", ""]
    L += [f"- **{t}**: {tiers.get(t, 0)}" for t in ("exact", "case", "underscore", "normalized", "fuzzy", "signal")]
    L += ["", "*signal* = no usable name match; paired because the voltages written in the .ANA (3rd column) agree "
          "with the recording's signal at those times (Pearson r ≥ 0.9). `voltage r` below is that agreement for "
          "every pairing: near 1 confirms the pairing, low values mean the name matches but the signal does not.", ""]
    vr = [m.get("voltage_r") for m in best.values() if m.get("voltage_r") is not None]
    if vr:
        L.append(f"- Voltage check available for {len(vr)} pairing(s); {sum(1 for x in vr if x >= 0.9)} confirm (r ≥ 0.9), "
                 f"{sum(1 for x in vr if x < 0.5)} contradict (r < 0.5)")
    not_found = [m for m in best.values() if not m["epg_studio_finds_it"] and not m.get("conflict")]
    L += [f"- Pairs EPG Studio would **not** find with its current search rules: **{len(not_found)}**", ""]

    def ana_row(a, m=None):
        r = rec_by_id.get(m["recording_id"]) if m else None
        if not r:
            return f"| `{os.path.join(a['rel_dir'], a['file'])}` | – | – | – | – |"
        vr = m.get("voltage_r")
        vtxt = "n/a" if vr is None else (f"**{vr}** ✗" if vr < 0.5 else f"{vr}")
        loc = f"`{os.path.join(os.path.basename(r['root']), r['rel_dir'], r['stem'])}`" if m.get("other_folder") \
            else f"`{os.path.join(r['rel_dir'], r['stem'])}`"
        return (f"| `{os.path.join(a['rel_dir'], a['file'])}` | {loc}{' (other folder)' if m.get('other_folder') else ''} | "
                f"{m['tier']} ({m['name_score']}) | {m['duration_check']} ({m['end_minus_length_s']}) | {vtxt} |")

    sections = [
        ("Pairs that need attention (non-exact name, duration mismatch, or not findable by EPG Studio)",
         [(ana_by_id[aid], m) for aid, m in best.items()
          if m["tier"] != "exact" or m["duration_check"] != "ok" or not m["epg_studio_finds_it"] or m.get("conflict")
          or (m.get("voltage_r") is not None and m["voltage_r"] < 0.9)]),
        ("Annotations with no plausible recording", [(a, None) for a in anas if not a["is_prediction"] and a["id"] not in best]),
    ]
    for title, items in sections:
        L += [f"## {title} ({len(items)})", ""]
        if items:
            L += ["| Annotation | Best recording | Match (name score) | Duration check (end − length, s) | Voltage r |",
                  "|---|---|---|---|---|"]
            L += [ana_row(a, m) + (f" ⚠ {m['conflict']}" if m and m.get("conflict") else "")
                  + (f" ⚠ {m['note']}" if m and m.get("note") else "") for a, m in items[:300]]
            if len(items) > 300:
                L.append(f"| … {len(items) - 300} more (see annotations.csv / matches.csv) | | | | |")
        L.append("")

    unpaired = [r for r in recs if r["id"] not in paired_recs]
    L += [f"## Recordings without an annotation ({len(unpaired)})", "",
          "Candidates to annotate, or to drop if they were bad recordings (see Issues).", ""]
    if unpaired:
        L += ["| Recording | Hours | Duration (h) | Issues |", "|---|---|---|---|"]
        for r in unpaired[:400]:
            L.append(f"| `{os.path.join(r['rel_dir'], r['stem'])}` | {len(r['hours'])} | {(r['duration_s'] or 0) / 3600:.2f} | "
                     f"{'; '.join(r['issues'])[:160]} |")
    L.append("")

    bad_recs = [r for r in recs if r["issues"]]
    L += [f"## Recording issues ({len(bad_recs)})", ""]
    L += [f"- `{os.path.join(r['rel_dir'], r['stem'])}`: {'; '.join(r['issues'])}" for r in bad_recs[:300]]
    bad_anas = [a for a in anas if a["rule_issues"] or a["parse_error"] or a["unknown_codes"] or a["non_monotonic"]]
    L += ["", f"## Annotation issues ({len(bad_anas)})", ""]
    for a in bad_anas[:300]:
        bits = []
        if a["parse_error"]:
            bits.append(a["parse_error"])
        if a["non_monotonic"]:
            bits.append(f"{a['non_monotonic']} time(s) out of order")
        if a["unknown_codes"]:
            bits.append(f"unknown codes {a['unknown_codes']}")
        if a["rule_issues"]:
            bits.append(f"{len(a['rule_issues'])} rule issue(s), e.g. {a['rule_issues'][0]}")
        L.append(f"- `{os.path.join(a['rel_dir'], a['file'])}`: {'; '.join(bits)}")

    # copies across dataset versions
    L += ["", "## Copies across folders", ""]
    multi_root = len(inv["meta"]["roots"]) > 1
    seen = set()
    groups = []
    for r in recs:
        if r["identical_copies"] and r["id"] not in seen:
            g = [r["id"]] + r["identical_copies"]
            seen.update(g)
            groups.append(g)
    L.append(f"{len(groups)} recording(s) exist as byte-identical copies in more than one place.")
    if multi_root:
        score = []
        for root in inv["meta"]["roots"]:
            rr = [r for r in recs if r["root"] == root]
            score.append((sum(1 for r in rr if r["id"] in paired_recs), len(rr), root))
        score.sort(reverse=True)
        L += ["", "Most complete: " + "; ".join(f"`{os.path.basename(root) or root}` {p} paired of {n} recordings"
                                                 for p, n, root in score)]
    if multi_root and recs:
        L += ["", "### Coverage by folder", "",
              "Each unique recording (by content) and whether each scanned folder has it, and with a paired annotation.", ""]
        uniq = defaultdict(dict)
        names = {}
        for r in recs:
            uniq[r["content_hash"]][r["root"]] = r
            names.setdefault(r["content_hash"], r["stem"])
        roots = inv["meta"]["roots"]
        L.append("| Recording | " + " | ".join(f"`{os.path.basename(x) or x}`" for x in roots) + " |")
        L.append("|---|" + "---|" * len(roots))
        for h, per in sorted(uniq.items(), key=lambda kv: names[kv[0]].lower())[:500]:
            cells = []
            for root in roots:
                r = per.get(root)
                cells.append("–" if r is None else ("rec + ANA" if r["id"] in paired_recs else "rec only"))
            L.append(f"| {names[h]} | " + " | ".join(cells) + " |")
    ana_groups = defaultdict(list)
    for aid, m in best.items():
        if not m.get("conflict") and m.get("voltage_r", 1.0) not in (None,) and (m.get("voltage_r") or 1.0) >= 0.5:
            ana_groups[rec_by_id[m["recording_id"]]["content_hash"]].append(ana_by_id[aid])
    diverged = {k: v for k, v in ana_groups.items() if len({a["content_hash"] for a in v if a["content_hash"]}) > 1}
    L += ["", f"### Recordings annotated differently in different copies ({len(diverged)})", "",
          "The same recording (identical signal files) has annotations with different rows in different places: "
          "one copy was edited. Newest first; compare them before choosing one for the master set.", ""]
    for k, v in sorted(diverged.items(), key=lambda kv: kv[1][0]["stem"].lower())[:200]:
        v = sorted(v, key=lambda a: (a["mtime"], a["rows"]), reverse=True)
        L.append("- " + "; ".join(f"`{os.path.join(os.path.basename(a['root']), a['rel_dir'], a['file'])}` "
                                  f"({a['rows']} rows, modified {a['mtime'][:10]})" for a in v))

    other = Counter(f["kind"] for f in inv["other_files"])
    L += ["", "## Other files", ""] + [f"- {k}: {v}" for k, v in sorted(other.items())]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only inventory of Stylet+ EPG datasets.")
    ap.add_argument("paths", nargs="+", help="dataset folders to scan (recursively)")
    ap.add_argument("-o", "--output", help="output folder (default ./epg_inventory_<date>_<time>)")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 hashing (faster; no duplicate detection)")
    ap.add_argument("--no-signal-stats", action="store_true", help="skip signal quality checks")
    args = ap.parse_args(argv)

    roots = []
    for p in args.paths:
        if not os.path.isdir(p):
            ap.error(f"not a folder: {p}")
        roots.append(os.path.abspath(p))
    out = os.path.abspath(args.output or f"epg_inventory_{datetime.now():%Y%m%d_%H%M%S}")
    for r in roots:
        if out == r or out.startswith(r.rstrip(os.sep) + os.sep):
            ap.error("the output folder must be outside the folders being scanned")
    os.makedirs(out, exist_ok=True)

    inv = build(roots, do_hash=not args.no_hash, do_stats=not args.no_signal_stats)

    write_tree(os.path.join(out, "tree.txt"), inv)
    write_csv(os.path.join(out, "recordings.csv"), inv["recordings"],
              ["id", "root", "rel_dir", "stem", "norm", "format", "n_files", "hours", "missing_hours", "duration_s",
               "size", "header", "issues", "content_hash", "identical_copies", "stats"])
    write_csv(os.path.join(out, "annotations.csv"), inv["annotations"],
              ["id", "root", "rel_dir", "file", "stem", "norm", "is_prediction", "encoding", "rows", "codes",
               "first_time", "last_time", "end_marker", "end_time", "duplicate_times", "non_monotonic",
               "unknown_codes", "rule_issues", "parse_error", "has_voltages", "mtime", "content_hash", "identical_copies"])
    write_csv(os.path.join(out, "matches.csv"), inv["matches"],
              ["annotation_id", "recording_id", "choice", "tier", "name_score", "duration_check",
               "end_minus_length_s", "voltage_r", "folder_distance", "other_folder", "epg_studio_finds_it", "conflict",
               "note"])
    write_csv(os.path.join(out, "files.csv"), inv["files"], ["root", "rel", "name", "ext", "kind", "size", "mtime", "sha256"])
    with open(os.path.join(out, "inventory.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=1, default=str)
    write_summary(os.path.join(out, "summary.md"), inv)
    zip_path = shutil.make_archive(out, "zip", out)
    print(f"\nReport written to {out}\n  summary.md   ← start here\n  tree.txt, recordings.csv, annotations.csv, matches.csv, files.csv, inventory.json"
          f"\nZip to share: {zip_path}")


if __name__ == "__main__":
    main()
