#!/usr/bin/env python3
"""
epg_inventory.py v2 - read-only inventory of Stylet+ EPG datasets.

    python epg_inventory.py  PATH [PATH ...]  [-o OUTPUT_DIR]

Scans folders recursively and reports, for every recording session:
which channels exist, which have an annotation, how each annotation was paired
(and why), what looks misnamed, misplaced or incomplete, and what to fix.

How pairing works
-----------------
Stylet+ writes one *session* per acquisition run (a base name plus -ch1..-ch8),
and annotations normally reuse that base name. Pairing therefore happens in two
steps, always within the same top-level dataset folder:

1. Same name: the .ANA name equals the recording name, ignoring case and
   trailing underscores/spaces.
2. Same session, same channel: for the rest, each name is read as
   session + channel + date + words. An .ANA group is paired with the recording
   session that has the same date (written any common way: 2022-10-01,
   22-10-01, 10-01-2022, 2022_10_1, 221001 ...), the most words in common and the
   same channels. The channel number must always match exactly.

Every pairing records its reason. Nothing inside the scanned folders is
modified; all output goes to OUTPUT_DIR (default ./epg_inventory_<date>_<time>)
plus a .zip of it. Python 3.8+; numpy optional (enables signal quality checks).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime

try:
    import numpy as np
except ImportError:
    np = None

VERSION = "2.0"
FS = 100
HOUR_SAMPLES = 3600 * FS
END_CODES = {12, 99}
CODE_NAMES = {1: "NP", 2: "C", 3: "E1e", 4: "E1", 5: "E2", 6: "F", 7: "G", 8: "pd", 9: "pd-II2", 10: "pd-II3",
              11: "D", 12: "End", 99: "End"}
HOUR_RE = re.compile(r"^\.([DdAa])(\d{1,3})$")
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "$RECYCLE.BIN", "System Volume Information"}
JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
# words that carry no identity (recording length, file-type hints)
NOISE_WORDS = {"8h", "8hr", "8hrs", "8hour", "8hours", "h", "hr", "hrs", "hour", "hours", "ana", "epg", "copy", "final",
               "new", "edited", "corrected"}


# ============================================================================ helpers

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return str(n)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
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
    if re.match(r"^\.aq\d+$", ext.lower()):
        return "stylet_config"
    if low.endswith("_log.txt"):
        return "stylet_log"
    if ext.lower() in (".zip", ".7z", ".rar", ".tar", ".gz"):
        return "archive"
    if ext.lower() in (".xlsx", ".xls", ".csv"):
        return "spreadsheet"
    return "other"


# ============================================================================ name parsing

CH_RE = re.compile(r"^(?P<base>.*?)[\s_\-.]*ch[\s_\-]?(?P<ch>\d{1,2})$", re.I)


def split_channel(stem: str):
    """'8hr_0zt_2022-10-01-ch3' -> ('8hr_0zt_2022-10-01', 3); no channel -> (stem, None)."""
    s = stem.strip().rstrip("_ ")
    m = CH_RE.match(s)
    if m and m.group("base"):
        return m.group("base").rstrip("_- ."), int(m.group("ch"))
    return s, None


MAX_YEAR = datetime.now().year


def _valid(y, m, d):
    try:
        return date(y, m, d) if 2000 <= y <= MAX_YEAR else None
    except ValueError:
        return None


def parse_dates(text: str):
    """All dates a name could contain, as a set of (y, m, d); y = 0 when no year.

    Numeric runs separated by - _ . or space are read as Y-M-D, M-D-Y, D-M-Y (4- or
    2-digit years), compact YYYYMMDD / DDMMYY / YYMMDD / MMDDYY, and M-D without a
    year. Ambiguous strings yield several candidates; two names share a date when
    their candidate sets overlap."""
    toks = re.split(r"[\s_\-.]+", text)
    out = set()
    # runs of consecutive purely numeric tokens
    runs, cur = [], []
    for t in toks:
        if t.isdigit():
            cur.append(t)
        else:
            if cur:
                runs.append(cur)
            cur = []
        # compact forms inside a token, e.g. "060815MtApGi" or "20210827"
        for m in re.finditer(r"(?<!\d)(\d{8}|\d{6})(?!\d)", t):
            s = m.group(1)
            if len(s) == 8:
                for y, mo, d in ((s[:4], s[4:6], s[6:]), (s[4:], s[:2], s[2:4]), (s[4:], s[2:4], s[:2])):
                    if _valid(int(y), int(mo), int(d)):
                        out.add((int(y), int(mo), int(d)))
            else:
                a, b, c = int(s[:2]), int(s[2:4]), int(s[4:])
                for y, mo, d in ((2000 + c, b, a), (2000 + a, b, c), (2000 + c, a, b)):
                    if _valid(y, mo, d):
                        out.add((y, mo, d))
    if cur:
        runs.append(cur)
    for run in runs:
        nums = [int(x) for x in run]
        lens = [len(x) for x in run]
        for i in range(len(nums) - 2):
            a, b, c = nums[i:i + 3]
            la, lc = lens[i], lens[i + 2]
            cands = []
            if la == 4:
                cands.append((a, b, c))                      # Y-M-D
            if lc == 4:
                cands += [(c, a, b), (c, b, a)]              # M-D-Y, D-M-Y
            if la <= 2 and lc <= 2:
                cands += [(2000 + a, b, c), (2000 + c, a, b), (2000 + c, b, a)]
            for y, m, d in cands:
                if _valid(y, m, d):
                    out.add((y, m, d))
        if len(nums) == 2 and all(l <= 2 for l in lens):    # "10-24": month-day, no year
            a, b = nums
            for m, d in ((a, b), (b, a)):
                if _valid(2020, m, d) or (m == 2 and d == 29):
                    out.add((0, m, d))
    return out


def dates_agree(a: set, b: set) -> bool:
    if a & b:
        return True
    a_md = {(m, d) for y, m, d in a}
    b_md = {(m, d) for y, m, d in b}
    return any(y == 0 for y, _, _ in a | b) and bool(a_md & b_md)


def date_text(ds: set) -> str:
    full = sorted(d for d in ds if d[0])
    if full:
        return ", ".join(f"{y}-{m:02d}-{d:02d}" for y, m, d in full[:2]) + (" …" if len(full) > 2 else "")
    return ", ".join(f"{m:02d}-{d:02d}" for _, m, d in sorted(ds)[:2])


def name_words(text: str):
    """Identity words of a name: lower-case alphanumeric tokens without pure
    numbers and noise words. 'zt0'/'0zt' and 'ct8'/'8ct' are normalised."""
    words = set()
    for t in re.split(r"[^0-9a-zA-Z]+", text.lower()):
        if not t or t.isdigit() or t in NOISE_WORDS:
            continue
        m = re.fullmatch(r"(?:(\d+)(zt|ct)|(zt|ct)(\d+))", t)
        if m:
            t = f"{m.group(1) or m.group(4)}{m.group(2) or m.group(3)}"
        words.add(t)
    return words


def zt_of(text: str):
    m = re.search(r"(?<![a-z0-9])(\d{1,2})\s?(zt|ct)(?![a-z])|(?<![a-z])(zt|ct)\s?(\d{1,2})(?!\d)", text.lower())
    if not m:
        return None
    return int(m.group(1) or m.group(4))


def session_dates(r) -> set:
    """A recording's date: from its own file name, or from its folder if the name has none."""
    return parse_dates(r["base"]) or parse_dates(os.path.basename(r["dir"]))


def folder_date_conflict(r, sessions_in_dir: int = 1):
    """File-name date vs. the date of a folder that is named after the session:
    the folder holds at most two sessions and shares identity words such as '0zt'
    or 'll' with the file name (so dataset/export folders are not compared)."""
    if sessions_in_dir > 2:
        return None
    folder = os.path.basename(r["dir"])
    r_dates, d_dates = parse_dates(r["base"]), parse_dates(folder)
    if not (r_dates and d_dates) or dates_agree(r_dates, d_dates):
        return None
    if not (name_words(folder) & name_words(r["base"])):
        return None
    return f"file name date {date_text(r_dates)} differs from folder date {date_text(d_dates)}"


def normalized_key(stem: str) -> str:
    """Looser name key: drops copy markers ("(1)", "copy"), _ANA/_analysis suffixes,
    stacked extensions, separators and leading zeros ("ch03" = "ch3", "synth04" = "synth4")."""
    s = stem.strip().lower()
    for _ in range(3):
        s = re.sub(r"\.(ana|d\d{1,3}|a\d{1,3}|txt)$", "", s)
    s = re.sub(r"\s*\(\d+\)$", "", s)
    s = re.sub(r"^(copy of |copy_of_)", "", s)
    s = re.sub(r"[ _.-]*(copy\d*|ana|analysis|edited|final|corrected)$", "", s)
    s = re.sub(r"[^0-9a-z]+", "", s)
    s = re.sub(r"(?<![0-9])0+(?=[0-9])", "", s)
    return s


def simple_key(stem: str) -> str:
    return stem.strip().lower().rstrip("_ ").strip()


# ============================================================================ files

def read_binary_header(path: str):
    with open(path, "rb") as f:
        lines = [f.readline() for _ in range(3)]
        off = f.tell()
    payload = os.path.getsize(path) - off
    return [ln.decode("latin-1", errors="replace").strip()[:200] for ln in lines], off, payload // 4, payload % 4


def signal_stats(path: str, offset: int):
    if np is None:
        return {}
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            v = np.fromfile(f, dtype="<f4")
    except (OSError, ValueError):
        return {"read_error": True}
    if len(v) == 0:
        return {"n": 0}
    fin = np.isfinite(v)
    vf = v[fin]
    out = {"n": int(len(v)), "nan_or_inf": int((~fin).sum())}
    if len(vf) == 0:
        return out
    out.update(min=float(vf.min()), max=float(vf.max()), std=float(vf.std()))
    if out["max"] > out["min"]:
        tol = 1e-6 * max(1.0, abs(out["max"]), abs(out["min"]))
        out["at_rail_frac"] = float(((vf >= out["max"] - tol) | (vf <= out["min"] + tol)).mean())
    w = 10 * FS
    k = len(vf) // w
    if k:
        out["dead_frac"] = float((vf[:k * w].reshape(k, w).std(axis=1) < 1e-4).mean())
    return out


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
    info = {"encoding": "", "rows": 0, "bad_lines": 0, "codes": {}, "last_time": None, "end_marker": None,
            "end_time": None, "non_monotonic": 0, "unknown_codes": [], "rule_issues": [], "parse_error": "",
            "content_hash": ""}
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        info["parse_error"] = str(exc)
        return info
    text, info["encoding"] = decode_text(raw)
    rows = []
    for line in text.replace("\x00", "").replace("﻿", "").splitlines():
        parts = line.replace(";", "\t").split()
        if not parts:
            continue
        try:
            rows.append((int(float(parts[0].replace(",", "."))), float(parts[1].replace(",", "."))))
        except (ValueError, IndexError):
            info["bad_lines"] += 1
    info["rows"] = len(rows)
    if not rows:
        info["parse_error"] = "no readable rows"
        return info
    info["codes"] = {str(k): v for k, v in sorted(Counter(c for c, _ in rows).items())}
    info["last_time"] = max(t for _, t in rows)
    times = [t for _, t in rows]
    info["non_monotonic"] = sum(1 for a, b in zip(times, times[1:]) if b < a)
    info["unknown_codes"] = sorted({c for c, _ in rows if c not in CODE_NAMES})
    ends = [(c, t) for c, t in rows if c in END_CODES]
    if ends:
        info["end_marker"], info["end_time"] = ends[-1]
    seq = [c for c, _ in rows if c not in (9, 10)]
    issues = []
    if seq and seq[0] != 1:
        issues.append(f"starts with {CODE_NAMES.get(seq[0], seq[0])}")
    for k, c in enumerate(seq):
        nxt = seq[k + 1] if k + 1 < len(seq) else None
        prv = seq[k - 1] if k else None
        if c == 1 and nxt is not None and nxt not in (2, 12, 99):
            issues.append(f"NP→{CODE_NAMES.get(nxt, nxt)}")
        if c == 5 and prv not in (4, 5):
            issues.append(f"{CODE_NAMES.get(prv, prv)}→E2")
        if c in (6, 7, 8) and prv != 2:
            issues.append(f"{CODE_NAMES.get(prv, prv)}→{CODE_NAMES[c]}")
    if not ends:
        issues.append("no end marker")
    info["rule_issues"] = issues
    info["content_hash"] = hashlib.sha256("\n".join(f"{c}\t{t:.2f}" for c, t in rows).encode()).hexdigest()[:16]
    return info


# ============================================================================ scan

def walk(roots, say):
    files = []
    for root in roots:
        root = os.path.abspath(root)
        for d, subdirs, names in os.walk(root):
            subdirs[:] = sorted(s for s in subdirs if s not in SKIP_DIRS and not s.startswith("."))
            for n in sorted(names):
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, root)
                top = rel.split(os.sep)[0] if os.sep in rel else "."
                top = re.sub(r"[ _-]+ana$", "", top, flags=re.I) or top     # <dataset>_ANA belongs to <dataset>
                files.append({"root": root, "path": p, "rel": rel, "dir": d, "rel_dir": os.path.dirname(rel),
                              "dataset": top, "name": n,
                              "ext": os.path.splitext(n)[1], "size": st.st_size,
                              "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                              "kind": classify(n)})
        say(f"  {root}: {sum(1 for f in files if f['root'] == root)} files")
    return files


def build(roots, do_hash=True, do_stats=True, say=print):
    t0 = time.time()
    say(f"Scanning {len(roots)} folder(s)…")
    files = walk(roots, say)

    # ---------------- recordings
    groups = defaultdict(list)
    ascii_copies = defaultdict(list)
    for f in files:
        if f["kind"] in ("signal_binary", "signal_ascii"):
            groups[(f["dir"], os.path.splitext(f["name"])[0])].append(f)
    # A recording may exist both as binary .D0x and as an ASCII export .A0x: keep the
    # binary files as the recording and note the ASCII copy.
    for key, fs in list(groups.items()):
        kinds = {x["kind"] for x in fs}
        if kinds == {"signal_binary", "signal_ascii"}:
            ascii_copies[key] = [x for x in fs if x["kind"] == "signal_ascii"]
            groups[key] = [x for x in fs if x["kind"] == "signal_binary"]
    recs = []
    for n_done, ((d, stem), fs) in enumerate(sorted(groups.items())):
        fs.sort(key=lambda x: int(HOUR_RE.match(x["ext"]).group(2)))
        hours = [int(HOUR_RE.match(x["ext"]).group(2)) for x in fs]
        base, ch = split_channel(stem)
        f0 = fs[0]
        r = {"id": f"R{len(recs) + 1:04d}", "root": f0["root"], "dataset": f0["dataset"], "dir": d,
             "rel_dir": f0["rel_dir"], "stem": stem, "base": base, "channel": ch,
             "format": "ascii" if f0["kind"] == "signal_ascii" else "binary", "hours": hours,
             "missing_hours": sorted(set(range(1, max(hours) + 1)) - set(hours)), "size": sum(x["size"] for x in fs),
             "duration_s": 0.0, "header": [], "flags": [], "annotation": None, "pair_reason": "", "identical_to": [],
             "ascii_export": len(ascii_copies.get((d, stem), []))}
        total, stats, hasher = 0, [], hashlib.sha256()
        for x in fs:
            if x["kind"] == "signal_binary":
                hdr, off, n, rem = read_binary_header(x["path"])
                r["header"] = r["header"] or hdr
                total += n
                if rem:
                    r["flags"].append(f"{x['name']}: size not a whole number of samples")
                if n > HOUR_SAMPLES * 1.02:
                    r["flags"].append(f"{x['name']} is {n / FS / 60:.0f} min long (check sampling rate)")
                if do_stats and np is not None:
                    s = signal_stats(x["path"], off)
                    s["file"] = x["name"]
                    stats.append(s)
            else:
                try:
                    with open(x["path"], "rb") as fh:
                        total += sum(1 for _ in fh)
                except OSError:
                    pass
            if do_hash:
                try:
                    hasher.update(sha256_file(x["path"]).encode())
                except OSError:
                    hasher.update(x["name"].encode())
            else:
                hasher.update(f"{x['name']}:{x['size']}".encode())
        r["duration_s"] = round(total / FS, 1)
        r["content_hash"] = hasher.hexdigest()[:16]
        if r["missing_hours"]:
            r["flags"].append("missing hour file(s) " + ", ".join(f"{h:02d}" for h in r["missing_hours"]))
        if stats:
            dead = [s["file"] for s in stats if s.get("dead_frac", 0) > 0.5 or s.get("std", 1) < 1e-4]
            rail = [s["file"] for s in stats if s.get("at_rail_frac", 0) > 0.05]
            nans = sum(s.get("nan_or_inf", 0) for s in stats)
            r["dead_hours"], r["clipped_hours"] = dead, rail
            if dead:
                r["flags"].append(f"flat signal in {len(dead)}/{len(stats)} hour file(s)")
            if rail:
                r["flags"].append(f"clipped (>5% at rail) in {len(rail)}/{len(stats)} hour file(s)")
            if nans:
                r["flags"].append(f"{nans} NaN/inf samples")
        recs.append(r)
        if (n_done + 1) % 200 == 0:
            say(f"  read {n_done + 1}/{len(groups)} recordings")
    say(f"  {len(recs)} recordings")

    # ---------------- annotations
    anas = []
    for f in files:
        if f["kind"] not in ("annotation", "pred_annotation"):
            continue
        stem = os.path.splitext(f["name"])[0]
        base, ch = split_channel(re.sub(r"(\.(d|a)\d{1,3})+$", "", stem, flags=re.I))
        a = {"id": f"A{len(anas) + 1:04d}", "root": f["root"], "dataset": f["dataset"], "dir": f["dir"],
             "rel_dir": f["rel_dir"], "file": f["name"], "stem": stem, "base": base, "channel": ch,
             "is_prediction": f["kind"] == "pred_annotation", "mtime": f["mtime"], "recording": None,
             "pair_reason": "", "warnings": [], **parse_ana(f["path"])}
        anas.append(a)
    say(f"  {len(anas)} annotation files")

    pair(recs, anas)
    check_pairs(recs, anas)
    sessions = build_sessions(recs, anas)

    # identical copies (same signal content in several places)
    by_hash = defaultdict(list)
    for r in recs:
        by_hash[r["content_hash"]].append(r)
    for g in by_hash.values():
        if len(g) > 1:
            for r in g:
                r["identical_to"] = [os.path.join(x["rel_dir"], x["stem"]) for x in g if x is not r]
    other = [f for f in files if f["kind"] not in ("signal_binary", "signal_ascii", "annotation", "pred_annotation")]
    say(f"Done in {time.time() - t0:.1f} s")
    return {"meta": {"tool": "epg_inventory.py", "version": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
                     "roots": [os.path.abspath(r) for r in roots], "python": sys.version.split()[0],
                     "numpy": np is not None, "hashed": do_hash, "signal_stats": bool(do_stats and np is not None)},
            "recordings": recs, "annotations": anas, "sessions": sessions,
            "other_files": [{"rel": f["rel"], "kind": f["kind"], "size": f["size"]} for f in other],
            "n_files": len(files)}


# ============================================================================ pairing

def _folder_bonus(ana_dir: str, rec_dir: str) -> float:
    """Evidence from folder layout: same folder, <X>_ANA next to X, or annotations
    folder whose name shares words with the recording folder path."""
    if os.path.normcase(ana_dir) == os.path.normcase(rec_dir):
        return 1.0
    a_parent, a_name = os.path.split(ana_dir)
    m = re.match(r"^(.*?)[ _-]*ana$", a_name, re.I)
    if m:
        target = os.path.normcase(os.path.join(a_parent, m.group(1)))
        if os.path.normcase(rec_dir).startswith(target):
            return 1.0
    return 0.0


def pair(recs, anas):
    by_ds = defaultdict(list)
    for r in recs:
        by_ds[(r["root"], r["dataset"])].append(r)
    taken = {}

    def link(a, r, reason, kind):
        a["recording"], a["pair_reason"], a["pair_kind"] = r["id"], reason, kind
        r["annotation"], r["pair_reason"], r["pair_kind"] = a["id"], reason, kind
        taken[r["id"]] = a["id"]

    manual = [a for a in anas if not a["is_prediction"]]

    # step 1: same name (case-insensitive, trailing _ ignored); prefer the copy whose folder fits
    for a in manual:
        cands = [r for r in by_ds[(a["root"], a["dataset"])] if simple_key(r["stem"]) == simple_key(a["stem"])
                 and r["id"] not in taken]
        if not cands:
            continue
        cands.sort(key=lambda r: (-_folder_bonus(a["dir"], r["dir"]),
                                  -len(name_words(os.path.basename(r["dir"])) & name_words(r["base"])),
                                  len(os.path.relpath(r["dir"], a["dir"]))))
        r = cands[0]
        if a["stem"] == r["stem"]:
            why = "same name"
        elif a["stem"].lower() == r["stem"].lower():
            why = "same name (different capitalisation)"
        else:
            why = "same name (trailing underscore)"
        link(a, r, why, "name")
        if len(cands) > 1:
            others = ", ".join(os.path.join(x["rel_dir"]) for x in cands[1:])
            a["warnings"].append(f"this recording name exists in {len(cands)} folders; paired with the copy in "
                                 f"{r['rel_dir']} (other: {others})")

    # step 1b: same name after normalising (copy markers, _ANA suffix, separators, leading zeros)
    for a in manual:
        if a["recording"] is not None:
            continue
        key = normalized_key(a["stem"])
        cands = [r for r in by_ds[(a["root"], a["dataset"])] if r["id"] not in taken and normalized_key(r["stem"]) == key]
        if len(cands) == 1:
            link(a, cands[0], "same name after normalising (separators, leading zeros, copy/_ANA suffixes)", "normalized")
        elif len(cands) > 1:
            a["warnings"].append(f"{len(cands)} recordings match this name after normalising; not paired automatically")

    # step 2: session-level pairing for the rest
    rest = [a for a in manual if a["recording"] is None]
    ana_groups = defaultdict(list)
    for a in rest:
        ana_groups[(a["root"], a["dataset"], a["dir"], a["base"].lower())].append(a)
    for (root, ds, adir, _), group in sorted(ana_groups.items()):
        rep = group[0]
        a_dates = parse_dates(rep["base"])
        a_words = name_words(rep["base"])
        a_zt = zt_of(rep["base"])
        sessions = defaultdict(list)
        for r in by_ds[(root, ds)]:
            sessions[(r["dir"], r["base"].lower())].append(r)
        scored = []
        for (rdir, _), srecs in sessions.items():
            r0 = srecs[0]
            r_dates = session_dates(r0)
            r_words = name_words(r0["base"]) | name_words(os.path.basename(rdir))
            if a_dates and r_dates and not dates_agree(a_dates, r_dates):
                continue
            chans = {r["channel"]: r for r in srecs}
            need = {a["channel"] for a in group}
            covered = sum(1 for c in need if c in chans and chans[c]["id"] not in taken)
            if covered == 0:
                continue
            shared = a_words & r_words
            jacc = len(shared) / max(1, len(a_words | (name_words(r0["base"]))))
            score = (3.0 if (a_dates and r_dates) else 0.0) + 2.0 * jacc + _folder_bonus(adir, rdir) \
                + covered / len(need)
            if not a_dates and not shared:
                continue                                    # no evidence at all
            scored.append((score, rdir, srecs, chans, shared, r_dates))
        if not scored:
            continue
        scored.sort(key=lambda x: -x[0])
        best = scored[0]
        ambiguous = len(scored) > 1 and scored[1][0] >= best[0] - 0.25
        score, rdir, srecs, chans, shared, r_dates = best
        bits = []
        if a_dates and r_dates:
            bits.append(f"date {date_text(a_dates & r_dates or a_dates)}")
        if shared:
            bits.append("words " + "+".join(sorted(shared)))
        if _folder_bonus(adir, rdir):
            bits.append("folder")
        reason = f"same session ({', '.join(bits)}) and channel"
        for a in group:
            r = chans.get(a["channel"])
            if r is None or r["id"] in taken:
                continue
            link(a, r, reason, "session")
            r_zt = zt_of(r["base"]) if zt_of(r["base"]) is not None else zt_of(os.path.basename(r["dir"]))
            if a_zt is not None and r_zt is not None and a_zt != r_zt:
                a["warnings"].append(f"ZT/CT differs: annotation says {a_zt}, recording says {r_zt}")
            if ambiguous:
                alt = scored[1][2][0]
                a["warnings"].append(f"another session fits almost as well: {os.path.join(alt['rel_dir'], alt['base'])}")

    # suggestions for annotations still unpaired (never paired automatically)
    for a in manual:
        if a["recording"] is not None:
            continue
        import difflib
        a_words, a_dates = name_words(a["base"]), parse_dates(a["base"])
        akey = normalized_key(a["stem"])
        sugg = []
        for r in by_ds[(a["root"], a["dataset"])]:
            if a["channel"] is not None and r["channel"] != a["channel"]:
                continue
            w = len(a_words & name_words(r["base"]))
            d = bool(a_dates and dates_agree(a_dates, session_dates(r)))
            sim = difflib.SequenceMatcher(None, akey, normalized_key(r["stem"])).ratio()
            if w or d or sim >= 0.75:
                sugg.append((d, round(sim, 2), r["id"] not in taken, w, r))
        sugg.sort(key=lambda x: (-x[0], -x[2], -x[1], -x[3]))
        sugg = [(d, w, free, r) for d, _, free, w, r in sugg]
        a["suggestions"] = [f"{os.path.join(r['rel_dir'], r['stem'])}" + (" (already annotated)" if not free else "")
                            for _, _, free, r in sugg[:3]]


def check_pairs(recs, anas):
    rec_by_id = {r["id"]: r for r in recs}
    for a in anas:
        if not a["recording"]:
            continue
        r = rec_by_id[a["recording"]]
        end = a["end_time"] if a["end_time"] is not None else a["last_time"]
        if end and r["duration_s"]:
            delta = end - r["duration_s"]
            a["end_minus_length_s"] = round(delta, 1)
            if delta > 60:
                a["warnings"].append(f"annotation runs {delta / 60:.0f} min past the end of the recording")
            elif delta < -600:
                a["warnings"].append(f"annotation ends {-delta / 60:.0f} min before the recording does")
    per_dir = defaultdict(set)
    for r in recs:
        per_dir[r["dir"]].add(r["base"].lower())
    sess = defaultdict(list)
    for r in recs:
        sess[(r["dir"], r["base"].lower())].append(r)
    for rs in sess.values():
        if len(rs) < 2:
            continue
        typical = Counter(len(r["hours"]) for r in rs).most_common(1)[0][0]
        for r in rs:
            if len(r["hours"]) != typical:
                r["flags"].append(f"{len(r['hours'])} hour files ({r['hours'][0]:02d}–{r['hours'][-1]:02d}); "
                                  f"other channels of this session have {typical}")
    for r in recs:
        msg = folder_date_conflict(r, len(per_dir[r["dir"]]))
        if msg and msg not in r["flags"]:
            r["flags"].append(msg)
    # would EPG Studio's loader (same folder, <folder>_ANA, ANA/ subfolder; exact name or trailing _) find it?
    for a in anas:
        if not a["recording"]:
            continue
        r = rec_by_id[a["recording"]]
        dirs = {os.path.normcase(x) for x in (r["dir"], r["dir"].rstrip("/\\") + "_ANA", os.path.join(r["dir"], "ANA"),
                                              os.path.join(r["dir"], "_ANA"))}
        a["epg_studio_finds"] = (os.path.normcase(a["dir"]) in dirs and simple_key(a["stem"]) == simple_key(r["stem"]))


def build_sessions(recs, anas):
    ana_by_id = {a["id"]: a for a in anas}
    groups = defaultdict(list)
    for r in recs:
        groups[(r["root"], r["dataset"], r["rel_dir"], r["base"])].append(r)
    sessions = []
    for (root, ds, rel_dir, base), rs in sorted(groups.items(), key=lambda kv: (kv[0][1].lower(), kv[0][2].lower(), kv[0][3].lower())):
        rs.sort(key=lambda r: (r["channel"] is None, r["channel"] or 0, r["stem"]))
        ana_bases = sorted({ana_by_id[r["annotation"]]["base"] for r in rs if r["annotation"]})
        kinds = Counter(r.get("pair_kind") for r in rs if r["annotation"])
        hours = Counter(len(r["hours"]) for r in rs)
        sessions.append({"root": root, "dataset": ds, "rel_dir": rel_dir, "base": base,
                         "channels": [r["channel"] for r in rs], "recordings": [r["id"] for r in rs],
                         "annotated": [r["channel"] for r in rs if r["annotation"]],
                         "unannotated": [r["channel"] for r in rs if not r["annotation"]],
                         "annotation_names": ana_bases, "by_name": kinds.get("name", 0), "by_session": kinds.get("session", 0),
                         "typical_hours": hours.most_common(1)[0][0],
                         "flagged": [r["channel"] for r in rs if r["flags"]]})
    return sessions


# ============================================================================ reports

def channel_grid(sess, rec_by_id):
    cells = []
    for rid in sess["recordings"]:
        r = rec_by_id[rid]
        label = f"{r['channel']}" if r["channel"] is not None else r["stem"]
        if r["annotation"]:
            mark = "✓" if r.get("pair_kind") == "name" else "≈"
        else:
            mark = "·"
        if r["flags"]:
            mark += "!"
        cells.append(f"{label}{mark}")
    return " ".join(cells)


def write_summary(path, inv):
    recs, anas, sessions = inv["recordings"], inv["annotations"], inv["sessions"]
    rec_by_id = {r["id"]: r for r in recs}
    ana_by_id = {a["id"]: a for a in anas}
    manual = [a for a in anas if not a["is_prediction"]]
    L = ["# EPG dataset inventory", "",
         f"{inv['meta']['created']} · epg_inventory.py {VERSION} · {inv['n_files']} files · "
         f"hashing {'on' if inv['meta']['hashed'] else 'off'} · signal checks {'on' if inv['meta']['signal_stats'] else 'off'}", ""]
    for r in inv["meta"]["roots"]:
        L.append(f"Scanned: `{r}`")
    L.append("")

    # ---------- overview
    L += ["## Overview", "",
          "| Dataset | Sessions | Recordings | Hours | .ANA | Paired by name | Paired by session | .ANA unpaired | Recordings without .ANA | Flagged recordings |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    dss = sorted({(r["root"], r["dataset"]) for r in recs} | {(a["root"], a["dataset"]) for a in manual},
                 key=lambda x: x[1].lower())
    tot = Counter()
    for root, ds in dss:
        rr = [r for r in recs if (r["root"], r["dataset"]) == (root, ds)]
        aa = [a for a in manual if (a["root"], a["dataset"]) == (root, ds)]
        row = Counter(sessions=sum(1 for s in sessions if (s["root"], s["dataset"]) == (root, ds)), recs=len(rr),
                      hours=sum(r["duration_s"] for r in rr) / 3600, anas=len(aa),
                      byname=sum(1 for a in aa if a.get("pair_kind") in ("name", "normalized")),
                      bysess=sum(1 for a in aa if a.get("pair_kind") == "session"),
                      unp=sum(1 for a in aa if not a["recording"]), noana=sum(1 for r in rr if not r["annotation"]),
                      flagged=sum(1 for r in rr if r["flags"]))
        tot.update(row)
        label = ds if len(inv["meta"]["roots"]) == 1 else f"{os.path.basename(root)}/{ds}"
        L.append(f"| {label} | {row['sessions']} | {row['recs']} | {row['hours']:.0f} | {row['anas']} | {row['byname']} | "
                 f"{row['bysess']} | {row['unp'] or ''} | {row['noana'] or ''} | {row['flagged'] or ''} |")
    L.append(f"| **Total** | {tot['sessions']} | {tot['recs']} | {tot['hours']:.0f} | {tot['anas']} | {tot['byname']} | "
             f"{tot['bysess']} | {tot['unp']} | {tot['noana']} | {tot['flagged']} |")
    L += ["", "*Paired by name*: identical names (ignoring case and trailing `_`). *Paired by session*: the .ANA name "
          "was written differently (e.g. `0zt_22-10-01-ch3` for `8hr_0zt_2022-10-01-ch3`) but its date, words and "
          "folder identify the recording session, and the channel number matches. Names that differ only in "
          "separators, leading zeros or `(1)`/`_ANA`/copy suffixes count as *by name* but are listed for renaming.", ""]

    nf = [a for a in manual if a["recording"] and not a.get("epg_studio_finds")]
    if nf:
        per = Counter(a["dataset"] for a in nf)
        L += [f"**EPG Studio:** {len(nf)} paired .ANA file(s) would not be found by EPG Studio's loader, which looks "
              "in the recording's folder, a `<folder>_ANA` folder next to it, or an `ANA` subfolder, by name: "
              + ", ".join(f"{k} {v}" for k, v in per.most_common()) + ". Renaming (below) and/or moving them next "
              "to their recordings fixes this.", ""]

    # ---------- things to fix
    fixes = [a for a in manual if a.get("pair_kind") in ("session", "normalized")]
    warn = [a for a in manual if a["warnings"]]
    unp = [a for a in manual if not a["recording"]]
    L += ["## To review", ""]
    if unp:
        L += [f"### .ANA files with no recording ({len(unp)})", "",
              "| .ANA | Closest recordings (same channel) |", "|---|---|"]
        for a in unp:
            L.append(f"| `{os.path.join(a['rel_dir'], a['file'])}` | {'; '.join(f'`{s}`' for s in a.get('suggestions', [])) or 'none found'} |")
        L.append("")
    if warn:
        L += [f"### Pairings with a warning ({len(warn)})", ""]
        by_msg = defaultdict(list)
        for a in warn:
            for w in a["warnings"]:
                key = re.sub(r"\d+ min", "N min", w)
                by_msg[key].append((a, w))
        for key, items in sorted(by_msg.items(), key=lambda kv: -len(kv[1])):
            L.append(f"- **{key}** ({len(items)})")
            for a, w in items[:12]:
                r = rec_by_id[a["recording"]]
                L.append(f"    - `{os.path.join(a['rel_dir'], a['file'])}` → `{os.path.join(r['rel_dir'], r['stem'])}`"
                         + (f": {w}" if w != key else ""))
            if len(items) > 12:
                L.append(f"    - … {len(items) - 12} more (annotations.csv)")
        L.append("")
    if fixes:
        L += [f"### Annotations to rename ({len(fixes)})", "",
              "Paired by session but named differently from their recording. Renaming them to the recording's "
              "name makes the pairing unambiguous for every tool. `fix_plan.csv` lists these as actions.", ""]
        grp = defaultdict(list)
        for a in fixes:
            r = rec_by_id[a["recording"]]
            grp[(a["rel_dir"], a["base"], r["rel_dir"], r["base"], a["pair_reason"])].append((a, r))
        L += ["| .ANA folder | .ANA name | Recording session | Channels | Why |", "|---|---|---|---|---|"]
        for (ad, ab, rd, rb, why), items in sorted(grp.items()):
            chs = ",".join(str(a["channel"]) for a, _ in sorted(items, key=lambda x: x[0]["channel"] or 0)
                           if a["channel"] is not None)
            L.append(f"| `{ad}` | `{ab}` | `{os.path.join(rd, rb)}` | {chs or '–'} | "
                     f"{why.replace('same session ', '').replace(' and channel', '')} |")
        L.append("")
    flagged_recs = [r for r in recs if r["flags"]]
    if flagged_recs:
        L += [f"### Recording flags ({len(flagged_recs)})", ""]
        by_flag = defaultdict(list)
        for r in flagged_recs:
            for f in r["flags"]:
                by_flag[re.sub(r"\d+/\d+", "N", re.sub(r"[\w .()-]+\.(D|A)\d+", "<file>", f))].append((r, f))
        for key, items in sorted(by_flag.items(), key=lambda kv: -len(kv[1])):
            L.append(f"- **{key}** ({len(items)})")
            for r, f in items[:10]:
                tag = " (annotated)" if r["annotation"] else " (no .ANA)"
                L.append(f"    - `{os.path.join(r['rel_dir'], r['stem'])}`{tag}: {f}")
            if len(items) > 10:
                L.append(f"    - … {len(items) - 10} more (recordings.csv)")
        L.append("")
    dup = [r for r in recs if r["identical_to"]]
    if dup and inv["meta"]["hashed"]:
        L += [f"### Identical recordings in more than one place ({len(dup)})", ""]
        seen = set()
        for r in dup:
            key = r["content_hash"]
            if key in seen:
                continue
            seen.add(key)
            L.append(f"- `{os.path.join(r['rel_dir'], r['stem'])}` = " + ", ".join(f"`{x}`" for x in r["identical_to"]))
        L.append("")
    names = defaultdict(list)
    for r in recs:
        names[(r["root"], r["dataset"], r["stem"].lower())].append(r)
    same_name = [v for v in names.values() if len(v) > 1 and len({r["content_hash"] for r in v}) > 1]
    if same_name:
        L += [f"### Different recordings with the same name ({len(same_name)})", "",
              "Same file name in different folders but different content: a clash waiting to happen.", ""]
        for v in same_name[:40]:
            L.append("- " + ", ".join(f"`{os.path.join(r['rel_dir'], r['stem'])}`" for r in v))
        L.append("")
    bad_ana = [a for a in manual if a["parse_error"] or a["non_monotonic"] or a["unknown_codes"]]
    if bad_ana:
        L += [f"### Unreadable or malformed .ANA ({len(bad_ana)})", ""]
        for a in bad_ana:
            bits = [a["parse_error"]] if a["parse_error"] else []
            if a["non_monotonic"]:
                bits.append(f"{a['non_monotonic']} times out of order")
            if a["unknown_codes"]:
                bits.append(f"unknown codes {a['unknown_codes']}")
            L.append(f"- `{os.path.join(a['rel_dir'], a['file'])}`: {'; '.join(bits)}")
        L.append("")
    rules = Counter()
    for a in manual:
        for i in a["rule_issues"]:
            rules[i] += 1
    n_rule = sum(1 for a in manual if a["rule_issues"])
    if n_rule:
        L += [f"### Annotation rule issues ({n_rule} files)", "",
              "DiscoEPG guidelines (pd subphases count as pd). Most common: " +
              ", ".join(f"{k} ×{v}" for k, v in rules.most_common(8)) + ". Per-file details in annotations.csv.", ""]

    # ---------- session grid
    L += ["## Sessions", "",
          "One line per acquisition session. Channels: **✓** annotated (same name) · **≈** annotated (paired by "
          "session) · **·** no annotation · **!** recording flagged (see Recording flags).", ""]
    cur = None
    for s in sessions:
        ds = s["dataset"] if len(inv["meta"]["roots"]) == 1 else f"{os.path.basename(s['root'])}/{s['dataset']}"
        if ds != cur:
            cur = ds
            ss = [x for x in sessions if x["dataset"] == s["dataset"] and x["root"] == s["root"]]
            n_ch = sum(len(x["channels"]) for x in ss)
            n_ann = sum(len(x["annotated"]) for x in ss)
            L += ["", f"### {ds}  ({len(ss)} sessions, {n_ann}/{n_ch} recordings annotated)", "",
                  "| Folder | Session | Channels | .ANA name(s) | Hours |", "|---|---|---|---|---|"]
        rel = s["rel_dir"][len(s["dataset"]):].lstrip("\\/") if s["rel_dir"].startswith(s["dataset"]) else s["rel_dir"]
        anames = ", ".join(f"`{n}`" for n in s["annotation_names"] if n.lower() != s["base"].lower())
        L.append(f"| {rel or '.'} | `{s['base']}` | {channel_grid(s, rec_by_id)} | {anames} | {s['typical_hours']} |")
    L.append("")
    n_ascii = sum(1 for r in recs if r.get("ascii_export"))
    if n_ascii:
        L += [f"{n_ascii} recording(s) also have an ASCII export (.A0x) next to the binary .D0x files; the binary "
              "files are used and the .A0x copies are listed as `ascii_export` in recordings.csv.", ""]
    other = Counter(f["kind"] for f in inv["other_files"])
    L += ["## Other files", "", ", ".join(f"{k}: {v}" for k, v in sorted(other.items())) or "none", ""]

    # ---------- full list of session pairings
    by_session = sorted((a for a in manual if a.get("pair_kind") == "session"),
                        key=lambda a: (a["dataset"], a["rel_dir"], a["file"]))
    L += [f"## Files paired by session ({len(by_session)})", "",
          "These .ANA files did not match a recording by name; they were paired by date, name words, folder "
          "and channel number instead.", ""]
    if by_session:
        L += ["| .ANA file | Paired recording |", "|---|---|"]
        for a in by_session:
            r = rec_by_id.get(a["recording"])
            rec = os.path.join(r["rel_dir"], r["stem"]) if r else "?"
            L.append(f"| `{os.path.join(a['rel_dir'], a['file'])}` | `{rec}` |")
    else:
        L.append("none")
    L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def write_tree(path, inv):
    """Compact tree: hourly files collapsed, sessions summarised."""
    rec_by_dir = defaultdict(list)
    for r in inv["recordings"]:
        rec_by_dir[r["dir"]].append(r)
    ana_by_dir = defaultdict(list)
    for a in inv["annotations"]:
        ana_by_dir[a["dir"]].append(a)
    with open(path, "w", encoding="utf-8") as out:
        for root in inv["meta"]["roots"]:
            out.write(f"{root}\n")
            for d, subdirs, _ in os.walk(root):
                subdirs[:] = sorted(s for s in subdirs if s not in SKIP_DIRS and not s.startswith("."))
                depth = 0 if d == root else os.path.relpath(d, root).count(os.sep) + 1
                ind = "    " * depth
                rs, aa = rec_by_dir.get(d, []), ana_by_dir.get(d, [])
                if d != root:
                    out.write(f"{'    ' * (depth - 1)}{os.path.basename(d)}/  [{len(rs)} recordings, {len(aa)} .ANA]\n")
                sess = defaultdict(list)
                for r in rs:
                    sess[r["base"]].append(r)
                for base, items in sorted(sess.items()):
                    chs = [r["channel"] for r in items if r["channel"] is not None]
                    hrs = Counter(len(r["hours"]) for r in items).most_common(1)[0][0]
                    ann = sum(1 for r in items if r["annotation"])
                    label = f"-ch{','.join(map(str, sorted(chs)))}" if chs else ""
                    out.write(f"{ind}  {base}{label}  ({hrs} h, {ann}/{len(items)} annotated)\n")
                asess = defaultdict(list)
                for a in aa:
                    asess[a["base"]].append(a)
                for base, items in sorted(asess.items()):
                    chs = sorted(a["channel"] for a in items if a["channel"] is not None)
                    out.write(f"{ind}  {base}" + (f"-ch{','.join(map(str, chs))}" if chs else "") + ".ANA\n")
            out.write("\n")


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("; ".join(map(str, v)) if isinstance(v, list) else
                            json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})


def write_fix_plan(path, inv):
    """Machine-readable list of suggested actions (nothing is applied)."""
    rec_by_id = {r["id"]: r for r in inv["recordings"]}
    rows = []
    for a in inv["annotations"]:
        if a["is_prediction"]:
            continue
        src = os.path.join(a["rel_dir"], a["file"])
        if not a["recording"]:
            rows.append({"action": "find_recording", "path": src, "suggested": "; ".join(a.get("suggestions", [])),
                         "reason": "no recording found"})
            continue
        r = rec_by_id[a["recording"]]
        if a.get("pair_kind") == "session" or a["stem"] != r["stem"]:
            rows.append({"action": "rename_annotation", "path": src,
                         "suggested": os.path.join(a["rel_dir"], r["stem"] + os.path.splitext(a["file"])[1]),
                         "recording": os.path.join(r["rel_dir"], r["stem"]), "reason": a["pair_reason"]})
        for w in a["warnings"]:
            rows.append({"action": "check", "path": src, "recording": os.path.join(r["rel_dir"], r["stem"]), "reason": w})
    for r in inv["recordings"]:
        rp = os.path.join(r["rel_dir"], r["stem"])
        if not r["annotation"]:
            rows.append({"action": "annotate_or_exclude", "path": rp, "reason": "; ".join(r["flags"]) or "no annotation"})
        elif r["flags"]:
            rows.append({"action": "check", "path": rp, "reason": "; ".join(r["flags"])})
    write_csv(path, rows, ["action", "path", "suggested", "recording", "reason"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only inventory of Stylet+ EPG datasets.")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("-o", "--output")
    ap.add_argument("--no-hash", action="store_true", help="skip content hashing (faster; no duplicate detection)")
    ap.add_argument("--no-signal-stats", action="store_true", help="skip flat/clipped signal checks")
    args = ap.parse_args(argv)
    roots = []
    for p in args.paths:
        if not os.path.isdir(p):
            ap.error(f"not a folder: {p}")
        roots.append(os.path.abspath(p))
    out = os.path.abspath(args.output or f"epg_inventory_{datetime.now():%Y%m%d_%H%M%S}")
    for r in roots:
        if out == r or out.startswith(r.rstrip(os.sep) + os.sep):
            ap.error("the output folder must be outside the scanned folders")
    os.makedirs(out, exist_ok=True)
    inv = build(roots, do_hash=not args.no_hash, do_stats=not args.no_signal_stats)
    write_summary(os.path.join(out, "summary.md"), inv)
    write_tree(os.path.join(out, "tree.txt"), inv)
    write_fix_plan(os.path.join(out, "fix_plan.csv"), inv)
    write_csv(os.path.join(out, "recordings.csv"), inv["recordings"],
              ["id", "dataset", "rel_dir", "stem", "base", "channel", "format", "ascii_export", "hours", "missing_hours", "duration_s",
               "annotation", "pair_kind", "pair_reason", "flags", "identical_to", "content_hash", "header"])
    write_csv(os.path.join(out, "annotations.csv"), inv["annotations"],
              ["id", "dataset", "rel_dir", "file", "base", "channel", "is_prediction", "recording", "pair_kind",
               "pair_reason", "epg_studio_finds", "warnings", "suggestions", "end_minus_length_s", "rows", "codes", "end_marker", "end_time",
               "rule_issues", "parse_error", "encoding", "mtime", "content_hash"])
    write_csv(os.path.join(out, "sessions.csv"), inv["sessions"],
              ["dataset", "rel_dir", "base", "channels", "annotated", "unannotated", "annotation_names", "by_name",
               "by_session", "typical_hours", "flagged"])
    with open(os.path.join(out, "inventory.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=1, default=str)
    zp = shutil.make_archive(out, "zip", out)
    print(f"\nReport: {out}\n  summary.md  (start here)   fix_plan.csv   sessions.csv   recordings.csv   annotations.csv"
          f"   tree.txt   inventory.json\nZip to share: {zp}")


if __name__ == "__main__":
    main()