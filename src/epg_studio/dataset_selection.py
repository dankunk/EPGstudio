"""Pure in-memory dataset/recording selection and stratified splitting (no Qt deps)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .epg_io import Recording

_CH_SUFFIX_RE = re.compile(r"[-_]?ch\d+$", re.IGNORECASE)


@dataclass
class DatasetFilter:
    include_datasets: Optional[List[str]] = None
    exclude_datasets: Optional[List[str]] = None
    include_names: Optional[Set[str]] = None
    exclude_names: Optional[Set[str]] = None
    include_uids: Optional[Set[str]] = None
    exclude_uids: Optional[Set[str]] = None
    root: Optional[str] = None
    roots: Optional[Sequence[str]] = None


def _primary_path(rec: Recording) -> Optional[str]:
    if getattr(rec, "signal_paths", None):
        return rec.signal_paths[0]
    if getattr(rec, "ana_path", None):
        return rec.ana_path
    return None


def _dir_parts(path: Optional[str]) -> List[str]:
    if not path:
        return []
    d = os.path.dirname(os.path.abspath(path))
    _, tail = os.path.splitdrive(d)
    return [p for p in tail.replace("\\", "/").split("/") if p]


def _rec_stem(rec: Recording) -> str:
    p = _primary_path(rec)
    if p:
        return os.path.splitext(os.path.basename(p))[0]
    name = getattr(rec, "name", "") or ""
    return name.rsplit("/", 1)[-1]


def _candidate_roots(root: Optional[str] = None, roots: Optional[Sequence[str]] = None) -> List[str]:
    raw: List[str] = []
    if root:
        raw.append(str(root))
    if roots:
        raw.extend(str(r) for r in roots if r)
    seen: Set[str] = set()
    out: List[str] = []
    for r in raw:
        abs_r = os.path.abspath(r)
        norm = os.path.normcase(abs_r)
        if norm not in seen:
            seen.add(norm)
            out.append(abs_r)
    out.sort(key=len, reverse=True)
    return out


def _dataset_and_subparts(
    rec: Recording,
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str]]:
    p = _primary_path(rec)
    if p:
        abs_dir = os.path.dirname(os.path.abspath(p))
        norm_dir = os.path.normcase(abs_dir)
        for abs_root in _candidate_roots(root=root, roots=roots):
            norm_root = os.path.normcase(abs_root)
            try:
                if os.path.commonpath([norm_dir, norm_root]) == norm_root:
                    rel = os.path.relpath(abs_dir, abs_root)
                    rel_parts = [x for x in rel.replace("\\", "/").split("/") if x and x != "."]
                    if rel_parts:
                        return rel_parts[0], rel_parts[1:]
                    return os.path.basename(abs_root) or "default", []
            except ValueError:
                continue

        parts = _dir_parts(p)
        if parts:
            return parts[-1], []

    name = getattr(rec, "name", "") or ""
    if "/" in name:
        top = name.split("/", 1)[0]
        return top or "default", []
    return "default", []


def dataset_group_for(
    rec: Recording,
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> str:
    """Return the logical dataset group name for ``rec`` (in-memory path inference)."""
    grp, _ = _dataset_and_subparts(rec, root=root, roots=roots)
    return grp


def filter_recordings(recordings: Sequence[Recording], flt: Optional[DatasetFilter]) -> List[Recording]:
    """Filter ``recordings`` purely in memory without touching disk."""
    recs = list(recordings)
    if flt is None:
        return recs

    inc_ds = {str(s).strip().lower() for s in flt.include_datasets if str(s).strip()} if flt.include_datasets is not None else None
    exc_ds = {str(s).strip().lower() for s in flt.exclude_datasets if str(s).strip()} if flt.exclude_datasets is not None else set()
    inc_nm = {str(s).strip().lower() for s in flt.include_names if str(s).strip()} if flt.include_names is not None else None
    exc_nm = {str(s).strip().lower() for s in flt.exclude_names if str(s).strip()} if flt.exclude_names is not None else set()
    inc_uid = {os.path.normcase(str(s)) for s in flt.include_uids} if flt.include_uids is not None else None
    exc_uid = {os.path.normcase(str(s)) for s in flt.exclude_uids} if flt.exclude_uids is not None else set()

    out: List[Recording] = []
    for rec in recs:
        grp = dataset_group_for(rec, root=flt.root, roots=flt.roots).lower()
        if inc_ds is not None and grp not in inc_ds:
            continue
        if grp in exc_ds:
            continue

        rec_name = (getattr(rec, "name", "") or "").lower()
        stem = _rec_stem(rec).lower()
        name_candidates = {rec_name, stem}
        if inc_nm is not None and not (name_candidates & inc_nm):
            continue
        if name_candidates & exc_nm:
            continue

        uid = os.path.normcase(getattr(rec, "uid", "") or "")
        if inc_uid is not None and uid not in inc_uid:
            continue
        if uid in exc_uid:
            continue

        out.append(rec)
    return out


def stratum_for(
    rec: Recording,
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> str:
    """Stratification key for ``rec`` (dataset group plus first subfolder, if any)."""
    grp, sub = _dataset_and_subparts(rec, root=root, roots=roots)
    return f"{grp}/{sub[0]}" if sub else grp


def split_key_for(
    rec: Recording,
    group_by: str = "recording",
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> str:
    """Grouping key so recordings sharing a key stay in the same split."""
    if group_by == "recording":
        return rec.uid
    if group_by != "session":
        raise ValueError(f"Unknown group_by={group_by!r}; expected 'recording' or 'session'")

    grp, sub = _dataset_and_subparts(rec, root=root, roots=roots)
    if sub:
        return f"{grp}/{'/'.join(sub)}"
    stem = _rec_stem(rec)
    sess = _CH_SUFFIX_RE.sub("", stem) or stem
    return f"{grp}/{sess}"


def train_val_test_split(
    recordings: Sequence[Recording],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    stratify: bool = True,
    group_by: str = "recording",
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> Tuple[List[Recording], List[Recording], List[Recording]]:
    """Deterministic recording- or session-level train/val/test split with zero leakage."""
    if val_fraction < 0.0 or test_fraction < 0.0 or val_fraction + test_fraction >= 1.0:
        raise ValueError(
            f"Invalid fractions val={val_fraction}, test={test_fraction}: both must be >= 0 and sum < 1.0"
        )
    recs = list(recordings)
    if not recs:
        return [], [], []

    groups: Dict[str, List[Recording]] = {}
    group_stratum: Dict[str, str] = {}
    for rec in recs:
        key = split_key_for(rec, group_by=group_by, root=root, roots=roots)
        if key not in groups:
            groups[key] = []
            group_stratum[key] = stratum_for(rec, root=root, roots=roots) if stratify else "all"
        groups[key].append(rec)

    by_stratum: Dict[str, List[str]] = {}
    for key in sorted(groups, key=lambda k: (group_stratum[k], k)):
        by_stratum.setdefault(group_stratum[key], []).append(key)

    rng = np.random.default_rng(seed)
    tr_keys: List[str] = []
    va_keys: List[str] = []
    te_keys: List[str] = []

    alloc: Dict[str, Tuple[List[str], List[str], List[str]]] = {}
    for st in sorted(by_stratum):
        keys = list(by_stratum[st])
        perm = [keys[int(i)] for i in rng.permutation(len(keys))]
        n = len(perm)
        if n == 1:
            alloc[st] = (perm, [], [])
            continue
        nv = int(round(n * val_fraction)) if val_fraction > 0.0 else 0
        nt = int(round(n * test_fraction)) if test_fraction > 0.0 else 0
        while nv + nt >= n:
            if nt >= nv and nt > 0:
                nt -= 1
            elif nv > 0:
                nv -= 1
            else:
                break
        te_part = perm[:nt]
        va_part = perm[nt:nt + nv]
        tr_part = perm[nt + nv:]
        alloc[st] = (tr_part, va_part, te_part)

    # Global non-empty val/test safeguard when total groups allow while keeping >= 1 train per stratum
    total_groups = len(groups)
    total_va = sum(len(v[1]) for v in alloc.values())
    total_te = sum(len(v[2]) for v in alloc.values())
    if val_fraction > 0.0 and total_va == 0 and total_groups >= 2:
        cand = max((st for st in alloc if len(alloc[st][0]) >= 2), key=lambda s: len(alloc[s][0]), default=None)
        if cand is not None:
            tr_p, va_p, te_p = alloc[cand]
            va_p.append(tr_p.pop(0))
    if test_fraction > 0.0 and total_te == 0 and total_groups >= 3:
        cand = max((st for st in alloc if len(alloc[st][0]) >= 2), key=lambda s: len(alloc[s][0]), default=None)
        if cand is not None:
            tr_p, va_p, te_p = alloc[cand]
            te_p.append(tr_p.pop(0))

    for st in sorted(alloc):
        tr_p, va_p, te_p = alloc[st]
        tr_keys.extend(tr_p)
        va_keys.extend(va_p)
        te_keys.extend(te_p)

    train_out = [r for k in tr_keys for r in groups[k]]
    val_out = [r for k in va_keys for r in groups[k]]
    test_out = [r for k in te_keys for r in groups[k]]
    return train_out, val_out, test_out


def summarize_groups(
    recordings: Sequence[Recording],
    root: Optional[str] = None,
    roots: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Return recording counts per logical dataset group."""
    counts: Dict[str, int] = {}
    for rec in recordings:
        grp = dataset_group_for(rec, root=root, roots=roots)
        counts[grp] = counts.get(grp, 0) + 1
    return dict(sorted(counts.items()))
