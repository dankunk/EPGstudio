import os
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple

# Standard Stylet+ Waveform Codes & Color Palette
WAVEFORM_SPECS: Dict[int, Dict[str, str]] = {
    1:  {"name": "NP",  "desc": "Non-probing", "color": "#9E9E9E", "key": "1"},
    2:  {"name": "C",   "desc": "Pathway phase", "color": "#42A5F5", "key": "2"},
    8:  {"name": "pd",  "desc": "Potential drop (intracellular)", "color": "#FFA726", "key": "8"},
    4:  {"name": "E1",  "desc": "Phloem salivation", "color": "#AB47BC", "key": "4"},
    5:  {"name": "E2",  "desc": "Phloem ingestion", "color": "#66BB6A", "key": "5"},
    6:  {"name": "F",   "desc": "Derailed stylet mechanics", "color": "#EF5350", "key": "6"},
    7:  {"name": "G",   "desc": "Xylem ingestion", "color": "#26C6DA", "key": "7"},
    12: {"name": "End", "desc": "End of recording", "color": "#FFFFFF", "key": "9"}
}

END_CODES = {12, 99}
NAME_TO_CODE = {v["name"].lower(): k for k, v in WAVEFORM_SPECS.items()}
CODE_TO_IDX = {1: 0, 2: 1, 8: 2, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
IDX_TO_CODE = {0: 1, 1: 2, 2: 8, 3: 4, 4: 5, 5: 6, 6: 7}

# Canonical allowed transitions (from_cls -> to_cls)
_ALLOWED_TRANS = np.array([
    # To: NP, C, pd, E1, E2, F, G
    [1,  1,  0,  0,  0,  0,  0],  # 0: NP
    [1,  1,  1,  1,  0,  1,  1],  # 1: C
    [0,  1,  1,  0,  0,  0,  0],  # 2: pd
    [1,  1,  0,  1,  1,  1,  0],  # 3: E1
    [1,  1,  0,  1,  1,  0,  0],  # 4: E2
    [1,  1,  0,  0,  0,  1,  0],  # 5: F
    [1,  1,  0,  0,  0,  0,  1],  # 6: G
], dtype=bool)

# Class-specific minimum bout duration multipliers relative to `min_duration_sec`
# Class 2 ('pd') is naturally brief (1.5s - 10s), whereas E2, G, F, E1, NP, C are sustained bouts
_CLASS_MIN_DUR_SCALE = {
    0: 4.0,  # NP: sustained non-probing
    1: 2.5,  # C: pathway phase
    2: 1.0,  # pd: brief intracellular puncture (kept sensitive!)
    3: 4.0,  # E1: phloem salivation
    4: 8.0,  # E2: sustained phloem ingestion
    5: 6.0,  # F: sustained derailed stylet mechanics
    6: 8.0,  # G: sustained xylem ingestion
}


@dataclass
class AnnotationPoint:
    """Represents a single point transition in a Stylet+ .ANA record."""
    code: int
    time_sec: float
    voltage: float = 0.0

    @property
    def label(self) -> str:
        if self.code == 3:
            return "pd"
        if self.code in END_CODES:
            return "End"
        return WAVEFORM_SPECS.get(self.code, {"name": f"Code_{self.code}"})["name"]


class EPGFileHandler:
    """Handles loading raw EPG signals (.D0x, .csv, .txt, .dat), hourly sequences, and Stylet+ .ANA files."""

    @staticmethod
    def get_hourly_sequence(filepath: str) -> Tuple[List[str], int, int]:
        dir_name = os.path.dirname(filepath) or "."
        base_name, ext = os.path.splitext(os.path.basename(filepath))
        m = re.match(r"^\.[dD](\d+)$", ext)
        if not m:
            return [filepath], 0, 1

        current_hour_num = int(m.group(1))
        pattern = re.compile(r"^" + re.escape(base_name) + r"\.[dD](\d+)$", re.IGNORECASE)

        matched: List[Tuple[int, str]] = []
        if os.path.isdir(dir_name):
            for fname in os.listdir(dir_name):
                pm = pattern.match(fname)
                if pm:
                    hr = int(pm.group(1))
                    matched.append((hr, os.path.join(dir_name, fname)))

        if not matched:
            return [filepath], 0, current_hour_num

        matched.sort(key=lambda x: x[0])
        sorted_paths = [p for _, p in matched]

        norm_target = os.path.normcase(os.path.abspath(filepath))
        curr_idx = 0
        for i, p in enumerate(sorted_paths):
            if os.path.normcase(os.path.abspath(p)) == norm_target:
                curr_idx = i
                break

        return sorted_paths, curr_idx, current_hour_num

    @staticmethod
    def _sanitize_voltage_array(v: np.ndarray, fs: int = 100) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        expected_hour_samples = 3600 * fs
        if len(v) > expected_hour_samples and (len(v) - expected_hour_samples) < 4096:
            v = v[-expected_hour_samples:]

        bad_mask = (~np.isfinite(v)) | (np.abs(v) > 1e5)
        if np.any(bad_mask):
            v = v.copy()
            v[bad_mask] = 0.0
        return v

    @staticmethod
    def load_signal(
        filepath: str,
        fs: int = 100,
        time_offset_sec: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        ext = os.path.splitext(filepath)[1].lower()

        if ext in [".csv", ".txt", ".asc", ".dat"]:
            df = pd.read_csv(filepath, sep=None, engine="python", header=None, comment="#")
            df = df.apply(pd.to_numeric, errors="coerce").dropna()
            if df.shape[1] >= 2:
                t = df.iloc[:, 0].to_numpy(dtype=np.float32) + float(time_offset_sec)
                v = EPGFileHandler._sanitize_voltage_array(df.iloc[:, 1].to_numpy(dtype=np.float32), fs=fs)
            else:
                v = EPGFileHandler._sanitize_voltage_array(df.iloc[:, 0].to_numpy(dtype=np.float32), fs=fs)
                t = (np.arange(len(v), dtype=np.float32) / float(fs)) + float(time_offset_sec)
            return t, v

        elif re.match(r"^\.d\d+$", ext):
            with open(filepath, "rb") as f:
                raw_bytes = f.read()
            rem = len(raw_bytes) % 4
            raw_floats = np.frombuffer(raw_bytes[rem:], dtype="<f4").copy()
            v = EPGFileHandler._sanitize_voltage_array(raw_floats, fs=fs)
            t = (np.arange(len(v), dtype=np.float32) / float(fs)) + float(time_offset_sec)
            return t, v

        else:
            raise ValueError(f"Unsupported EPG file format: {ext}")

    @staticmethod
    def load_stitched_sequence(filepaths: List[str], fs: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        v_chunks = []
        for fpath in filepaths:
            _, v_part = EPGFileHandler.load_signal(fpath, fs=fs, time_offset_sec=0.0)
            v_chunks.append(v_part)
        if not v_chunks:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        v_full = np.concatenate(v_chunks)
        t_full = np.arange(len(v_full), dtype=np.float32) / float(fs)
        return t_full, v_full

    @staticmethod
    def deduplicate_consecutive_points(points: List[AnnotationPoint]) -> List[AnnotationPoint]:
        if not points:
            return []
        sorted_pts = sorted(points, key=lambda p: p.time_sec)
        cleaned: List[AnnotationPoint] = []
        for pt in sorted_pts:
            if pt.code in END_CODES:
                cleaned.append(pt)
                break
            if cleaned and cleaned[-1].code == pt.code:
                continue
            cleaned.append(pt)
        return cleaned

    @staticmethod
    def load_ana(filepath: str) -> List[AnnotationPoint]:
        with open(filepath, "rb") as f:
            raw_bytes = f.read()

        if raw_bytes.startswith(b"\xff\xfe") or raw_bytes.startswith(b"\xfe\xff"):
            text = raw_bytes.decode("utf-16", errors="ignore")
        elif b"\x00" in raw_bytes:
            text = raw_bytes.decode("utf-16-le", errors="ignore")
        elif raw_bytes.startswith(b"\xef\xbb\xbf"):
            text = raw_bytes.decode("utf-8-sig", errors="ignore")
        else:
            text = raw_bytes.decode("utf-8", errors="ignore")

        text = text.replace("\x00", "").replace("\ufeff", "")

        points: List[AnnotationPoint] = []
        for line in text.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue
            parts = clean_line.split()
            if len(parts) < 2:
                continue

            raw_code, raw_time = parts[0], parts[1]
            try:
                code = int(float(raw_code))
            except ValueError:
                code = NAME_TO_CODE.get(raw_code.lower(), -1)
                if code == -1:
                    continue

            if code == 3:
                code = 8
            elif code == 99:
                code = 12

            try:
                time_sec = float(raw_time.replace(",", "."))
                volt = float(parts[2].replace(",", ".")) if len(parts) >= 3 else 0.0
                points.append(AnnotationPoint(code=code, time_sec=time_sec, voltage=volt))
            except ValueError:
                continue

        return EPGFileHandler.deduplicate_consecutive_points(points)

    @staticmethod
    def save_ana(filepath: str, points: List[AnnotationPoint], end_time_sec: float) -> None:
        deduped = EPGFileHandler.deduplicate_consecutive_points(points)
        valid_pts = [p for p in deduped if p.code not in END_CODES]
        with open(filepath, "w", encoding="utf-8") as f:
            for pt in valid_pts:
                f.write(f"{pt.code}\t{pt.time_sec:.2f}\t{pt.voltage:.0f}\n")
            f.write(f"12\t{end_time_sec:.1f}\t0\n")

    @staticmethod
    def points_to_dense_labels(points: List[AnnotationPoint], n_samples: int, fs: int = 100) -> np.ndarray:
        dense = np.zeros(n_samples, dtype=np.int64)
        sorted_pts = sorted(points, key=lambda x: x.time_sec)
        for i, pt in enumerate(sorted_pts):
            if pt.code in END_CODES:
                break
            start_idx = max(0, int(round(pt.time_sec * fs)))
            end_sec = sorted_pts[i + 1].time_sec if (i + 1) < len(sorted_pts) else (n_samples / fs)
            end_idx = min(n_samples, int(round(end_sec * fs)))
            if end_idx > start_idx:
                cls_idx = CODE_TO_IDX.get(pt.code, 0)
                dense[start_idx:end_idx] = cls_idx
        return dense

    @staticmethod
    def _merge_adjacent_identical_runs(runs: List[List[int]]) -> List[List[int]]:
        if not runs:
            return []
        merged: List[List[int]] = [runs[0][:]]
        for r in runs[1:]:
            if r[0] == merged[-1][0]:
                merged[-1][2] = r[2]
            else:
                merged.append(r[:])
        return merged

    @staticmethod
    def consolidate_dense_predictions(
        dense: np.ndarray,
        fs: int = 100,
        min_duration_sec: float = 2.0
    ) -> np.ndarray:
        """
        Consolidates micro-fragmented predictions into biologically realistic bouts:
          - Keeps true 'pd' punctures (>= min_duration_sec, e.g. 2s) embedded in 'C'.
          - Absorbs brief flickers inside sustained states (E2, G, F, E1, NP, C) so
            multi-minute phloem/xylem bouts are never shattered into hundreds of fragments.
        """
        n_samples = len(dense)
        if n_samples == 0:
            return dense

        base_min_samples = max(1, int(round(min_duration_sec * fs)))

        change_indices = np.where(np.diff(dense, prepend=dense[0] - 1) != 0)[0]
        runs: List[List[int]] = []
        for i, start_idx in enumerate(change_indices):
            end_idx = int(change_indices[i + 1]) if (i + 1) < len(change_indices) else n_samples
            runs.append([int(dense[start_idx]), int(start_idx), end_idx])

        runs = EPGFileHandler._merge_adjacent_identical_runs(runs)

        # Pass 1: Sandwich Consolidation (X -> brief interruption Y -> X)
        # If a sustained state X (like E2, G, F, C, NP) is briefly interrupted by Y
        # (unless X is C and Y is a valid pd >= base_min_samples), merge Y into X.
        changed = True
        while changed and len(runs) >= 3:
            changed = False
            for i in range(1, len(runs) - 1):
                cls_i, s_i, e_i = runs[i]
                dur_i = e_i - s_i
                prev_cls, prev_s, prev_e = runs[i - 1]
                next_cls, next_s, next_e = runs[i + 1]

                # Never erase a valid potential drop ('pd' = 2) inside Pathway ('C' = 1)
                if prev_cls == 1 and next_cls == 1 and cls_i == 2 and dur_i >= base_min_samples:
                    continue

                # Class-specific threshold for sandwich absorption
                thresh = int(base_min_samples * _CLASS_MIN_DUR_SCALE.get(cls_i, 3.0))
                if prev_cls == next_cls and dur_i < thresh:
                    runs[i - 1][2] = next_e
                    del runs[i:i + 2]
                    runs = EPGFileHandler._merge_adjacent_identical_runs(runs)
                    changed = True
                    break

        # Pass 2: General Short-Segment Absorption
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for i in range(len(runs)):
                cls_i, s_i, e_i = runs[i]
                dur_samples = e_i - s_i
                req_samples = (
                    base_min_samples if cls_i == 2
                    else int(base_min_samples * min(3.0, _CLASS_MIN_DUR_SCALE.get(cls_i, 2.5)))
                )
                if dur_samples >= req_samples:
                    continue

                if i == 0:
                    runs[1][1] = s_i
                    runs.pop(0)
                    runs = EPGFileHandler._merge_adjacent_identical_runs(runs)
                    changed = True
                    break
                elif i == len(runs) - 1:
                    runs[-2][2] = e_i
                    runs.pop(-1)
                    runs = EPGFileHandler._merge_adjacent_identical_runs(runs)
                    changed = True
                    break
                else:
                    prev_cls = runs[i - 1][0]
                    next_cls = runs[i + 1][0]
                    if prev_cls == next_cls or _ALLOWED_TRANS[prev_cls, next_cls]:
                        runs[i - 1][2] = e_i
                        runs.pop(i)
                        runs = EPGFileHandler._merge_adjacent_identical_runs(runs)
                        changed = True
                        break

        out = np.zeros(n_samples, dtype=np.int64)
        for cls_idx, s_idx, e_idx in runs:
            out[s_idx:e_idx] = cls_idx
        return out

    @staticmethod
    def dense_labels_to_points(
        dense: np.ndarray,
        voltage: np.ndarray,
        fs: int = 100,
        min_duration_sec: float = 2.0,
        time_offset_sec: float = 0.0
    ) -> List[AnnotationPoint]:
        """
        Converts dense sample predictions into clean Stylet+ .ANA transition points
        after consolidating micro-fragmented bouts.
        """
        n_samples = len(dense)
        if n_samples == 0:
            return []

        consolidated = EPGFileHandler.consolidate_dense_predictions(
            dense, fs=fs, min_duration_sec=min_duration_sec
        )
        change_indices = np.where(np.diff(consolidated, prepend=consolidated[0] - 1) != 0)[0]

        points: List[AnnotationPoint] = []
        for start_idx in change_indices:
            cls_idx = int(consolidated[start_idx])
            code = IDX_TO_CODE.get(cls_idx, 1)
            if points and points[-1].code == code:
                continue
            t_sec = round((int(start_idx) / float(fs)) + float(time_offset_sec), 2)
            volt = float(voltage[min(len(voltage) - 1, max(0, int(start_idx)))])
            points.append(AnnotationPoint(code=code, time_sec=t_sec, voltage=volt))

        end_t = round((n_samples / float(fs)) + float(time_offset_sec), 1)
        points.append(AnnotationPoint(code=12, time_sec=end_t, voltage=0.0))
        return points