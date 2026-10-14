import os
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple

# Standard Stylet+ Waveform Codes & Color Palette
WAVEFORM_SPECS: Dict[int, Dict[str, str]] = {
    1: {"name": "NP", "desc": "Non-probing", "color": "#9E9E9E", "key": "1"},
    2: {"name": "C",  "desc": "Pathway phase", "color": "#42A5F5", "key": "2"},
    3: {"name": "pd", "desc": "Potential drop (intracellular)", "color": "#FFA726", "key": "3"},
    4: {"name": "E1", "desc": "Phloem salivation", "color": "#AB47BC", "key": "4"},
    5: {"name": "E2", "desc": "Phloem ingestion", "color": "#66BB6A", "key": "5"},
    6: {"name": "F",  "desc": "Derailed stylet mechanics", "color": "#EF5350", "key": "6"},
    7: {"name": "G",  "desc": "Xylem ingestion", "color": "#26C6DA", "key": "7"},
    99: {"name": "End", "desc": "End of recording", "color": "#FFFFFF", "key": "9"}
}

NAME_TO_CODE = {v["name"].lower(): k for k, v in WAVEFORM_SPECS.items()}
CODE_TO_IDX = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
IDX_TO_CODE = {v: k for k, v in CODE_TO_IDX.items()}


@dataclass
class AnnotationPoint:
    """Represents a single point transition in a Stylet+ .ANA record."""
    code: int
    time_sec: float
    voltage: float = 0.0

    @property
    def label(self) -> str:
        return WAVEFORM_SPECS.get(self.code, {"name": f"Code_{self.code}"})["name"]


class EPGFileHandler:
    """Handles loading raw EPG signals (.D0x, .csv, .txt, .dat), hourly sequences, and .ANA files."""

    @staticmethod
    def get_hourly_sequence(filepath: str) -> Tuple[List[str], int, int]:
        """
        Given a file like 'sample.D01', discovers all sibling hourly files ('sample.D01', 'sample.D02', ...)
        in the same folder sorted by hour number.
        Returns: (sorted_filepaths, current_index_in_list, hour_number_1_based)
        """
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
        """
        Cleans non-finite or extreme header-byte float artifacts from binary Stylet+ files
        so downsampling and STFT spectrograms never overflow.
        """
        v = np.asarray(v, dtype=np.float32)
        # If binary file had a header, trim leading samples so the recording matches standard 1-hour (360,000 samples)
        expected_hour_samples = 3600 * fs
        if len(v) > expected_hour_samples and (len(v) - expected_hour_samples) < 2048:
            v = v[-expected_hour_samples:]

        # Replace any NaN, Inf, or corrupt binary header floats (|v| > 100 mV) with 0.0
        bad_mask = (~np.isfinite(v)) | (np.abs(v) > 100.0)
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
        """
        Loads a single EPG signal file (.D01, .D02, ..., .csv, .txt, .dat).
        Returns (time_array_seconds, voltage_array_mV).
        """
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
            # Try ASCII numeric parse first
            try:
                df = pd.read_csv(filepath, sep=None, engine="python", header=None)
                df = df.apply(pd.to_numeric, errors="coerce").dropna()
                if len(df) > 100:
                    col = 1 if df.shape[1] >= 2 else 0
                    v = EPGFileHandler._sanitize_voltage_array(df.iloc[:, col].to_numpy(dtype=np.float32), fs=fs)
                    t = (np.arange(len(v), dtype=np.float32) / float(fs)) + float(time_offset_sec)
                    return t, v
            except Exception:
                pass

            # Binary Stylet+ file load
            with open(filepath, "rb") as f:
                raw_bytes = f.read()
            rem = len(raw_bytes) % 4
            raw_floats = np.frombuffer(raw_bytes[rem:], dtype=np.float32).copy()
            v = EPGFileHandler._sanitize_voltage_array(raw_floats, fs=fs)
            t = (np.arange(len(v), dtype=np.float32) / float(fs)) + float(time_offset_sec)
            return t, v

        else:
            raise ValueError(f"Unsupported EPG file format: {ext}")

    @staticmethod
    def load_ana(filepath: str) -> List[AnnotationPoint]:
        """Reads a Stylet+ .ANA file (supports numeric codes or string labels)."""
        points: List[AnnotationPoint] = []
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                raw_code, raw_time = parts[0], parts[1]
                try:
                    code = int(raw_code)
                except ValueError:
                    code = NAME_TO_CODE.get(raw_code.lower(), 1)
                try:
                    time_sec = float(raw_time.replace(",", "."))
                    volt = float(parts[2].replace(",", ".")) if len(parts) >= 3 else 0.0
                    points.append(AnnotationPoint(code=code, time_sec=time_sec, voltage=volt))
                except ValueError:
                    continue
        return sorted(points, key=lambda p: p.time_sec)

    @staticmethod
    def save_ana(filepath: str, points: List[AnnotationPoint], end_time_sec: float) -> None:
        """Writes annotations in standard Stylet+ tab-delimited .ANA format."""
        sorted_pts = sorted([p for p in points if p.code != 99], key=lambda x: x.time_sec)
        with open(filepath, "w", encoding="utf-8") as f:
            for pt in sorted_pts:
                f.write(f"{pt.code}\t{pt.time_sec:.2f}\t{pt.voltage:.3f}\n")
            f.write(f"99\t{end_time_sec:.2f}\t0.000\n")

    @staticmethod
    def points_to_dense_labels(points: List[AnnotationPoint], n_samples: int, fs: int = 100) -> np.ndarray:
        """Converts point-onset .ANA markers into a sample-by-sample dense class index array."""
        dense = np.zeros(n_samples, dtype=np.int64)
        sorted_pts = sorted(points, key=lambda x: x.time_sec)
        for i, pt in enumerate(sorted_pts):
            if pt.code == 99:
                break
            start_idx = max(0, int(round(pt.time_sec * fs)))
            end_sec = sorted_pts[i + 1].time_sec if (i + 1) < len(sorted_pts) else (n_samples / fs)
            end_idx = min(n_samples, int(round(end_sec * fs)))
            cls_idx = CODE_TO_IDX.get(pt.code, 0)
            dense[start_idx:end_idx] = cls_idx
        return dense

    @staticmethod
    def dense_labels_to_points(
        dense: np.ndarray,
        voltage: np.ndarray,
        fs: int = 100,
        min_duration_sec: float = 0.5,
        time_offset_sec: float = 0.0
    ) -> List[AnnotationPoint]:
        """Converts dense sample predictions back into clean Stylet+ .ANA transition points."""
        if len(dense) == 0:
            return []
        points: List[AnnotationPoint] = []
        change_indices = np.where(np.diff(dense, prepend=dense[0] - 1) != 0)[0]

        for idx in change_indices:
            t_sec = (idx / float(fs)) + float(time_offset_sec)
            code = IDX_TO_CODE.get(int(dense[idx]), 1)
            if points and (t_sec - points[-1].time_sec) < min_duration_sec:
                continue
            points.append(AnnotationPoint(code=code, time_sec=t_sec, voltage=float(voltage[idx])))

        end_t = (len(dense) / float(fs)) + float(time_offset_sec)
        points.append(AnnotationPoint(code=99, time_sec=end_t, voltage=0.0))
        return points