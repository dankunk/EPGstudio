"""Aphid feeding-variable calculation engine and CSV/XLSX exporters for EPGstudio.

Implements all 124 active EPG feeding-behavior variables from NPAC-EPGv v1.1
(Garzo et al., 2024; v1.1, 2025) together with 2 DiscoEPG extensions
(``d_2ndPr``, ``n_veryshortPr``), the Walker et al. (2024) truncated waveform
criterion (``Calculate_average`` / ``Calculate_median``), hierarchical pathway
``C`` enclosing potential drops (``pd`` / ``pd II-1/2/3``), ``D``/``P-pd`` and
``E1e`` support, exact discrete and cumulative hourly windowing, and tidy Long /
Wide (recordings-as-rows and variables-as-rows) export to ``.csv`` and ``.xlsx``.

ZERO Qt imports: safe for headless/CLI and background worker threads.

License & Attribution
---------------------
- **DiscoEPG (HySonLab/ML4Insects)** — **MIT License**, ``Copyright (c) 2024 HySonLab``.
  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files, to deal in the Software
  without restriction, including without limitation the rights to use, copy,
  modify, merge, publish, distribute, sublicense, and/or sell copies of the
  Software, subject to the above copyright notice and this permission notice.
  Citations:
  1. Dinh, Q. D., Kunk, D., Son Hy, T., Nalam, V., & Dao, P. D. (2025).
     Machine learning for automated electrical penetration graph analysis of
     aphid feeding behavior: Accelerating research on insect-plant
     interactions. *PLOS ONE*, 20(4): e0319484.
     https://doi.org/10.1371/journal.pone.0319484
  2. Quang Dinh, D., Kunk, D., Hy, T.-S., Vamsi, N., & Dao, P. D. (2026).
     DiscoEPG: A Python package for characterization of insect electrical
     penetration graph (EPG) signals. *Smart Agricultural Technology*, 13: 101874.
     https://doi.org/10.1016/j.atech.2026.101874

- **NPAC-EPGv (2024 / v1.1 2025)** — **Creative Commons Attribution 4.0 (CC BY 4.0)**
  (https://creativecommons.org/licenses/by/4.0/).
  Citation:
  Garzo, E., Álvarez, A. J., Moreno, A., Walker, G. P., Tjallingii, W. F., &
  Fereres, A. (2024). Novel program for automatic calculation of EPG variables.
  *Journal of Insect Science*, 24(3): 28.
  https://doi.org/10.1093/jisesa/ieae063

- **Truncated Waveform Criterion**:
  Walker, G. P., Fereres, A., & Tjallingii, W. F. (2024). Guidelines for
  conducting, analyzing, and interpreting electrical penetration graph (EPG)
  experiments on herbivorous piercing-sucking insects. *Entomologia
  Experimentalis et Applicata*, 172(7): 564-580.
  https://doi.org/10.1111/eea.13434

- **Foundational Workbook**:
  Sarria, E., Cid, M., Garzo, E., & Fereres, A. (2009). Excel workbook for
  automatic parameter calculation of EPG data. *Computers and Electronics in
  Agriculture*, 67(1-2): 35-42.
  https://doi.org/10.1016/j.compag.2009.02.006
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from . import epg_io
from .epg_io import AnnotationPoint, END_CODES, TRAIN_CONTINUE, check_rules, get_waveform

# ---------------------------------------------------------------------------
# Attribution & Constants
# ---------------------------------------------------------------------------

BRIEF_PROBE_LIMIT_SEC = 180.0       # < 3 min
VERY_SHORT_PROBE_LIMIT_SEC = 60.0   # < 1 min (DiscoEPG extra)
SUSTAINED_E2_LIMIT_SEC = 600.0      # > 10 min
EPS = 1e-12

ATTRIBUTION_ENTRIES: tuple[tuple[str, str], ...] = (
    (
        "DiscoEPG (MIT License)",
        "Copyright (c) 2024 HySonLab (https://github.com/HySonLab/ML4Insects). "
        "Dinh et al. (2025) PLOS ONE 20(4):e0319484; "
        "Quang Dinh et al. (2026) Smart Agricultural Technology 13:101874.",
    ),
    (
        "NPAC-EPGv v1.1 (CC BY 4.0)",
        "Garzo, E., Alvarez, A. J., Moreno, A., Walker, G. P., Tjallingii, W. F., & Fereres, A. (2024). "
        "Novel program for automatic calculation of EPG variables. J. Insect Sci. 24(3):28 "
        "(DOI: 10.1093/jisesa/ieae063; Workbook v1.1 2025). License: CC BY 4.0.",
    ),
    (
        "Truncated Waveform Criterion",
        "Walker, G. P., Fereres, A., & Tjallingii, W. F. (2024). "
        "Entomol. Exp. Appl. 172(7):564-580 (DOI: 10.1111/eea.13434).",
    ),
    (
        "Foundational Workbook",
        "Sarria, E., Cid, M., Garzo, E., & Fereres, A. (2009). "
        "Comput. Electron. Agric. 67(1-2):35-42 (DOI: 10.1016/j.compag.2009.02.006).",
    ),
)

CITATIONS_TEXT = "\n\n".join(f"{title}\n{body}" for title, body in ATTRIBUTION_ENTRIES)

_STANDARD_CODE_MAP: dict[int, str] = {
    1: "NP",
    2: "C",
    3: "E1e",
    4: "E1",
    5: "E2",
    6: "F",
    7: "G",
    8: "pd",
    9: "pd-II2",
    10: "pd-II3",
    11: "D",
}

_CANONICAL_WAVEFORM_ORDER: tuple[str, ...] = (
    "NP", "C", "pd", "pd-II2", "pd-II3", "F", "G", "D", "E1e", "E1", "E2"
)

_TEMPORAL_WAVEFORMS: tuple[str, ...] = ("Np", "C", "pd", "F", "G", "E1", "E2", "sE2")

CORE_TEMPORAL_VARIABLES: tuple[str, ...] = tuple(
    f"{stat}_{wf}"
    for wf in _TEMPORAL_WAVEFORMS
    for stat in ("n", "s", "a", "m")
)


# ---------------------------------------------------------------------------
# Public Dataclasses & Variable Registry
# ---------------------------------------------------------------------------

@dataclass
class AnnotationSource:
    """In-memory annotation input for one recording or track."""
    name: str
    points: list[AnnotationPoint]
    source_path: str | None = None
    fs: float = 100.0
    treatment: str | None = None
    dataset: str | None = None


@dataclass
class FeedingVarConfig:
    """Configuration controlling units, truncation, temporal windowing, and selection."""
    unit: Literal["min", "s"] = "min"
    use_truncated_criterion: bool = True
    temporal_mode: Literal["overall", "discrete", "cumulative"] = "overall"
    wide_orientation: Literal["recordings_as_rows", "variables_as_rows"] = "recordings_as_rows"
    selected_variables: list[str] | None = None
    include_disco_extras: bool = True


@dataclass(frozen=True)
class VariableDef:
    """Metadata descriptor for one feeding-behavior variable."""
    variable_code: str
    variable_id: int | None
    variable_name: str
    category: str
    unit: str
    formula_summary: str
    unit_kind: Literal["duration", "count", "percent", "ratio", "rate"] = "duration"
    disco_code: str | None = None
    temporal_supported: bool = False

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def unit_for(self, duration_unit: Literal["min", "s"]) -> str:
        if self.unit_kind == "duration":
            return duration_unit
        return self.unit


@dataclass
class FeedingResult:
    """Computed feeding-variable tables, warnings, and metadata."""
    long_df: pd.DataFrame
    wide_rows_df: pd.DataFrame
    wide_cols_df: pd.DataFrame
    warnings: list[str]
    config: FeedingVarConfig
    run_metadata: dict[str, Any] = field(default_factory=dict)


def _v(
    code: str,
    vid: int | None,
    name: str,
    category: str,
    unit_kind: Literal["duration", "count", "percent", "ratio", "rate"],
    formula: str,
    *,
    disco_code: str | None = None,
    temporal_supported: bool = False,
) -> VariableDef:
    unit_map = {
        "duration": "min",
        "count": "count",
        "percent": "%",
        "ratio": "ratio",
        "rate": "count/min",
    }
    return VariableDef(
        variable_code=code,
        variable_id=vid,
        variable_name=name,
        category=category,
        unit=unit_map[unit_kind],
        formula_summary=formula,
        unit_kind=unit_kind,
        disco_code=disco_code,
        temporal_supported=temporal_supported,
    )


VARIABLE_REGISTRY: list[VariableDef] = [
    # --- Non-sequential: Np (1..5) ---
    _v("n_Np", 1, "Number of non-probing periods", "Non-sequential: Np", "count", "count(Np)", disco_code="n_NP", temporal_supported=True),
    _v("a_Np", 2, "Average Np duration", "Non-sequential: Np", "duration", "sum(d_Np) / n_Np", disco_code="a_NP", temporal_supported=True),
    _v("m_Np", 3, "Median Np duration", "Non-sequential: Np", "duration", "median(d_Np)", disco_code="m_NP", temporal_supported=True),
    _v("s_Np", 4, "Total Np duration", "Non-sequential: Np", "duration", "sum(d_Np)", disco_code="s_NP", temporal_supported=True),
    _v("mx_Np", 5, "Maximum Np duration", "Non-sequential: Np", "duration", "max(d_Np)", disco_code="mx_NP"),
    # --- Non-sequential: Pr (6..10, 15 + Disco extras) ---
    _v("n_Pr", 6, "Number of probes", "Non-sequential: Pr", "count", "count(Pr)", disco_code="n_Pr"),
    _v("a_Pr", 7, "Average probe duration", "Non-sequential: Pr", "duration", "sum(d_Pr) / n_Pr", disco_code="a_Pr"),
    _v("m_Pr", 8, "Median probe duration", "Non-sequential: Pr", "duration", "median(d_Pr)", disco_code="m_Pr"),
    _v("s_Pr", 9, "Total probing duration", "Non-sequential: Pr", "duration", "sum(d_Pr)", disco_code="s_Pr"),
    _v("d_1Pr", 10, "Duration of 1st probe", "Non-sequential: Pr", "duration", "d_Pr[0]", disco_code="d_1stPr"),
    _v("d_2ndPr", None, "Duration of 2nd probe (DiscoEPG/Sarria)", "Non-sequential: Pr", "duration", "d_Pr[1] (NaN if n_Pr < 2)", disco_code="d_2ndPr"),
    # --- Non-sequential: C (11..14) ---
    _v("n_C", 11, "Number of pathway (C) bouts (enclosing pd)", "Non-sequential: C", "count", "count(C bouts enclosing pd)", disco_code="n_C", temporal_supported=True),
    _v("a_C", 12, "Average pathway (C) bout duration", "Non-sequential: C", "duration", "s_C / n_C", disco_code="a_C", temporal_supported=True),
    _v("m_C", 13, "Median pathway (C) bout duration", "Non-sequential: C", "duration", "median(d_C)", disco_code="m_C", temporal_supported=True),
    _v("s_C", 14, "Total pathway (C) duration (includes pd)", "Non-sequential: C", "duration", "sum(d_C enclosing pd)", disco_code="s_C", temporal_supported=True),
    # --- Brief / very short probes ---
    _v("n_bPr", 15, "Number of brief probes (< 3 min)", "Non-sequential: Pr", "count", "count(0 < d_Pr < 180 s)", disco_code="n_shortPr"),
    _v("n_veryshortPr", None, "Number of very short probes (< 1 min, DiscoEPG)", "Non-sequential: Pr", "count", "count(0 < d_Pr < 60 s)", disco_code="n_veryshortPr"),
    # --- Non-sequential: F (16..19) ---
    _v("n_F", 16, "Number of F periods", "Non-sequential: F", "count", "count(F)", disco_code="n_F", temporal_supported=True),
    _v("a_F", 17, "Average F duration", "Non-sequential: F", "duration", "mean(d_F) [Walker truncated if last=F]", disco_code="a_F", temporal_supported=True),
    _v("m_F", 18, "Median F duration", "Non-sequential: F", "duration", "median(d_F) [Walker truncated if last=F]", disco_code="m_F", temporal_supported=True),
    _v("s_F", 19, "Total F duration", "Non-sequential: F", "duration", "sum(d_F)", disco_code="s_F", temporal_supported=True),
    # --- Non-sequential: G (20..23) ---
    _v("n_G", 20, "Number of G periods", "Non-sequential: G", "count", "count(G)", disco_code="n_G", temporal_supported=True),
    _v("a_G", 21, "Average G duration", "Non-sequential: G", "duration", "mean(d_G) [Walker truncated if last=G]", disco_code="a_G", temporal_supported=True),
    _v("m_G", 22, "Median G duration", "Non-sequential: G", "duration", "median(d_G) [Walker truncated if last=G]", disco_code="m_G", temporal_supported=True),
    _v("s_G", 23, "Total G duration", "Non-sequential: G", "duration", "sum(d_G)", disco_code="s_G", temporal_supported=True),
    # --- Non-sequential: E1e (24..27) ---
    _v("n_E1e", 24, "Number of extracellular E1 (E1e) periods", "Non-sequential: E1e", "count", "count(E1e)", disco_code="n_E1e"),
    _v("a_E1e", 25, "Average E1e duration", "Non-sequential: E1e", "duration", "sum(d_E1e) / n_E1e", disco_code="a_E1e"),
    _v("m_E1e", 26, "Median E1e duration", "Non-sequential: E1e", "duration", "median(d_E1e)", disco_code="m_E1e"),
    _v("s_E1e", 27, "Total E1e duration", "Non-sequential: E1e", "duration", "sum(d_E1e)", disco_code="s_E1e"),
    # --- Non-sequential: D / P-pd (28, 125, 126, 29, 30) ---
    _v("n_D", 28, "Number of D / P-pd periods", "Non-sequential: D/P-pd", "count", "count(code 11)"),
    _v("a_D", 125, "Average D / P-pd duration", "Non-sequential: D/P-pd", "duration", "sum(d_11) / n_D"),
    _v("m_D", 126, "Median D / P-pd duration", "Non-sequential: D/P-pd", "duration", "median(d_11)"),
    _v("s_D", 29, "Total D / P-pd duration", "Non-sequential: D/P-pd", "duration", "sum(d_11)"),
    _v("n_sgD", 30, "Number of single D / P-pd (not followed by E1)", "Non-sequential: D/P-pd", "count", "count(code 11 where next != E1)"),
    # --- Non-sequential: Phloem / sgE1 / frE1 / E1 / E12 / E2 / sE2 (31..62, 117..119) ---
    _v("d_1st_E", 31, "Duration of 1st phloem phase", "Non-sequential: Phloem", "duration", "duration of 1st contiguous {E1, E2} bout", disco_code="d_1st_E"),
    _v("n_sgE1", 32, "Number of single E1 periods", "Non-sequential: sgE1", "count", "count(E1 where prev != E2 and next != E2)", disco_code="n_sgE1"),
    _v("a_sgE1", 33, "Average sgE1 duration", "Non-sequential: sgE1", "duration", "mean(d_sgE1) [Walker truncated if last=sgE1]", disco_code="a_sgE1"),
    _v("m_sgE1", 34, "Median sgE1 duration", "Non-sequential: sgE1", "duration", "median(d_sgE1) [Walker truncated if last=sgE1]", disco_code="m_sgE1"),
    _v("s_sgE1", 35, "Total sgE1 duration", "Non-sequential: sgE1", "duration", "sum(d_sgE1)", disco_code="s_sgE1"),
    _v("mx_sgE1", 36, "Maximum sgE1 duration", "Non-sequential: sgE1", "duration", "max(d_sgE1)", disco_code="mx_sgE1"),
    _v("n_frE1", 37, "Number of E1 fractions", "Non-sequential: frE1", "count", "count(E1 where prev == E2 or next == E2)", disco_code="n_frE1"),
    _v("a_frE1", 38, "Average frE1 duration", "Non-sequential: frE1", "duration", "mean(d_frE1) [Walker truncated if last=frE1]", disco_code="a_frE1"),
    _v("m_frE1", 39, "Median frE1 duration", "Non-sequential: frE1", "duration", "median(d_frE1) [Walker truncated if last=frE1]", disco_code="m_frE1"),
    _v("s_frE1", 40, "Total frE1 duration", "Non-sequential: frE1", "duration", "sum(d_frE1)", disco_code="s_frE1"),
    _v("mx_frE1", 41, "Maximum frE1 duration", "Non-sequential: frE1", "duration", "max(d_frE1)", disco_code="mx_frE1"),
    _v("n_E1", 42, "Number of E1 periods", "Non-sequential: E1", "count", "count(E1)", disco_code="n_E1", temporal_supported=True),
    _v("a_E1", 43, "Average E1 duration", "Non-sequential: E1", "duration", "mean(d_E1) [Walker truncated if last=E1]", disco_code="a_E1", temporal_supported=True),
    _v("m_E1", 44, "Median E1 duration", "Non-sequential: E1", "duration", "median(d_E1) [Walker truncated if last=E1]", disco_code="m_E1", temporal_supported=True),
    _v("s_E1", 45, "Total E1 duration", "Non-sequential: E1", "duration", "sum(d_E1)", disco_code="s_E1", temporal_supported=True),
    _v("mx_E1", 46, "Maximum E1 duration", "Non-sequential: E1", "duration", "max(d_E1)", disco_code="mx_E1"),
    _v("a_1st_E1_followed_E2", 47, "Mean duration of initial E1 in E12 phases", "Non-sequential: E12", "duration", "mean(d_E1 for first E1 of each E12 phase)"),
    _v("n_E12", 48, "Number of E12 phases", "Non-sequential: E12", "count", "count(phloem bouts containing both E1 and E2)", disco_code="n_E12"),
    _v("a_E12", 49, "Average E12 duration", "Non-sequential: E12", "duration", "mean(d_E12) [Walker truncated if last in E12]", disco_code="a_E12"),
    _v("m_E12", 50, "Median E12 duration", "Non-sequential: E12", "duration", "median(d_E12) [Walker truncated if last in E12]", disco_code="m_E12"),
    _v("s_E12", 51, "Total E12 duration", "Non-sequential: E12", "duration", "sum(d_E12)", disco_code="s_E12"),
    _v("mx_E12", 52, "Maximum E12 duration", "Non-sequential: E12", "duration", "max(d_E12)", disco_code="mx_E12"),
    _v("n_E2", 53, "Number of E2 periods", "Non-sequential: E2", "count", "count(E2)", disco_code="n_E2", temporal_supported=True),
    _v("a_E2", 54, "Average E2 duration", "Non-sequential: E2", "duration", "mean(d_E2) [Walker truncated if last=E2]", disco_code="a_E2", temporal_supported=True),
    _v("m_E2", 55, "Median E2 duration", "Non-sequential: E2", "duration", "median(d_E2) [Walker truncated if last=E2]", disco_code="m_E2", temporal_supported=True),
    _v("s_E2", 56, "Total E2 duration", "Non-sequential: E2", "duration", "sum(d_E2)", disco_code="s_E2", temporal_supported=True),
    _v("a_s_E2/Phloem_ph", 119, "Mean E2 duration per phloem phase", "Non-sequential: E2", "duration", "s_E2 / (n_sgE1 + n_E12)", disco_code="a_E2_per_phloem"),
    _v("mx_E2", 57, "Maximum E2 duration", "Non-sequential: E2", "duration", "max(d_E2)", disco_code="mx_E2"),
    _v("d_1st_E2", 58, "Duration of 1st E2 period", "Non-sequential: E2", "duration", "d_E2[0]", disco_code="d_1st_E2"),
    _v("%_E2/Tr", 117, "Percentage of insects with E2 per treatment", "Treatment", "percent", "100 * count(n_E2 > 0 in treatment) / N_treatment"),
    _v("n_sE2", 59, "Number of sustained E2 (> 10 min) periods", "Non-sequential: sE2", "count", "count(d_E2 > 600 s)", disco_code="n_sE2", temporal_supported=True),
    _v("a_sE2", 60, "Average sE2 duration", "Non-sequential: sE2", "duration", "mean(d_sE2) [Walker truncated if last=sE2]", disco_code="a_sE2", temporal_supported=True),
    _v("m_sE2", 61, "Median sE2 duration", "Non-sequential: sE2", "duration", "median(d_sE2) [Walker truncated if last=sE2]", disco_code="m_sE2", temporal_supported=True),
    _v("s_sE2", 62, "Total sE2 duration", "Non-sequential: sE2", "duration", "sum(d_sE2)", disco_code="s_sE2", temporal_supported=True),
    _v("%_sE2/Tr", 118, "Percentage of insects with sE2 per treatment", "Treatment", "percent", "100 * count(n_sE2 > 0 in treatment) / N_treatment"),
    # --- Sequential: Time-to-event (63..71, 122..124) ---
    _v("t>1Pr", 63, "Time to 1st probe from recording start", "Sequential: Time-to", "duration", "t_start(Pr[0]) - t_0 (T_total if no probes)", disco_code="t>1stPr"),
    _v("t>1E", 64, "Time from 1st probe to 1st phloem phase (E)", "Sequential: Time-to", "duration", "t_start(E[0]) - t_1st_C (censored: T_total - t_1st_C)", disco_code="t>1stE"),
    _v("t>1E12", 65, "Time from 1st probe to 1st E12 phase", "Sequential: Time-to", "duration", "t_start(E12[0]) - t_1st_C (censored: T_total - t_1st_C)", disco_code="t>1stE12"),
    _v("t>1E2", 66, "Time from 1st probe to 1st E2", "Sequential: Time-to", "duration", "t_start(E2[0]) - t_1st_C (censored: T_total - t_1st_C)", disco_code="t>1stE2"),
    _v("t>1sE2", 67, "Time from 1st probe to 1st sustained E2", "Sequential: Time-to", "duration", "t_start(sE2[0]) - t_1st_C (censored: T_total - t_1st_C)", disco_code="t>1stsE2"),
    _v("tPr>1E/1Pr", 122, "Time from probe start to 1st E in 1st probe with E", "Sequential: Time-to", "duration", "t_start(E[0]) - t_start(probe containing E[0])", disco_code="tPr>1stE/1stPr"),
    _v("tPr>1E2/1Pr", 124, "Time from probe start to 1st E2 in 1st probe with E2", "Sequential: Time-to", "duration", "t_start(E2[0]) - t_start(probe containing E2[0])", disco_code="tPr>1stE2/1stPr"),
    _v("tPr>1sE2/1Pr", 123, "Time from probe start to 1st sE2 in 1st probe with sE2", "Sequential: Time-to", "duration", "t_start(sE2[0]) - t_start(probe containing sE2[0])", disco_code="tPr>1stsE2/1stPr"),
    _v("tC>1E/1Pr", 68, "Time in C to 1st E in 1st probe with E (no prior F/G)", "Sequential: Time-to", "duration", "t_start(first E) - t_start(probe) for 1st probe with E and no prior F/G"),
    _v("tC>1sE2/1Pr", 69, "Time in C to 1st sE2 in 1st probe with sE2", "Sequential: Time-to", "duration", "t_start(sE2[0]) - t_start(probe) - d_preceding_E1"),
    _v("atC>1E/Pr", 70, "Mean time from probe start to 1st E across probes with E", "Sequential: Time-to", "duration", "mean(t_start(first_E_in_probe) - t_start(probe))"),
    _v("mntC>1E/Pr", 71, "Minimum time from probe start to 1st E across probes with E", "Sequential: Time-to", "duration", "min(t_start(first_E_in_probe) - t_start(probe))"),
    # --- Sequential: Durations & Counts before/after (72..82) ---
    _v("s_np.1E", 72, "Total non-probing duration before 1st E", "Sequential: Duration", "duration", "sum(d_Np where Np.end <= E[0].start)", disco_code="s_NP>1stE1"),
    _v("n_Pr>1E", 73, "Number of probes to 1st E (inclusive)", "Sequential: Count", "count", "1-based probe index of E[0] (or n_Pr if absent)", disco_code="n_Pr>1stE1"),
    _v("n_brPr>1E", 74, "Number of brief probes (< 3 min) before 1st E", "Sequential: Count", "count", "count(bPr ending before E[0])", disco_code="n_brPr>1stE1"),
    _v("n_Pr>1E2", 75, "Number of probes to 1st E2 (inclusive)", "Sequential: Count", "count", "1-based probe index of E2[0] (or n_Pr if absent)", disco_code="n_Pr>1stE2"),
    _v("n_Pr>1sE2", 76, "Number of probes to 1st sE2 (inclusive)", "Sequential: Count", "count", "1-based probe index of sE2[0] (or n_Pr if absent)", disco_code="n_Pr>1stsE2"),
    _v("n_E2>1sE2", 77, "Number of E2 periods before 1st sE2", "Sequential: Count", "count", "count(E2 before sE2[0]) (n_E2 if E2>0 & sE2=0; NaN if n_E2=0)", disco_code="n_E2>1stsE2"),
    _v("n_Pr.after1E", 78, "Number of probes after 1st E", "Sequential: Count", "count", "count(probes starting after probe containing E[0])", disco_code="n_Pr.after.1stE1"),
    _v("n_bPr.after1E", 79, "Number of brief probes after 1st E", "Sequential: Count", "count", "count(bPr starting after probe containing E[0])", disco_code="n_brPr.after.1stE1"),
    _v("n_Pr<1sE2", 80, "Number of probes after 1st sE2", "Sequential: Count", "count", "count(probes starting after probe containing sE2[0])", disco_code="n_Pr.after.1stsE2"),
    _v("d_E1followedbyE2", 81, "Total duration of initial E1 followed by E2", "Sequential: Duration", "duration", "sum(d_E1 for initial E1 of each E12 phase)", disco_code="d_E1follwedbyE2"),
    _v("d_E1followedbysE2", 82, "Total duration of E1 immediately preceding sE2", "Sequential: Duration", "duration", "sum(d_E1 immediately preceding sE2)", disco_code="d_E1follwedbysE2"),
    # --- Sequential: Potential Indices & Ratios (83..93) ---
    _v("E2/C_ratio", 83, "Ratio of total E2 to total C duration", "Sequential: Index/Ratio", "ratio", "s_E2 / s_C", disco_code="E2/C_ratio"),
    _v("E1_index", 84, "E1 index (% of phloem time in E1)", "Sequential: Index/Ratio", "percent", "(s_E1 / (s_E12 + s_sgE1)) * 100", disco_code="E1_index"),
    _v("frE1_ratio", 85, "E1 fractioning ratio (n_frE1 / n_E12)", "Sequential: Index/Ratio", "ratio", "n_frE1 / n_E12", disco_code="frE1_ratio"),
    _v("E2_index", 86, "Potential E2 index (% of time from 1st E2 to end in E2)", "Sequential: Index/Ratio", "percent", "(s_E2 / (t_end - t_start(E2[0]))) * 100", disco_code="E2_index"),
    _v("%probtimeinC", 87, "Percentage of probing time spent in C", "Sequential: Index/Ratio", "percent", "(s_C / s_Pr) * 100", disco_code="%probtimeinC"),
    _v("%probtimeinF", 88, "Percentage of probing time spent in F", "Sequential: Index/Ratio", "percent", "(s_F / s_Pr) * 100", disco_code="%probtimeinF"),
    _v("%probtimeinG", 89, "Percentage of probing time spent in G", "Sequential: Index/Ratio", "percent", "(s_G / s_Pr) * 100", disco_code="%probtimeinG"),
    _v("%probtimeinE1", 90, "Percentage of probing time spent in E1", "Sequential: Index/Ratio", "percent", "(s_E1 / s_Pr) * 100", disco_code="%probtimeinE1"),
    _v("%probtimeinE2", 91, "Percentage of probing time spent in E2", "Sequential: Index/Ratio", "percent", "(s_E2 / s_Pr) * 100", disco_code="%probtimeinE2"),
    _v("%_sE2", 92, "Percentage of E12 phases achieving sustained E2", "Sequential: Index/Ratio", "percent", "(n_sE2 / n_E12) * 100 (NPAC-EPGv v1.1; may exceed 100% when one E12 contains multiple sE2)", disco_code="%_sE2"),
    _v("%_Phloem_ph_fail", 93, "Percentage of phloem phases failing to achieve E2", "Sequential: Index/Ratio", "percent", "(n_sgE1 / (n_E12 + n_sgE1)) * 100", disco_code="%phloem_ph_fail"),
    # --- Potential drops (pd) & Subphases (94..116) ---
    _v("n_pd", 94, "Number of potential drops (pd)", "Potential drops (pd)", "count", "count(pd)", disco_code="n_pd", temporal_supported=True),
    _v("n_pd/minC", 95, "Number of pds per minute of C", "Potential drops (pd)", "rate", "n_pd / (s_C_seconds / 60.0)", disco_code="n_pd/minC"),
    _v("a_pd", 96, "Average pd duration", "Potential drops (pd)", "duration", "s_pd / n_pd", disco_code="a_pd", temporal_supported=True),
    _v("m_pd", 97, "Median pd duration", "Potential drops (pd)", "duration", "median(d_pd)", disco_code="m_pd", temporal_supported=True),
    _v("s_pd", 98, "Total pd duration", "Potential drops (pd)", "duration", "sum(d_pd)", disco_code="s_pd", temporal_supported=True),
    _v("a_pd II-1", 99, "Average pd II-1 subphase duration", "Potential drops (pd)", "duration", "s_pd_II1 / n_pd_II1"),
    _v("m_pd II-1", 100, "Median pd II-1 subphase duration", "Potential drops (pd)", "duration", "median(d_pd_II1)"),
    _v("s_pd II-1", 101, "Total pd II-1 subphase duration", "Potential drops (pd)", "duration", "sum(d_pd_II1)"),
    _v("a_pd II-2", 102, "Average pd II-2 subphase duration", "Potential drops (pd)", "duration", "s_pd_II2 / n_pd_II2"),
    _v("m_pd II-2", 103, "Median pd II-2 subphase duration", "Potential drops (pd)", "duration", "median(d_pd_II2)"),
    _v("s_pd II-2", 104, "Total pd II-2 subphase duration", "Potential drops (pd)", "duration", "sum(d_pd_II2)"),
    _v("a_pd II-3", 105, "Average pd II-3 subphase duration", "Potential drops (pd)", "duration", "s_pd_II3 / n_pd_II3"),
    _v("m_pd II-3", 106, "Median pd II-3 subphase duration", "Potential drops (pd)", "duration", "median(d_pd_II3)"),
    _v("s_pd II-3", 107, "Total pd II-3 subphase duration", "Potential drops (pd)", "duration", "sum(d_pd_II3)"),
    _v("t>1pd", 108, "Time from 1st probe to 1st pd", "Potential drops (pd)", "duration", "t_start(pd[0]) - t_1st_C (censored: T_total - t_1st_C)", disco_code="t>1stpd"),
    _v("t>1pd/1Pr", 109, "Time from probe start to 1st pd in 1st probe with pd", "Potential drops (pd)", "duration", "t_start(pd[0]) - t_start(probe containing pd[0])", disco_code="t>1stpd/1stPr"),
    _v("at>1pd/Pr", 110, "Average time from probe start to 1st pd across probes with pd", "Potential drops (pd)", "duration", "mean(t_start(first_pd_in_probe) - t_start(probe))"),
    _v("m_Pr>1pd", 111, "Median time from probe start to 1st pd across probes with pd", "Potential drops (pd)", "duration", "median(t_start(first_pd_in_probe) - t_start(probe))"),
    _v("mnt_1pd/1pd", 112, "Minimum time from probe start to 1st pd across probes with pd", "Potential drops (pd)", "duration", "min(t_start(first_pd_in_probe) - t_start(probe))"),
    _v("n_pd/1Pr", 113, "Number of pds in 1st probe", "Potential drops (pd)", "count", "count(pd inside Pr[0])"),
    _v("%_Pr_pd", 114, "Percentage of probes containing at least one pd", "Potential drops (pd)", "percent", "(count(probes with >= 1 pd) / n_Pr) * 100"),
    _v("n_Pr>1pd", 115, "Number of probes strictly before 1st pd", "Potential drops (pd)", "count", "count(probes ending before pd[0])"),
    _v("s_pdII-3/5pd", 116, "Total pd II-3 duration in first 5 pds", "Potential drops (pd)", "duration", "sum(d_pd_II3 for pd index < 5)"),
]

VARIABLE_BY_CODE: dict[str, VariableDef] = {v.variable_code: v for v in VARIABLE_REGISTRY}


# ---------------------------------------------------------------------------
# Internal Interval & Bout Structures
# ---------------------------------------------------------------------------

@dataclass
class _Interval:
    kind: str
    start: float
    end: float
    in_c_bout: bool = False

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class _Probe:
    index: int  # 0-based
    start: float
    end: float
    intervals: list[_Interval]

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class _PdBout:
    start: float
    end: float
    ii1: float | None = None
    ii2: float | None = None
    ii3: float | None = None

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class _PhloemBout:
    start: float
    end: float
    intervals: list[_Interval]
    has_e1: bool
    has_e2: bool

    @property
    def dur(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------------------
# Walker et al. (2024) Truncated Waveform Criterion
# ---------------------------------------------------------------------------

def walker_average(durations: Sequence[float]) -> float:
    """Exact NPAC-EPGv / Walker et al. (2024) ``Calculate_average`` when last is truncated."""
    n = len(durations)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(durations[0])
    truncada = float(durations[-1])
    mean_untrunc = float(np.mean(durations[:-1]))
    if truncada >= mean_untrunc:
        return float(np.mean(durations))
    return mean_untrunc


def walker_median(durations: Sequence[float]) -> float:
    """Exact NPAC-EPGv / Walker et al. (2024) ``Calculate_median`` when last is truncated."""
    n = len(durations)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(durations[0])

    vals = [float(x) for x in durations]
    truncada = vals[-1]
    med_incl = float(np.median(vals))
    aux1 = sorted(vals)
    # 1-based first position of truncada in sorted aux1
    pos = next(i + 1 for i, v in enumerate(aux1) if v == truncada)

    if n == 2:
        if pos == 2:
            return med_incl
        return aux1[1]  # 1-based aux1[2] -> exclude smaller truncated value

    if n % 2 == 0:
        upper_mid = n // 2 + 1  # 1-based
        if pos > upper_mid:
            return med_incl
        if truncada == aux1[upper_mid - 1]:
            return (med_incl + (aux1[upper_mid - 2] + aux1[upper_mid]) / 2.0) / 2.0
        return (med_incl + (aux1[upper_mid - 1] + aux1[upper_mid]) / 2.0) / 2.0

    # Odd n >= 3
    if truncada > med_incl:
        return med_incl
    if truncada < med_incl:
        return float(np.median(vals[:-1]))
    return (truncada + aux1[pos]) / 2.0


def _mean_or_walker(durations: Sequence[float], truncated: bool) -> float:
    if not durations:
        return float("nan")
    if truncated:
        return walker_average(durations)
    return float(np.mean(durations))


def _median_or_walker(durations: Sequence[float], truncated: bool) -> float:
    if not durations:
        return float("nan")
    if truncated:
        return walker_median(durations)
    return float(np.median(durations))


def _max_or_nan(durations: Sequence[float]) -> float:
    if not durations:
        return float("nan")
    return float(np.max(durations))


def _min_or_nan(durations: Sequence[float]) -> float:
    if not durations:
        return float("nan")
    return float(np.min(durations))


# ---------------------------------------------------------------------------
# Annotation Sanitization & Interval Extraction
# ---------------------------------------------------------------------------

def _map_code(code: int, unknown_warned: set[int], source_name: str, warnings: list[str]) -> str:
    if code in END_CODES:
        return "End"
    if code in _STANDARD_CODE_MAP:
        return _STANDARD_CODE_MAP[code]
    w = get_waveform(code)
    if w is not None:
        if w.train_as in ("NP", "C", "E1", "E2", "F", "G", "pd"):
            return w.train_as
        if w.train_as == TRAIN_CONTINUE:
            return "__CONTINUE__"
        return w.name
    if code not in unknown_warned:
        unknown_warned.add(code)
        warnings.append(f"{source_name}: unrecognized waveform code {code} mapped as #{code}")
    return f"#{code}"


def _parse_intervals(
    source: AnnotationSource,
    warnings: list[str],
) -> tuple[list[_Interval], float, float, bool]:
    """Convert raw AnnotationPoints into clean, non-overlapping intervals.

    Returns ``(intervals, t_0, t_end, has_end_marker)``.
    """
    raw_pts = source.points or []
    finite_pts: list[AnnotationPoint] = []
    dropped_nonfinite = 0
    for p in raw_pts:
        if math.isfinite(p.time_sec):
            finite_pts.append(p.copy())
        else:
            dropped_nonfinite += 1
    if dropped_nonfinite:
        warnings.append(f"{source.name}: dropped {dropped_nonfinite} point(s) with non-finite timestamp")

    if not finite_pts:
        warnings.append(f"{source.name}: empty annotation")
        return [], 0.0, 0.0, False

    # Stable sort by timestamp
    finite_pts.sort(key=lambda p: p.time_sec)

    # Truncate at first End marker
    has_end = False
    for idx, p in enumerate(finite_pts):
        if p.code in END_CODES:
            finite_pts = finite_pts[: idx + 1]
            has_end = True
            break

    if not has_end:
        warnings.append(
            f"{source.name}: missing End marker (12/99); trailing point closed with zero duration"
        )
        finite_pts.append(AnnotationPoint(12, finite_pts[-1].time_sec, 0.0))

    # Deduplicate timestamps while preserving End marker when closing at final timestamp
    deduped: list[AnnotationPoint] = []
    for p in finite_pts:
        if deduped and abs(p.time_sec - deduped[-1].time_sec) <= 1e-9:
            if p.code in END_CODES and deduped[-1].code not in END_CODES:
                deduped[-1] = p
            continue
        deduped.append(p)

    t_0 = float(deduped[0].time_sec)
    t_end = float(deduped[-1].time_sec)

    intervals: list[_Interval] = []
    unknown_warned: set[int] = set()
    for i in range(len(deduped) - 1):
        s = float(deduped[i].time_sec)
        e = float(deduped[i + 1].time_sec)
        if e - s <= EPS:
            continue
        kind = _map_code(int(deduped[i].code), unknown_warned, source.name, warnings)
        if kind == "__CONTINUE__":
            if intervals:
                intervals[-1].end = e
            else:
                warnings.append(f"{source.name}: leading continue-code {deduped[i].code} at t={s:.2f}s ignored")
        elif intervals and intervals[-1].kind == kind and kind not in ("pd", "pd-II2", "pd-II3"):
            intervals[-1].end = e
        else:
            intervals.append(_Interval(kind=kind, start=s, end=e))

    # Mark full-recording hierarchical C-bout membership so hour-clipped
    # pd / pd-II2 / pd-II3 tails retain C membership while orphan leading pds do not.
    i = 0
    n_iv = len(intervals)
    while i < n_iv:
        if intervals[i].kind == "C":
            intervals[i].in_c_bout = True
            j = i + 1
            while j < n_iv and intervals[j].kind in ("C", "pd", "pd-II2", "pd-II3"):
                intervals[j].in_c_bout = True
                j += 1
            i = j
        else:
            i += 1

    return intervals, t_0, t_end, has_end


def _clip_intervals(intervals: Sequence[_Interval], w_start: float, w_end: float) -> list[_Interval]:
    clipped: list[_Interval] = []
    for iv in intervals:
        cs = max(iv.start, w_start)
        ce = min(iv.end, w_end)
        if ce - cs > EPS:
            if clipped and clipped[-1].kind == iv.kind and iv.kind not in ("pd", "pd-II2", "pd-II3"):
                clipped[-1].end = ce
                clipped[-1].in_c_bout = clipped[-1].in_c_bout or iv.in_c_bout
            else:
                clipped.append(_Interval(kind=iv.kind, start=cs, end=ce, in_c_bout=iv.in_c_bout))
    return clipped


# ---------------------------------------------------------------------------
# Bout Grouping & Metric Calculation
# ---------------------------------------------------------------------------

def _group_bouts(intervals: Sequence[_Interval]) -> tuple[
    list[_Interval],      # np_bouts
    list[_Probe],         # probes
    list[_Interval],      # c_bouts (hierarchical enclosing pd)
    list[_PdBout],        # pd_bouts
    list[float],          # pd_ii1
    list[float],          # pd_ii2
    list[float],          # pd_ii3
    list[_PhloemBout],    # phloem_bouts
]:
    np_bouts = [iv for iv in intervals if iv.kind == "NP"]

    # Probes: maximal contiguous intervals where kind != "NP"
    probes: list[_Probe] = []
    cur_probe_ivs: list[_Interval] = []
    for iv in intervals:
        if iv.kind == "NP":
            if cur_probe_ivs:
                probes.append(_Probe(
                    index=len(probes),
                    start=cur_probe_ivs[0].start,
                    end=cur_probe_ivs[-1].end,
                    intervals=cur_probe_ivs,
                ))
                cur_probe_ivs = []
        else:
            cur_probe_ivs.append(iv)
    if cur_probe_ivs:
        probes.append(_Probe(
            index=len(probes),
            start=cur_probe_ivs[0].start,
            end=cur_probe_ivs[-1].end,
            intervals=cur_probe_ivs,
        ))

    # Hierarchical C bouts (C enclosing pd / pd-II2 / pd-II3, preserving full-recording membership)
    c_bouts: list[_Interval] = []
    i = 0
    n_iv = len(intervals)
    while i < n_iv:
        iv = intervals[i]
        if iv.kind == "C" or (iv.kind in ("pd", "pd-II2", "pd-II3") and iv.in_c_bout):
            s = iv.start
            e = iv.end
            j = i + 1
            while j < n_iv and intervals[j].kind in ("C", "pd", "pd-II2", "pd-II3"):
                e = intervals[j].end
                j += 1
            c_bouts.append(_Interval(kind="C", start=s, end=e, in_c_bout=True))
            i = j
        else:
            i += 1

    # pd bouts & subphases
    pd_bouts: list[_PdBout] = []
    pd_ii1: list[float] = []
    pd_ii2: list[float] = []
    pd_ii3: list[float] = []
    i = 0
    while i < n_iv:
        iv = intervals[i]
        if iv.kind == "pd":
            bout = _PdBout(start=iv.start, end=iv.end)
            has_sub = False
            j = i + 1
            while j < n_iv and intervals[j].kind in ("pd-II2", "pd-II3"):
                sub = intervals[j]
                bout.end = sub.end
                if sub.kind == "pd-II2":
                    has_sub = True
                    bout.ii2 = (bout.ii2 or 0.0) + sub.dur
                    pd_ii2.append(sub.dur)
                else:
                    has_sub = True
                    bout.ii3 = (bout.ii3 or 0.0) + sub.dur
                    pd_ii3.append(sub.dur)
                j += 1
            if has_sub:
                bout.ii1 = iv.dur
                pd_ii1.append(iv.dur)
            pd_bouts.append(bout)
            i = j
        elif iv.kind in ("pd-II2", "pd-II3"):
            # Orphan subphase after window clipping: preserve s_pd / n_pd conservation
            bout = _PdBout(start=iv.start, end=iv.end)
            if iv.kind == "pd-II2":
                bout.ii2 = iv.dur
                pd_ii2.append(iv.dur)
            else:
                bout.ii3 = iv.dur
                pd_ii3.append(iv.dur)
            j = i + 1
            while j < n_iv and intervals[j].kind in ("pd-II2", "pd-II3"):
                sub = intervals[j]
                bout.end = sub.end
                if sub.kind == "pd-II2":
                    bout.ii2 = (bout.ii2 or 0.0) + sub.dur
                    pd_ii2.append(sub.dur)
                else:
                    bout.ii3 = (bout.ii3 or 0.0) + sub.dur
                    pd_ii3.append(sub.dur)
                j += 1
            pd_bouts.append(bout)
            i = j
        else:
            i += 1

    # Phloem bouts: maximal contiguous {E1, E2}
    phloem_bouts: list[_PhloemBout] = []
    cur_ph: list[_Interval] = []
    for iv in intervals:
        if iv.kind in ("E1", "E2"):
            cur_ph.append(iv)
        else:
            if cur_ph:
                phloem_bouts.append(_PhloemBout(
                    start=cur_ph[0].start,
                    end=cur_ph[-1].end,
                    intervals=cur_ph,
                    has_e1=any(x.kind == "E1" for x in cur_ph),
                    has_e2=any(x.kind == "E2" for x in cur_ph),
                ))
                cur_ph = []
    if cur_ph:
        phloem_bouts.append(_PhloemBout(
            start=cur_ph[0].start,
            end=cur_ph[-1].end,
            intervals=cur_ph,
            has_e1=any(x.kind == "E1" for x in cur_ph),
            has_e2=any(x.kind == "E2" for x in cur_ph),
        ))

    return np_bouts, probes, c_bouts, pd_bouts, pd_ii1, pd_ii2, pd_ii3, phloem_bouts


def _probe_containing(probes: Sequence[_Probe], t_start: float) -> _Probe | None:
    for pr in probes:
        if pr.start - EPS <= t_start < pr.end + EPS:
            return pr
    return None


def _compute_window_metrics(
    intervals: Sequence[_Interval],
    w_start: float,
    w_end: float,
    *,
    apply_truncation: bool,
) -> dict[str, float]:
    """Compute all per-recording metrics in seconds for ``intervals`` on ``[w_start, w_end]``."""
    nan = float("nan")
    T_total = max(0.0, w_end - w_start)

    np_bouts, probes, c_bouts, pd_bouts, pd_ii1, pd_ii2, pd_ii3, phloem_bouts = _group_bouts(intervals)

    d_np = [x.dur for x in np_bouts]
    d_pr = [x.dur for x in probes]
    d_c = [x.dur for x in c_bouts]
    f_ivs = [iv for iv in intervals if iv.kind == "F"]
    g_ivs = [iv for iv in intervals if iv.kind == "G"]
    e1e_ivs = [iv for iv in intervals if iv.kind == "E1e"]
    d_ivs = [iv for iv in intervals if iv.kind == "D"]
    d_f = [x.dur for x in f_ivs]
    d_g = [x.dur for x in g_ivs]
    d_e1e = [x.dur for x in e1e_ivs]
    d_11 = [x.dur for x in d_ivs]
    d_pd = [x.dur for x in pd_bouts]

    b_probes = [pr for pr in probes if 0.0 < pr.dur < BRIEF_PROBE_LIMIT_SEC]
    veryshort_probes = [pr for pr in probes if 0.0 < pr.dur < VERY_SHORT_PROBE_LIMIT_SEC]

    # Phloem breakdown
    sg_e1_ivs: list[_Interval] = []
    fr_e1_ivs: list[_Interval] = []
    e1_ivs: list[_Interval] = []
    e2_ivs: list[_Interval] = []
    se2_ivs: list[_Interval] = []
    e12_bouts: list[_PhloemBout] = []
    init_e1_followed_e2: list[_Interval] = []
    e1_followed_by_se2: list[_Interval] = []

    for pb in phloem_bouts:
        if pb.has_e1 and pb.has_e2:
            e12_bouts.append(pb)
        n_pb = len(pb.intervals)
        for k, iv in enumerate(pb.intervals):
            prev_k = pb.intervals[k - 1].kind if k > 0 else None
            next_iv = pb.intervals[k + 1] if k + 1 < n_pb else None
            next_k = next_iv.kind if next_iv is not None else None
            if iv.kind == "E1":
                e1_ivs.append(iv)
                if prev_k != "E2" and next_k != "E2":
                    sg_e1_ivs.append(iv)
                else:
                    fr_e1_ivs.append(iv)
                if prev_k != "E2" and next_k == "E2":
                    init_e1_followed_e2.append(iv)
                if next_iv is not None and next_iv.kind == "E2" and next_iv.dur > SUSTAINED_E2_LIMIT_SEC:
                    e1_followed_by_se2.append(iv)
            else:
                e2_ivs.append(iv)
                if iv.dur > SUSTAINED_E2_LIMIT_SEC:
                    se2_ivs.append(iv)

    d_sg_e1 = [x.dur for x in sg_e1_ivs]
    d_fr_e1 = [x.dur for x in fr_e1_ivs]
    d_e1 = [x.dur for x in e1_ivs]
    d_e12 = [x.dur for x in e12_bouts]
    d_e2 = [x.dur for x in e2_ivs]
    d_se2 = [x.dur for x in se2_ivs]

    # Walker truncated flags (only when recording ends at End and criterion enabled)
    last_iv = intervals[-1] if (apply_truncation and intervals) else None
    trunc_f = bool(last_iv is not None and last_iv.kind == "F")
    trunc_g = bool(last_iv is not None and last_iv.kind == "G")
    trunc_e1 = bool(last_iv is not None and last_iv.kind == "E1")
    trunc_sge1 = bool(trunc_e1 and sg_e1_ivs and sg_e1_ivs[-1] is last_iv)
    trunc_fre1 = bool(trunc_e1 and fr_e1_ivs and fr_e1_ivs[-1] is last_iv)
    trunc_e2 = bool(last_iv is not None and last_iv.kind == "E2")
    trunc_se2 = bool(trunc_e2 and last_iv is not None and last_iv.dur > SUSTAINED_E2_LIMIT_SEC)
    trunc_e12 = bool(
        last_iv is not None
        and last_iv.kind in ("E1", "E2")
        and e12_bouts
        and abs(e12_bouts[-1].end - last_iv.end) <= EPS
    )

    # Counts & sums
    n_np = len(d_np)
    s_np = float(sum(d_np))
    n_pr = len(d_pr)
    s_pr = float(sum(d_pr))
    n_c = len(d_c)
    s_c = float(sum(d_c))
    n_f = len(d_f)
    s_f = float(sum(d_f))
    n_g = len(d_g)
    s_g = float(sum(d_g))
    n_e1e = len(d_e1e)
    s_e1e = float(sum(d_e1e))
    n_d = len(d_11)
    s_d = float(sum(d_11))
    n_sge1 = len(d_sg_e1)
    s_sge1 = float(sum(d_sg_e1))
    n_fre1 = len(d_fr_e1)
    s_fre1 = float(sum(d_fr_e1))
    n_e1 = len(d_e1)
    s_e1 = float(sum(d_e1))
    n_e12 = len(d_e12)
    s_e12 = float(sum(d_e12))
    n_e2 = len(d_e2)
    s_e2 = float(sum(d_e2))
    n_se2 = len(d_se2)
    s_se2 = float(sum(d_se2))
    n_pd = len(d_pd)
    s_pd = float(sum(d_pd))

    # n_sgD: count of code 11 not immediately followed by E1
    n_sgd = 0
    for idx_iv, iv in enumerate(intervals):
        if iv.kind == "D":
            nxt = intervals[idx_iv + 1].kind if idx_iv + 1 < len(intervals) else None
            if nxt != "E1":
                n_sgd += 1

    # Phloem counts & averages
    n_phloem = n_sge1 + n_e12
    a_s_e2_per_phloem = (s_e2 / n_phloem) if n_phloem > 0 else nan

    # Sequential timing references
    has_intervals = len(intervals) > 0
    t_1st_c = (probes[0].start - w_start) if probes else (T_total if has_intervals else nan)

    first_e_iv = phloem_bouts[0].intervals[0] if phloem_bouts else None
    first_e12 = e12_bouts[0] if e12_bouts else None
    first_e2 = e2_ivs[0] if e2_ivs else None
    first_se2 = se2_ivs[0] if se2_ivs else None
    first_pd = pd_bouts[0] if pd_bouts else None

    def _censored_from_1st_pr(event_start: float | None) -> float:
        if n_pr == 0:
            return nan
        if event_start is not None:
            return max(0.0, event_start - probes[0].start)
        return max(0.0, T_total - t_1st_c)

    t_to_1pr = (probes[0].start - w_start) if probes else (T_total if has_intervals else nan)
    t_to_1e = _censored_from_1st_pr(first_e_iv.start if first_e_iv is not None else None)
    t_to_1e12 = _censored_from_1st_pr(first_e12.start if first_e12 is not None else None)
    t_to_1e2 = _censored_from_1st_pr(first_e2.start if first_e2 is not None else None)
    t_to_1se2 = _censored_from_1st_pr(first_se2.start if first_se2 is not None else None)
    t_to_1pd = _censored_from_1st_pr(first_pd.start if first_pd is not None else None)

    def _time_in_containing_probe(event_start: float | None) -> float:
        if event_start is None:
            return nan
        pr = _probe_containing(probes, event_start)
        return (event_start - pr.start) if pr is not None else nan

    t_pr_1e = _time_in_containing_probe(first_e_iv.start if first_e_iv is not None else None)
    t_pr_1e2 = _time_in_containing_probe(first_e2.start if first_e2 is not None else None)
    t_pr_1se2 = _time_in_containing_probe(first_se2.start if first_se2 is not None else None)
    t_pr_1pd = _time_in_containing_probe(first_pd.start if first_pd is not None else None)

    # tC>1E/1Pr: first probe with E1/E2 where NO F or G precedes that probe's first E1/E2
    t_c_1e_1pr = nan
    e_probe_latencies: list[float] = []
    for pr in probes:
        pr_first_e: _Interval | None = None
        saw_fg_before_e = False
        for iv in pr.intervals:
            if iv.kind in ("E1", "E2"):
                pr_first_e = iv
                break
            if iv.kind in ("F", "G"):
                saw_fg_before_e = True
        if pr_first_e is not None:
            lat = pr_first_e.start - pr.start
            e_probe_latencies.append(lat)
            if math.isnan(t_c_1e_1pr) and not saw_fg_before_e:
                t_c_1e_1pr = lat

    at_c_1e_pr = float(np.mean(e_probe_latencies)) if e_probe_latencies else nan
    mnt_c_1e_pr = float(np.min(e_probe_latencies)) if e_probe_latencies else nan

    # tC>1sE2/1Pr: in probe containing sE2[0], sE2[0].start - pr.start - d_immediately_preceding_E1
    t_c_1se2_1pr = nan
    if first_se2 is not None:
        pr_se2 = _probe_containing(probes, first_se2.start)
        if pr_se2 is not None:
            prec_e1_dur = 0.0
            for idx_iv, iv in enumerate(pr_se2.intervals):
                if iv is first_se2 and idx_iv > 0 and pr_se2.intervals[idx_iv - 1].kind == "E1":
                    prec_e1_dur = pr_se2.intervals[idx_iv - 1].dur
                    break
            t_c_1se2_1pr = max(0.0, first_se2.start - pr_se2.start - prec_e1_dur)

    # Counts & durations before/after first E / E2 / sE2
    s_np_1e = (
        float(sum(x.dur for x in np_bouts if x.end <= first_e_iv.start + EPS))
        if first_e_iv is not None
        else s_np
    )

    pr_first_e = _probe_containing(probes, first_e_iv.start) if first_e_iv is not None else None
    pr_first_e2 = _probe_containing(probes, first_e2.start) if first_e2 is not None else None
    pr_first_se2 = _probe_containing(probes, first_se2.start) if first_se2 is not None else None

    n_pr_to_1e = float(pr_first_e.index + 1) if pr_first_e is not None else float(n_pr)
    n_brpr_to_1e = (
        float(sum(1 for pr in b_probes if pr.end <= first_e_iv.start + EPS))
        if first_e_iv is not None
        else float(len(b_probes))
    )
    n_pr_to_1e2 = float(pr_first_e2.index + 1) if pr_first_e2 is not None else float(n_pr)
    n_pr_to_1se2 = float(pr_first_se2.index + 1) if pr_first_se2 is not None else float(n_pr)

    if n_e2 == 0:
        n_e2_to_1se2 = nan
    elif first_se2 is None:
        n_e2_to_1se2 = float(n_e2)
    else:
        n_e2_to_1se2 = float(sum(1 for iv in e2_ivs if iv.end <= first_se2.start + EPS))

    if pr_first_e is not None:
        n_pr_after_1e = float(sum(1 for pr in probes if pr.index > pr_first_e.index))
        n_bpr_after_1e = float(sum(1 for pr in b_probes if pr.index > pr_first_e.index))
    else:
        n_pr_after_1e = nan
        n_bpr_after_1e = nan

    if pr_first_se2 is not None:
        n_pr_after_1se2 = float(sum(1 for pr in probes if pr.index > pr_first_se2.index))
    else:
        n_pr_after_1se2 = nan

    d_e1_followed_e2 = float(sum(x.dur for x in init_e1_followed_e2)) if init_e1_followed_e2 else nan
    d_e1_followed_se2 = float(sum(x.dur for x in e1_followed_by_se2)) if e1_followed_by_se2 else nan

    # Indices & percentages
    e2_c_ratio = (s_e2 / s_c) if s_c > 0.0 else nan
    e1_index = ((s_e1 / (s_e12 + s_sge1)) * 100.0) if (n_e1 > 0 and (s_e12 + s_sge1) > 0.0) else nan
    fre1_ratio = (n_fre1 / n_e12) if n_e12 > 0 else nan
    if first_e2 is not None and (w_end - first_e2.start) > EPS:
        e2_index = (s_e2 / (w_end - first_e2.start)) * 100.0
    else:
        e2_index = nan

    pct_c = (s_c / s_pr) * 100.0 if s_pr > 0.0 else nan
    pct_f = (s_f / s_pr) * 100.0 if s_pr > 0.0 else nan
    pct_g = (s_g / s_pr) * 100.0 if s_pr > 0.0 else nan
    pct_e1 = (s_e1 / s_pr) * 100.0 if s_pr > 0.0 else nan
    pct_e2 = (s_e2 / s_pr) * 100.0 if s_pr > 0.0 else nan

    pct_se2 = (n_se2 / n_e12) * 100.0 if n_e12 > 0 else nan
    pct_phloem_fail = (n_sge1 / (n_e12 + n_sge1)) * 100.0 if (n_e12 + n_sge1) > 0 else nan

    # Potential drop metrics
    n_pd_per_min_c = (n_pd / (s_c / 60.0)) if s_c > 0.0 else nan

    pd_probe_latencies: list[float] = []
    probes_with_pd = 0
    for pr in probes:
        first_pd_in_pr = next(
            (iv for iv in pr.intervals if iv.kind in ("pd", "pd-II2", "pd-II3")),
            None,
        )
        if first_pd_in_pr is not None:
            probes_with_pd += 1
            pd_probe_latencies.append(first_pd_in_pr.start - pr.start)

    at_1pd_pr = float(np.mean(pd_probe_latencies)) if pd_probe_latencies else nan
    m_pr_1pd = float(np.median(pd_probe_latencies)) if pd_probe_latencies else nan
    mnt_1pd_1pd = _min_or_nan(pd_probe_latencies)

    if probes:
        pr0 = probes[0]
        n_pd_1pr = float(sum(1 for pd in pd_bouts if pr0.start - EPS <= pd.start < pr0.end + EPS))
        pct_pr_pd = (probes_with_pd / n_pr) * 100.0
    else:
        n_pd_1pr = 0.0
        pct_pr_pd = nan

    n_pr_before_1pd = (
        float(sum(1 for pr in probes if pr.end <= first_pd.start + EPS))
        if first_pd is not None
        else float(n_pr)
    )

    if pd_ii3:
        first_5_ii3 = [pd.ii3 for pd in pd_bouts[:5] if pd.ii3 is not None]
        s_pd_ii3_5pd = float(sum(first_5_ii3)) if first_5_ii3 else nan
    else:
        s_pd_ii3_5pd = nan

    metrics: dict[str, float] = {
        "n_Np": float(n_np),
        "a_Np": float(np.mean(d_np)) if d_np else nan,
        "m_Np": float(np.median(d_np)) if d_np else nan,
        "s_Np": s_np,
        "mx_Np": _max_or_nan(d_np),
        "n_Pr": float(n_pr),
        "a_Pr": float(np.mean(d_pr)) if d_pr else nan,
        "m_Pr": float(np.median(d_pr)) if d_pr else nan,
        "s_Pr": s_pr,
        "d_1Pr": d_pr[0] if n_pr >= 1 else nan,
        "d_2ndPr": d_pr[1] if n_pr >= 2 else nan,
        "n_C": float(n_c),
        "a_C": float(np.mean(d_c)) if d_c else nan,
        "m_C": float(np.median(d_c)) if d_c else nan,
        "s_C": s_c,
        "n_bPr": float(len(b_probes)),
        "n_veryshortPr": float(len(veryshort_probes)),
        "n_F": float(n_f),
        "a_F": _mean_or_walker(d_f, trunc_f),
        "m_F": _median_or_walker(d_f, trunc_f),
        "s_F": s_f,
        "n_G": float(n_g),
        "a_G": _mean_or_walker(d_g, trunc_g),
        "m_G": _median_or_walker(d_g, trunc_g),
        "s_G": s_g,
        "n_E1e": float(n_e1e),
        "a_E1e": float(np.mean(d_e1e)) if d_e1e else nan,
        "m_E1e": float(np.median(d_e1e)) if d_e1e else nan,
        "s_E1e": s_e1e,
        "n_D": float(n_d),
        "a_D": float(np.mean(d_11)) if d_11 else nan,
        "m_D": float(np.median(d_11)) if d_11 else nan,
        "s_D": s_d,
        "n_sgD": float(n_sgd),
        "d_1st_E": phloem_bouts[0].dur if phloem_bouts else nan,
        "n_sgE1": float(n_sge1),
        "a_sgE1": _mean_or_walker(d_sg_e1, trunc_sge1),
        "m_sgE1": _median_or_walker(d_sg_e1, trunc_sge1),
        "s_sgE1": s_sge1,
        "mx_sgE1": _max_or_nan(d_sg_e1),
        "n_frE1": float(n_fre1),
        "a_frE1": _mean_or_walker(d_fr_e1, trunc_fre1),
        "m_frE1": _median_or_walker(d_fr_e1, trunc_fre1),
        "s_frE1": s_fre1,
        "mx_frE1": _max_or_nan(d_fr_e1),
        "n_E1": float(n_e1),
        "a_E1": _mean_or_walker(d_e1, trunc_e1),
        "m_E1": _median_or_walker(d_e1, trunc_e1),
        "s_E1": s_e1,
        "mx_E1": _max_or_nan(d_e1),
        "a_1st_E1_followed_E2": float(np.mean([x.dur for x in init_e1_followed_e2])) if init_e1_followed_e2 else nan,
        "n_E12": float(n_e12),
        "a_E12": _mean_or_walker(d_e12, trunc_e12),
        "m_E12": _median_or_walker(d_e12, trunc_e12),
        "s_E12": s_e12,
        "mx_E12": _max_or_nan(d_e12),
        "n_E2": float(n_e2),
        "a_E2": _mean_or_walker(d_e2, trunc_e2),
        "m_E2": _median_or_walker(d_e2, trunc_e2),
        "s_E2": s_e2,
        "a_s_E2/Phloem_ph": a_s_e2_per_phloem,
        "mx_E2": _max_or_nan(d_e2),
        "d_1st_E2": d_e2[0] if d_e2 else nan,
        "%_E2/Tr": 100.0 if n_e2 > 0 else 0.0,
        "n_sE2": float(n_se2),
        "a_sE2": _mean_or_walker(d_se2, trunc_se2),
        "m_sE2": _median_or_walker(d_se2, trunc_se2),
        "s_sE2": s_se2,
        "%_sE2/Tr": 100.0 if n_se2 > 0 else 0.0,
        "t>1Pr": t_to_1pr,
        "t>1E": t_to_1e,
        "t>1E12": t_to_1e12,
        "t>1E2": t_to_1e2,
        "t>1sE2": t_to_1se2,
        "tPr>1E/1Pr": t_pr_1e,
        "tPr>1E2/1Pr": t_pr_1e2,
        "tPr>1sE2/1Pr": t_pr_1se2,
        "tC>1E/1Pr": t_c_1e_1pr,
        "tC>1sE2/1Pr": t_c_1se2_1pr,
        "atC>1E/Pr": at_c_1e_pr,
        "mntC>1E/Pr": mnt_c_1e_pr,
        "s_np.1E": s_np_1e,
        "n_Pr>1E": n_pr_to_1e,
        "n_brPr>1E": n_brpr_to_1e,
        "n_Pr>1E2": n_pr_to_1e2,
        "n_Pr>1sE2": n_pr_to_1se2,
        "n_E2>1sE2": n_e2_to_1se2,
        "n_Pr.after1E": n_pr_after_1e,
        "n_bPr.after1E": n_bpr_after_1e,
        "n_Pr<1sE2": n_pr_after_1se2,
        "d_E1followedbyE2": d_e1_followed_e2,
        "d_E1followedbysE2": d_e1_followed_se2,
        "E2/C_ratio": e2_c_ratio,
        "E1_index": e1_index,
        "frE1_ratio": fre1_ratio,
        "E2_index": e2_index,
        "%probtimeinC": pct_c,
        "%probtimeinF": pct_f,
        "%probtimeinG": pct_g,
        "%probtimeinE1": pct_e1,
        "%probtimeinE2": pct_e2,
        "%_sE2": pct_se2,
        "%_Phloem_ph_fail": pct_phloem_fail,
        "n_pd": float(n_pd),
        "n_pd/minC": n_pd_per_min_c,
        "a_pd": float(np.mean(d_pd)) if d_pd else nan,
        "m_pd": float(np.median(d_pd)) if d_pd else nan,
        "s_pd": s_pd,
        "a_pd II-1": float(np.mean(pd_ii1)) if pd_ii1 else nan,
        "m_pd II-1": float(np.median(pd_ii1)) if pd_ii1 else nan,
        "s_pd II-1": float(sum(pd_ii1)) if pd_ii1 else nan,
        "a_pd II-2": float(np.mean(pd_ii2)) if pd_ii2 else nan,
        "m_pd II-2": float(np.median(pd_ii2)) if pd_ii2 else nan,
        "s_pd II-2": float(sum(pd_ii2)) if pd_ii2 else nan,
        "a_pd II-3": float(np.mean(pd_ii3)) if pd_ii3 else nan,
        "m_pd II-3": float(np.median(pd_ii3)) if pd_ii3 else nan,
        "s_pd II-3": float(sum(pd_ii3)) if pd_ii3 else nan,
        "t>1pd": t_to_1pd,
        "t>1pd/1Pr": t_pr_1pd,
        "at>1pd/Pr": at_1pd_pr,
        "m_Pr>1pd": m_pr_1pd,
        "mnt_1pd/1pd": mnt_1pd_1pd,
        "n_pd/1Pr": n_pd_1pr,
        "%_Pr_pd": pct_pr_pd,
        "n_Pr>1pd": n_pr_before_1pd,
        "s_pdII-3/5pd": s_pd_ii3_5pd,
    }
    return metrics


def _resolve_active_variables(config: FeedingVarConfig, warnings: list[str]) -> list[VariableDef]:
    if config.temporal_mode == "overall":
        base = [
            v for v in VARIABLE_REGISTRY
            if config.include_disco_extras or v.variable_id is not None
        ]
    else:
        base = [VARIABLE_BY_CODE[c] for c in CORE_TEMPORAL_VARIABLES]

    if config.selected_variables is None:
        return base

    wanted = set(config.selected_variables)
    unknown = [c for c in config.selected_variables if c not in VARIABLE_BY_CODE]
    if unknown:
        warnings.append(f"Ignored unknown selected variable code(s): {', '.join(unknown)}")
    active = [v for v in base if v.variable_code in wanted]
    if config.temporal_mode != "overall" and not active:
        warnings.append(
            f"Temporal mode '{config.temporal_mode}' only computes the 32 core waveform variables "
            "(Np, C, pd, F, G, E1, E2, sE2); the active variable filter matched 0 variables."
        )
    return active


def _observed_waveforms_str(intervals: Sequence[_Interval]) -> str:
    seen = {iv.kind for iv in intervals}
    ordered = [w for w in _CANONICAL_WAVEFORM_ORDER if w in seen]
    extras = sorted(k for k in seen if k not in _CANONICAL_WAVEFORM_ORDER)
    return ", ".join(ordered + extras)


def compute_feeding_variables(
    sources: Sequence[AnnotationSource],
    config: FeedingVarConfig | None = None,
) -> FeedingResult:
    """Compute EPG feeding variables for a sequence of ``AnnotationSource`` inputs."""
    cfg = config or FeedingVarConfig()
    if cfg.unit not in ("min", "s"):
        raise ValueError(f"Unsupported unit: {cfg.unit!r} (expected 'min' or 's')")
    if cfg.temporal_mode not in ("overall", "discrete", "cumulative"):
        raise ValueError(f"Unsupported temporal_mode: {cfg.temporal_mode!r}")
    if cfg.wide_orientation not in ("recordings_as_rows", "variables_as_rows"):
        raise ValueError(f"Unsupported wide_orientation: {cfg.wide_orientation!r}")

    warnings: list[str] = []
    active_vars = _resolve_active_variables(cfg, warnings)
    dur_scale = 60.0 if cfg.unit == "min" else 1.0

    # Parse all sources first
    parsed_records: list[dict[str, Any]] = []
    source_meta_rows: list[dict[str, Any]] = []

    for src in sources:
        fs = float(src.fs) if (src.fs is not None and math.isfinite(src.fs) and src.fs > 0.0) else 100.0
        if src.fs is None or not math.isfinite(src.fs) or src.fs <= 0.0:
            warnings.append(f"{src.name}: invalid fs={src.fs!r}; defaulted to 100.0 Hz")

        intervals, t_0, t_end, has_end = _parse_intervals(src, warnings)
        T_total = max(0.0, t_end - t_0)
        rule_count = len(check_rules(src.points)) if src.points else 0

        treatment_val = src.treatment.strip() if isinstance(src.treatment, str) and src.treatment.strip() else ""
        dataset_val = src.dataset.strip() if isinstance(src.dataset, str) and src.dataset.strip() else ""
        ana_path_val = src.source_path or ""

        source_meta_rows.append({
            "recording_id": src.name,
            "source_path": ana_path_val,
            "dataset": dataset_val,
            "treatment": treatment_val,
            "fs": fs,
            "duration_sec": T_total,
            "rule_violations": rule_count,
        })

        if cfg.temporal_mode == "overall":
            windows = [("overall", t_0, t_end, intervals)]
        else:
            n_hours = max(1, math.ceil((T_total - 1e-6) / 3600.0)) if T_total > 0.0 else 1
            windows = []
            for h in range(1, n_hours + 1):
                if cfg.temporal_mode == "discrete":
                    ws = t_0 + (h - 1) * 3600.0
                    we = min(t_end, t_0 + h * 3600.0) if T_total > 0.0 else t_end
                    label = f"Hour{h}"
                else:
                    ws = t_0
                    we = min(t_end, t_0 + h * 3600.0) if T_total > 0.0 else t_end
                    label = f"Hour0-{h}"
                clipped = _clip_intervals(intervals, ws, we)
                windows.append((label, ws, we, clipped))

        for interval_label, ws, we, w_ivs in windows:
            apply_trunc = bool(cfg.use_truncated_criterion and cfg.temporal_mode == "overall" and has_end)
            raw_metrics = _compute_window_metrics(w_ivs, ws, we, apply_truncation=apply_trunc)
            parsed_records.append({
                "recording_id": src.name,
                "ana_path": ana_path_val,
                "dataset": dataset_val,
                "treatment": treatment_val,
                "interval": interval_label,
                "rec_duration_sec": max(0.0, we - ws),
                "waveforms": _observed_waveforms_str(w_ivs),
                "metrics_sec": raw_metrics,
            })

    # Compute treatment-level %_E2/Tr and %_sE2/Tr across (treatment, interval) groups
    if cfg.temporal_mode == "overall":
        tr_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for rec in parsed_records:
            tr = rec["treatment"]
            if tr:
                tr_groups.setdefault((tr, rec["interval"]), []).append(rec)
        for (_tr, _ivl), grp in tr_groups.items():
            n_grp = len(grp)
            pct_e2_tr = (sum(1 for r in grp if r["metrics_sec"]["n_E2"] > 0) / n_grp) * 100.0
            pct_se2_tr = (sum(1 for r in grp if r["metrics_sec"]["n_sE2"] > 0) / n_grp) * 100.0
            for r in grp:
                r["metrics_sec"]["%_E2/Tr"] = pct_e2_tr
                r["metrics_sec"]["%_sE2/Tr"] = pct_se2_tr

    # Build unit-converted values per record
    for rec in parsed_records:
        converted: dict[str, float] = {}
        msec = rec["metrics_sec"]
        for vdef in active_vars:
            val = msec.get(vdef.variable_code, float("nan"))
            if vdef.unit_kind == "duration" and math.isfinite(val):
                val = val / dur_scale
            converted[vdef.variable_code] = val
        rec["values"] = converted

    # --- Construct long_df (Pandas 3.0 safe) ---
    long_rows: list[dict[str, Any]] = []
    for rec in parsed_records:
        for vdef in active_vars:
            long_rows.append({
                "recording_id": rec["recording_id"],
                "ana_path": rec["ana_path"],
                "dataset": rec["dataset"],
                "treatment": rec["treatment"],
                "interval": rec["interval"],
                "variable_code": vdef.variable_code,
                "variable_id": vdef.variable_id if vdef.variable_id is not None else pd.NA,
                "variable_name": vdef.variable_name,
                "category": vdef.category,
                "value": rec["values"][vdef.variable_code],
                "unit": vdef.unit_for(cfg.unit),
            })

    long_cols = [
        "recording_id", "ana_path", "dataset", "treatment", "interval",
        "variable_code", "variable_id", "variable_name", "category", "value", "unit",
    ]
    if long_rows:
        long_df = pd.DataFrame(long_rows, columns=long_cols)
        long_df["variable_id"] = long_df["variable_id"].astype("Int64")
        long_df["value"] = long_df["value"].astype("float64")
    else:
        long_df = pd.DataFrame({
            "recording_id": pd.Series(dtype="object"),
            "ana_path": pd.Series(dtype="object"),
            "dataset": pd.Series(dtype="object"),
            "treatment": pd.Series(dtype="object"),
            "interval": pd.Series(dtype="object"),
            "variable_code": pd.Series(dtype="object"),
            "variable_id": pd.Series(dtype="Int64"),
            "variable_name": pd.Series(dtype="object"),
            "category": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
            "unit": pd.Series(dtype="object"),
        })

    # --- Construct wide_rows_df ---
    wide_rows_meta_cols = [
        "recording_id", "ana_path", "dataset", "treatment", "interval",
        "rec_duration", "waveforms",
    ]
    if parsed_records:
        wr_data: dict[str, Any] = {
            "recording_id": [r["recording_id"] for r in parsed_records],
            "ana_path": [r["ana_path"] for r in parsed_records],
            "dataset": [r["dataset"] for r in parsed_records],
            "treatment": [r["treatment"] for r in parsed_records],
            "interval": [r["interval"] for r in parsed_records],
            "rec_duration": pd.Series(
                [r["rec_duration_sec"] / dur_scale for r in parsed_records], dtype="float64"
            ),
            "waveforms": [r["waveforms"] for r in parsed_records],
        }
        for vdef in active_vars:
            vals = [r["values"][vdef.variable_code] for r in parsed_records]
            if vdef.unit_kind == "count":
                if all(math.isfinite(x) for x in vals):
                    wr_data[vdef.variable_code] = pd.Series([int(round(x)) for x in vals], dtype="int64")
                else:
                    wr_data[vdef.variable_code] = pd.Series(
                        [int(round(x)) if math.isfinite(x) else pd.NA for x in vals],
                        dtype="Int64",
                    )
            else:
                wr_data[vdef.variable_code] = pd.Series(vals, dtype="float64")
        wide_rows_df = pd.DataFrame(wr_data)
    else:
        empty_wr: dict[str, Any] = {
            c: pd.Series(dtype="float64" if c == "rec_duration" else "object")
            for c in wide_rows_meta_cols
        }
        for vdef in active_vars:
            empty_wr[vdef.variable_code] = pd.Series(
                dtype="Int64" if vdef.unit_kind == "count" else "float64"
            )
        wide_rows_df = pd.DataFrame(empty_wr)

    # --- Construct wide_cols_df (Variables as Rows) ---
    wc_data: dict[str, Any] = {
        "variable_code": [vdef.variable_code for vdef in active_vars],
        "variable_id": pd.Series(
            [vdef.variable_id if vdef.variable_id is not None else pd.NA for vdef in active_vars],
            dtype="Int64",
        ),
        "variable_name": [vdef.variable_name for vdef in active_vars],
        "category": [vdef.category for vdef in active_vars],
        "unit": [vdef.unit_for(cfg.unit) for vdef in active_vars],
    }
    used_col_names: dict[str, int] = {}
    for rec in parsed_records:
        base_col = (
            rec["recording_id"]
            if cfg.temporal_mode == "overall"
            else f"{rec['recording_id']} [{rec['interval']}]"
        )
        # Ensure unique column names even if duplicate recording names are passed
        count_seen = used_col_names.get(base_col, 0) + 1
        used_col_names[base_col] = count_seen
        col_name = base_col if count_seen == 1 else f"{base_col} ({count_seen})"
        wc_data[col_name] = pd.Series(
            [rec["values"][vdef.variable_code] for vdef in active_vars],
            dtype="float64",
        )
    wide_cols_df = pd.DataFrame(wc_data)

    run_metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_count": len(sources),
        "sources": source_meta_rows,
        "active_variables": [
            {
                "variable_code": vdef.variable_code,
                "variable_id": vdef.variable_id,
                "variable_name": vdef.variable_name,
                "category": vdef.category,
                "unit": vdef.unit_for(cfg.unit),
                "formula_summary": vdef.formula_summary,
            }
            for vdef in active_vars
        ],
    }

    return FeedingResult(
        long_df=long_df,
        wide_rows_df=wide_rows_df,
        wide_cols_df=wide_cols_df,
        warnings=warnings,
        config=cfg,
        run_metadata=run_metadata,
    )


# ---------------------------------------------------------------------------
# CSV & XLSX Exporters
# ---------------------------------------------------------------------------

def export_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Export a DataFrame as UTF-8-SIG CSV with empty string for missing values."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig", na_rep="")
    return out


def _excel_cell_value(val: Any) -> Any:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return str(val)


def _write_df_to_sheet(ws, df: pd.DataFrame) -> None:
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="212831", end_color="212831", fill_type="solid")
    headers = [str(c) for c in df.columns]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(vertical="center")

    for row_tuple in df.itertuples(index=False, name=None):
        ws.append([_excel_cell_value(v) for v in row_tuple])

    ws.freeze_panes = "A2"

    # Auto-fit column widths clamped to [10, 48]
    for col_idx, col_name in enumerate(headers, start=1):
        max_len = len(col_name)
        for row_idx in range(2, ws.max_row + 1):
            v = ws.cell(row=row_idx, column=col_idx).value
            if v is not None:
                s = f"{v:.4f}" if isinstance(v, float) else str(v)
                if len(s) > max_len:
                    max_len = len(s)
        ws.column_dimensions[get_column_letter(col_idx)].width = max(10, min(48, max_len + 3))


def export_xlsx(
    result: FeedingResult,
    path: str | Path,
    *,
    view: Literal["long", "wide_rows", "wide_cols"] = "wide_rows",
) -> Path:
    """Export ``FeedingResult`` to an ``.xlsx`` workbook with 3 sheets."""
    if view == "long":
        main_df = result.long_df
    elif view == "wide_rows":
        main_df = result.wide_rows_df
    elif view == "wide_cols":
        main_df = result.wide_cols_df
    else:
        raise ValueError(f"Unsupported view: {view!r} (expected 'long', 'wide_rows', or 'wide_cols')")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()

    # Sheet 1: Results
    ws_results = wb.active
    ws_results.title = "Results"
    _write_df_to_sheet(ws_results, main_df)

    # Sheet 2: Variable_Definitions
    ws_defs = wb.create_sheet("Variable_Definitions")
    var_defs_rows = result.run_metadata.get("active_variables")
    if var_defs_rows is None:
        resolved_vars = _resolve_active_variables(result.config, [])
        var_defs_rows = [
            {
                "variable_code": v.variable_code,
                "variable_id": v.variable_id,
                "variable_name": v.variable_name,
                "category": v.category,
                "unit": v.unit_for(result.config.unit),
                "formula_summary": v.formula_summary,
            }
            for v in resolved_vars
        ]
    defs_df = pd.DataFrame(
        var_defs_rows,
        columns=["variable_code", "variable_id", "variable_name", "category", "unit", "formula_summary"],
    )
    _write_df_to_sheet(ws_defs, defs_df)

    # Sheet 3: Run_Info
    ws_info = wb.create_sheet("Run_Info")
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="212831", end_color="212831", fill_type="solid")
    ws_info.append(["Section", "Key", "Value"])
    for col_idx in range(1, 4):
        c = ws_info.cell(row=1, column=col_idx)
        c.font = header_font
        c.fill = header_fill
    ws_info.freeze_panes = "A2"

    cfg = result.config
    ts = result.run_metadata.get("timestamp_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    info_rows: list[tuple[str, str, Any]] = [
        ("Run", "timestamp_utc", ts),
        ("Run", "export_view", view),
        ("Config", "unit", cfg.unit),
        ("Config", "use_truncated_criterion", "Yes" if cfg.use_truncated_criterion else "No"),
        ("Config", "temporal_mode", cfg.temporal_mode),
        ("Config", "wide_orientation", cfg.wide_orientation),
        ("Config", "include_disco_extras", "Yes" if cfg.include_disco_extras else "No"),
        (
            "Config",
            "selected_variables",
            ", ".join(cfg.selected_variables) if cfg.selected_variables is not None else "All",
        ),
    ]
    for src_meta in result.run_metadata.get("sources", []):
        info_rows.append((
            "Source",
            str(src_meta.get("recording_id", "")),
            (
                f"path={src_meta.get('source_path', '')} | "
                f"dataset={src_meta.get('dataset', '')} | "
                f"treatment={src_meta.get('treatment', '')} | "
                f"fs={src_meta.get('fs', 100.0)} Hz | "
                f"duration_s={src_meta.get('duration_sec', 0.0):.2f} | "
                f"rule_violations={src_meta.get('rule_violations', 0)}"
            ),
        ))
    for idx_w, w_msg in enumerate(result.warnings, start=1):
        info_rows.append(("Warning", f"warning_{idx_w}", w_msg))
    for title, body in ATTRIBUTION_ENTRIES:
        info_rows.append(("Attribution", title, body))

    for sec, key, val in info_rows:
        ws_info.append([sec, key, _excel_cell_value(val)])

    ws_info.column_dimensions["A"].width = 16
    ws_info.column_dimensions["B"].width = 28
    ws_info.column_dimensions["C"].width = 96

    wb.save(out)
    return out
