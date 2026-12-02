# EPG Studio

**EPG Studio** (`epg-studio`, v0.2.5) is a PyQt6 / PyQtGraph desktop application and PyTorch pipeline for annotating, training, evaluating, predicting, and quantifying Electrical Penetration Graph (EPG) recordings.

## Core Functionality

* **High-Speed Rendering & Bounded Navigation:**
  Uses peak-envelope downsampling to render multi-hour recordings (e.g., 8-hour or 24-hour 100 Hz `.D01`–`.D24` sequences) smoothly, paired with a full-recording overview bar for click-to-seek navigation. The main signal trace displays `Signal (V)` (default `±2.5 V`, auto-fitted via `Fit Y` / `F`) with `Scroll Wheel` X-axis zooming, `Shift+Wheel` Y-axis panning, `Ctrl+Wheel` Y-axis zooming, vertical and horizontal scrollbars, and a dedicated pan/zoom/marker navigation button bar. Short recordings (`< 0.5 s`) clamp `minXRange` safely without shifting viewport bounds.
* **Light & Dark Theme Support:**
  Switch seamlessly between Dark and Light modes from `&View -> Theme` or the toolbar toggle; preference persists across sessions and updates all plots, overlays, and dialogs live.
* **Interactive Dual-Track Annotation:**
  Supports dual cursors (hover + pinned static cursor) and 11 default Stylet+ waveforms (`1`=`NP`, `2`=`C`, `3`=`E1e`, `4`=`E1`, `5`=`E2`, `6`=`F`, `7`=`G`, `8`=`pd`, `9`=`pd-II2`, `F10`=`pd-II3`, plus unkeyed `11`=`D`), customizable in `Options -> Waveforms, keys and colours...` (`Ctrl+,`). Transition markers draw right-aligned flags (`x + 1`) that can be dragged or edited directly in the Manual/Predicted tables, with undo/redo (`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`) and DiscoEPG transition-grammar validation.
* **Automatic STFT Spectrogram & Spectral Power Popup (`Ctrl+T`):**
  An embedded `0–25 Hz` STFT spectrogram updates asynchronously in background workers whenever the visible window is `<= 30 min` (`SPEC_MAX_SEC = 1800.0`), toggled via the `Spectrogram` toolbar action. A companion **Spectral Power** popup window (`&View -> Spectrogram & Spectral Power…`, `Ctrl+T`) plots Spectral Power (dB) vs Frequency (Hz on the X-axis) for the visible window and cursor slice, with an optional toggle to display the 2D spectrogram below it.
* **Stylet+ File I/O & Sampling-Rate Detection:**
  Supports binary `.D0x` (auto-detecting header `smpl.frq` sampling rate, including dot/comma decimals, defaulting to `100.0 Hz`), ASCII `.A0x` (`time;voltage` spacing detection, preferring `.D0x` when both exist), text signals (`.csv`, `.txt`, `.asc`, `.dat`), and Stylet+ `.ANA` files (UTF-8 / UTF-16, decimal commas, mV column 3). Automatically discovers matching `.ANA` files next to recordings, in `<folder>_ANA`, `ANA/`, `_ANA/`, or `<ancestor>_ANA` up to two levels up (including trailing-underscore names like `rec_.ANA`) and excludes `*_pred.ANA` prediction outputs from ground-truth matching.
* **In-Memory Dataset Subset Selection & Within-Dataset Evaluation:**
  `DatasetFilter` (`dataset_selection.py`) and `DatasetReportDialog` (`dataset_dialog.py`) provide purely in-memory dataset and recording include/exclude controls (never modifying `.D0x`/`.ANA` files on disk) for training and evaluation. Combines `DK_LD_BCOA-wheat` and `DK_LL_BCOA-wheat` as `DK_BCOA_LD_LL` (`combine_dk=True`) alongside `24h_data` and `CannabisAphid` with deterministic recording- or session-level stratified train/val/test splits (`train_val_test_split`), `EvaluationDialog` (overlap rate, macro F1, Cohen's kappa, event F1@IoU 0.5, boundary MAE, grammar compliance, confusion matrix, ethogram, CSV export), and single-recording or folder-wide `*_pred.ANA` batch prediction.
* **Aphid Feeding Variables (`&Analysis -> Feeding Variables...`, `Ctrl+Shift+F`):**
  Pure-Python calculation engine (`feeding_vars.py`) and interactive dialog (`feeding_dialog.py`) computing all 126 feeding variables (the 124 active NPAC-EPGv v1.1 variables plus `d_2ndPr` and `n_veryshortPr` included by default):
  * Select reviewed manual annotations from the active Manual track and/or read-only `.ANA` files/folders. Unreviewed `*_pred.ANA` files are excluded—**we strongly recommend only computing feeding variables after predictions have been copied to the manual track, manually reviewed/cleaned up, and saved as `.ANA`**.
  * Configure time units (`min` / `s`), Walker et al. (2024) truncated waveform criterion (`Calculate_average` / `Calculate_median`), and temporal mode (`overall`, `discrete` hourly, `cumulative` hourly).
  * Switch seamlessly between **Long** (tidy) and **Wide** (`recordings_as_rows` and `variables_as_rows`) views with live search and sorting.
  * Export to UTF-8-SIG `.csv` or multi-sheet `.xlsx` (`Results`, `Variable_Definitions`, `Run_Info`).

## AI Architectures

1. **Context Segmenter (`EPGContextSegmenter`, recommended):**
   Implemented in `segmenter.py`, `decoding.py`, and `training.py`. `EPGContextSegmenter` pairs a 4 Hz (`0.25 s` hop) multi-scale waveform frontend (log power spectrum 0.4–25 Hz, voltage statistics, and multi-scale convolutions), a fine-temporal `pd`/boundary residual branch (`FineBoundaryBranch`), residual dilated local context, and a bidirectional GRU over `2 s` tokens with overlap-blended chunk inference and Numba-accelerated semi-Markov Viterbi decoding enforcing EPG transition grammar and calibrated minimum bout durations.
2. **DiscoEPG Baseline (`disco.py`):**
   Faithful PyTorch port of the `DiscoEPG` sliding-window pipeline (`ResNet`, `CNN1D`, `MLP`, and `CNN2D` over `raw`, `fft`, or `spectrogram` features), supporting both native checkpoints and pickled reference `DiscoEPG` models.

## Package Architecture (`src/epg_studio/`)

| Module | Responsibility |
| :--- | :--- |
| `epg_io.py` | Stylet+ `.D0x`/`.A0x`/text/signal & `.ANA` I/O, sampling-rate header parsing, `scan_recordings`, grammar rules, dynamic waveform registry |
| `dataset_selection.py` | Pure in-memory `DatasetFilter`, `filter_recordings`, `dataset_group_for`, and stratified `train_val_test_split` |
| `segmenter.py`, `decoding.py`, `training.py` | `EPGContextSegmenter`, overlap-blended inference, semi-Markov Viterbi decoder, AMP/DataLoader training |
| `metrics.py`, `evaluation.py` | Waveform/event/boundary/grammar metrics, `evaluate_dataset`, and `EvaluationDialog` |
| `disco.py` | PyTorch port of `DiscoEPG` (`ResNet`, `CNN1D`, `MLP`, `CNN2D`) |
| `inference.py` | Unified `load_predictor` (segmenter / Disco) and thread-safe `PredictorCache` |
| `feeding_vars.py`, `feeding_dialog.py` | Pure-Python NPAC-EPGv v1.1 + DiscoEPG feeding-variable engine, Long/Wide formatters, CSV/XLSX exporters, and Qt dialog |
| `spectrogram_dialog.py` | Non-modal Spectrogram & Spectral Power popup inspector (`Ctrl+T`) |
| `app.py`, `ui_controllers.py`, `workers.py`, `widgets.py` | Slim `EPGStudio` window, plot/annotation/workflow controllers, `TaskWorker` async threads, envelope/table/monitor widgets |
| `dataset_dialog.py`, `settings_dialog.py`, `theme.py` | In-memory dataset report & filter dialog, waveform/hotkey settings dialog, and Light/Dark UI theme |

## Installation and Execution

EPG Studio requires **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)** (a fast Python package manager that automatically creates the project environment for you).

### 1. Install `uv` (and Python)

1. **Install `uv`** (full guide: [docs.astral.sh/uv/getting-started/installation](https://docs.astral.sh/uv/getting-started/installation/)):
   * **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   * **macOS / Linux (Terminal):**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
   Close and reopen your terminal after installing so the `uv` command is recognized.
2. **Python 3.13+:** `uv` will download Python 3.13 automatically when you run `uv sync`. If you prefer installing Python manually, download Python 3.13+ from [python.org/downloads](https://www.python.org/downloads/) (on Windows, check **"Add python.exe to PATH"** during setup).

### 2. Download & Launch EPG Studio

Open a terminal inside the `EPGstudio` project folder and run:

```bash
uv sync
uv run epg-studio
```

* `uv sync` installs all dependencies into a local `.venv` folder (only needed once, or after updates).
* `uv run epg-studio` launches the desktop application.

## Directory Structure & Data Loading

* Default data folder string is `<cwd>/epgData` (without creating the directory automatically), and trained models are stored under `models/` by default.
* Multiple training/evaluation folders can be added in the Train tab (`Include subfolders` supported). `.ANA` annotations are paired by filename (ignoring trailing underscores) across the recording folder, `<folder>_ANA`, `ANA/`, `_ANA/`, and `<ancestor>_ANA` (up to 2 ancestor levels).
* All original dataset directories and `.D0x`/`.ANA` files are treated strictly as read-only.

## Hotkeys & Controls

| Action | Control / Hotkey |
| :--- | :--- |
| **Place Static Cursor** | Left-Click on waveform |
| **Insert Waveform Marker** | `1`–`9`, `F10` (configurable in `Ctrl+,`) |
| **Move / Edit Marker** | Drag marker line, Right-Click marker, or edit table row |
| **Delete Selected Marker** | `Del` / `Backspace` |
| **Undo / Redo** | `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) |
| **Pan Time (Half / Full Window)** | `Left` / `Right` and `PgUp` / `PgDown` |
| **Jump to Prev / Next Marker** | `Shift+Left` / `Shift+Right` |
| **Zoom Time Axis** | Mouse Scroll Wheel or `=` / `-` |
| **Pan / Zoom Voltage Axis** | `Shift+Wheel` / `Ctrl+Wheel` |
| **Fit Voltage / Snap Window** | `F` / `W` |
| **Prev / Next Hour (`.D0x`/`.A0x`)** | `Ctrl+Left` / `Ctrl+Right` |
| **Open / Save / Save As `.ANA`** | `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` |
| **Copy Visible Predictions to Manual** | `Ctrl+Shift+V` |
| **Spectrogram & Spectral Power Popup** | `Ctrl+T` (`&View -> Spectrogram & Spectral Power...`) |
| **Aphid Feeding Variables** | `Ctrl+Shift+F` (`&Analysis -> Feeding Variables...`) |
| **Waveform Settings / Shortcuts** | `Ctrl+,` / `F1` |

## License

EPG Studio is open-source software released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Daniel Kunk`). You are free to use, modify, and distribute this software for academic or commercial purposes provided that the copyright and license notice are preserved. If you use EPG Studio in published research or derivative tools, please credit **Daniel Kunk / EPG Studio** (along with the foundational EPG references below when reporting feeding variables or DiscoEPG baselines).

## Attribution

* **DiscoEPG (`src/epg_studio/disco.py`, `src/epg_studio/feeding_vars.py`):** Adapted from [HySonLab/ML4Insects](https://github.com/HySonLab/ML4Insects) (`Copyright (c) 2024 HySonLab`, **MIT License**; Dinh et al. 2025, *PLOS ONE* 20(4): e0319484; Quang Dinh et al. 2026, *Smart Agricultural Technology* 13: 101874) with documented bugfixes for `EarlyStopper`, `train_validation_test_split`, `ResNet`, `CNN2D`, and feeding-variable calculations.
* **NPAC-EPGv v1.1 (`src/epg_studio/feeding_vars.py`):** Aphid feeding-variable equations and definitions adapted under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** ([https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)) from Garzo, E., Álvarez, A. J., Moreno, A., Walker, G. P., Tjallingii, W. F., & Fereres, A. (2024), *Novel program for automatic calculation of EPG variables*, *Journal of Insect Science*, 24(3): 28 (`DOI: 10.1093/jisesa/ieae063`, Workbook v1.1, 2025).
* **Truncated Waveform Criterion (`src/epg_studio/feeding_vars.py`):** Walker, G. P., Fereres, A., & Tjallingii, W. F. (2024). *Guidelines for conducting, analyzing, and interpreting electrical penetration graph (EPG) experiments on herbivorous piercing-sucking insects*. *Entomologia Experimentalis et Applicata*, 172(7): 564–580 (`DOI: 10.1111/eea.13434`).
* **Foundational Workbook (`src/epg_studio/feeding_vars.py`):** Sarria, E., Cid, M., Garzo, E., & Fereres, A. (2009). *Excel workbook for automatic parameter calculation of EPG data*. *Computers and Electronics in Agriculture*, 67(1–2): 35–42 (`DOI: 10.1016/j.compag.2009.02.006`).
* **Waveform Colour Palette (`src/epg_studio/epg_io.py`):** Based on Paul Tol's colorblind-aware muted/light/vibrant schemes.
