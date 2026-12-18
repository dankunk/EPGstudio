# EPG Studio User Guide (`v0.2.6` Alpha)

> [!WARNING]
> **Alpha Software & Data Safety**
> EPG Studio is currently below `1.0.0` (`v0.2.6`, pre-1.0 alpha). Before working with important experimental recordings:
> * **Keep an external backup** of all raw recordings (`.D0x`/`.A0x`/`.csv`) and `.ANA` annotation files.
> * **Test on copies of your data first** before using EPG Studio in mission-critical workflows.
> * **Always review AI predictions manually** before computing feeding variables or publishing results. EPG Studio deliberately excludes unreviewed `*_pred.ANA` files from the Feeding Variables dialog for this reason.

---

## Table of Contents

1. [Installation & Launching](#1-installation--launching)
2. [Supported File Formats & Data Structures](#2-supported-file-formats--data-structures)
3. [Loading, Scrolling & Navigating Recordings](#3-loading-scrolling--navigating-recordings)
4. [Frequency Context: Spectrogram & Spectral Power (`Ctrl+T`)](#4-frequency-context-spectrogram--spectral-power-ctrlt)
5. [Manual Annotation & Quality-of-Life Controls](#5-manual-annotation--quality-of-life-controls)
6. [AI Tools: What's New Compared to DiscoEPG](#6-ai-tools-whats-new-compared-to-discoepg)
7. [Testing the Shipped Model (`MasterModelv2`)](#7-testing-the-shipped-model-mastermodelv2)
8. [Training, Fine-Tuning & Resuming Models](#8-training-fine-tuning--resuming-models)
9. [Viewing & Evaluating Model Results](#9-viewing--evaluating-model-results)
10. [Analysis Window: Aphid Feeding Variables (`Ctrl+Shift+F`)](#10-analysis-window-aphid-feeding-variables-ctrlshiftf)
11. [Keyboard Shortcuts & Mouse Controls](#11-keyboard-shortcuts--mouse-controls)

---

## 1. Installation & Launching

### Prerequisites
* **Python 3.13+** (automatically managed if you use `uv`)
* **[uv](https://docs.astral.sh/uv/)** package manager (recommended)

### Install `uv`
* **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
* **macOS / Linux (Terminal):**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
Close and reopen your terminal so `uv` is recognized on your `PATH`.

### Clone & Sync
```bash
git clone https://github.com/dankunk/EPGstudio.git
cd EPGstudio
uv sync
```

### Launch EPG Studio
```bash
# Launch the desktop app
uv run epg-studio

# Or launch and immediately open a specific recording
uv run epg-studio path/to/recording.D01

# Alternative module invocation
uv run python -m epg_studio
```

### Notes on GPU, CPU, macOS & Fast Decoding
* **PyTorch / CUDA:** `pyproject.toml` and `uv.lock` are configured with the PyTorch CUDA 12.4 index (`cu124`) for NVIDIA GPUs on Windows/Linux. If PyTorch cannot find a compatible GPU at runtime, inference and training fall back automatically to CPU.
* **macOS / CPU-only installs:** If `cu124` wheels are unavailable for your platform, create a standard virtual environment with Python 3.13 and install standard PyPI PyTorch plus the packages listed in `pyproject.toml` (`pip install -e .`).
* **Numba (`FAST_DECODER`):** `numba` is included by default and accelerates semi-Markov Viterbi decoding by ~25×. If `numba` is absent, EPG Studio automatically falls back to a pure-Python decoder and logs a note in the Predict tab.

---

## 2. Supported File Formats & Data Structures

EPG Studio treats original recording directories and files strictly as **read-only** during scanning, training, evaluation, and feeding-variable computation. Files on disk are only written when you explicitly save an `.ANA` / `_pred.ANA` file, batch-predict a folder, train a model, or export a report.

### 2.1 Signal File Formats
| Format | Extensions | Details |
| :--- | :--- | :--- |
| **Stylet+ Binary** | `.D01`, `.D02`, …, `.D30`, … (any hour number, case-insensitive) | 3 text header lines followed by little-endian `float32` samples. Sampling rate is auto-detected from `smpl.frq=...` in the header (dot or comma decimals supported; defaults to `100.0 Hz`). |
| **Stylet+ ASCII** | `.A01`, `.A02`, …, `.A30`, … (any hour number, case-insensitive) | Semicolon-delimited (`time;voltage`, dot or comma decimals). Sampling rate is estimated from the first two timestamps (`1 / dt`). When both `.D0x` and `.A0x` exist for the same recording, `.D0x` is preferred. |
| **Numeric Text** | `.csv`, `.txt`, `.asc`, `.dat` | Auto-detected delimiter (`#` comments ignored). Uses column 2 (`time, voltage`) if 2+ columns exist, otherwise column 1 (`voltage`). Stylet+ session logs (`*_log.txt`, `* log.txt`) and non-numeric text files are automatically skipped. |

* **Hourly sequences (no hour cap):** Files sharing the same base name with `.D01`, `.D02`, … (or `.A01`, `.A02`, …) are grouped into one multi-hour recording ordered numerically by hour—EPG Studio loads **every** detected hourly file with no arbitrary 8-hour or 24-hour cap (4 h, 8 h, 12 h, 30 h+, etc. are all supported).
* **Sampling rate requirement for AI models:** Both `EPGContextSegmenter` and `DiscoEPG` expect **100 Hz** signals. You can override the active trace's sampling rate under `Options -> Sampling rate…`.

> [!NOTE]
> **Why an 8-hour Stylet+ recording can show "9 hourly files · 8.00 h":**
> Stylet+ starts a new hourly file every **360,000 samples** (1.00 h at nominal 100.00 Hz). When the hardware sampling clock runs slightly above 100 Hz (for example `100.06 Hz`), an 8.00-hour recording (`28,800 s`) produces slightly more than `8 × 360,000` samples, so Stylet+ spills the extra ~15–20 seconds into a tiny trailing 9th file (e.g., `.D09`, only a few KB on disk). EPG Studio still loads all 9 files, and their true combined duration is `8.00 h`. To verify each file's exact length, **hover over the status bar** for a per-file sample and duration breakdown, or uncheck **`Options -> Stitch hourly files into one trace`** and step to the last hour (e.g. `Hour 9/9`) to inspect that trailing file directly.

### 2.2 Annotation Format (`.ANA`)
Stylet+ `.ANA` files are tab-separated rows of:
```text
<code>	<time_sec>	[voltage]
```
* **Encodings supported:** UTF-8 (with or without BOM), UTF-16 (BOM or LE), and Latin-1.
* **Decimals:** Both `.` and `,` decimal separators are accepted on read; EPG Studio writes standard `code<TAB>time_sec(2 decimals)<TAB>voltage(2 decimals)` lines ending with a single end marker (`12` or `99`).
* **Duplicate timestamps:** Repeating timestamps are deduplicated on read (keeping the first row). Everything after the first end marker (`12` or `99`) is ignored.
* **Prediction outputs (`*_pred.ANA`):** Batch and manual prediction saves always append `_pred.ANA` so AI predictions are never mistaken for human-verified ground truth.

#### Default Waveform Codes & Training Label Mapping
| Code | Waveform | Default Key | Meaning | Default Model Class (`train_as`) |
| :---: | :--- | :---: | :--- | :--- |
| `1` | `NP` | `1` | Non-probing | `NP` |
| `2` | `C` | `2` | Pathway | `C` |
| `3` | `E1e` | `3` | Extracellular E1 | `ignore` |
| `4` | `E1` | `4` | Phloem salivation | `E1` |
| `5` | `E2` | `5` | Phloem ingestion | `E2` |
| `6` | `F` | `6` | Derailed stylet mechanics | `F` |
| `7` | `G` | `7` | Xylem ingestion | `G` |
| `8` | `pd` | `8` | Potential drop | `pd` |
| `9` | `pd-II2` | `9` | pd subphase II-2 | `continue` (merged into preceding `pd`) |
| `10` | `pd-II3` | `F10` | pd subphase II-3 | `continue` (merged into preceding `pd`) |
| `11` | `D` | *(none)* | Psyllid waveform D | `ignore` (not used for training) |
| `12` | `End` | `F12` | End of recording (Stylet+ code `12` by default; configurable to `99` in settings) | `ignore` (marks end of labelled signal) |

**Full Waveform Customization:** In **`Options -> Waveforms, keys and colours…` (`Ctrl+,`)**, you can freely rename any waveform to whatever you want, change its description, pick custom colors, reassign keyboard shortcuts, toggle which buttons appear in the Annotate grid, add new custom codes, or change the End-of-recording code from `12` to `99` (and map custom codes to `NP`/`C`/`E1`/`E2`/`F`/`G`/`pd`, `continue`, or `ignore` for model training).

### 2.3 Expected Folder Layouts & Automatic `.ANA` Pairing
EPG Studio pairs a recording (e.g., `trial1-ch1.D01`…`.D08`) with its `.ANA` file by matching the base filename (case-insensitive; exact match first, then ignoring trailing underscores like `trial1-ch1_.ANA`). Files ending in `_pred.ANA` are **always ignored** during ground-truth pairing.

For a signal folder `<sig_dir>`, EPG Studio searches in this order:
1. `<sig_dir>/` (next to the recording)
2. `<sig_dir>_ANA/` (sibling `_ANA` folder)
3. `<sig_dir>/ANA/` and `<sig_dir>/_ANA/` (subfolders)
4. `<parent>_ANA/` and `<grandparent>_ANA/` (ancestor `_ANA` folders up to 2 levels above `<sig_dir>`)

**Examples of valid layouts:**
```text
# Layout A: Same folder
my_experiment/
├── rec1-ch1.D01 ... rec1-ch1.D08
└── rec1-ch1.ANA

# Layout B: Sibling _ANA folder (DiscoEPG style)
my_experiment/
├── signals/
│   └── rec1-ch1.D01 ... rec1-ch1.D08
└── signals_ANA/
    └── rec1-ch1.ANA

# Layout C: Session subfolders with condition-level _ANA folder (up to 2 levels up)
dataset/
├── treatment_A/
│   └── session_2025-03-01/
│       └── rec1-ch1.D01 ... rec1-ch1.D08
└── treatment_A_ANA/
    └── rec1-ch1.ANA
```

> [!TIP]
> **Auditing large datasets before training:** You can run the standalone read-only inventory script to check filename pairing, missing `.ANA` files, and signal integrity across large folders:
> ```bash
> uv run python epgInventory/epg_inventory.py path/to/your_datasets
> ```

---

## 3. Loading, Scrolling & Navigating Recordings

1. Click **Open** (`Ctrl+O`) and select any `.D0x`, `.A0x`, or numeric `.csv`/`.txt`/`.dat` file.
2. **Hourly Stitching:** By default (`Options -> Stitch hourly files into one trace` enabled), selecting any hour (e.g. `.D01` or `.D05`) loads and stitches all hourly files for that channel into one continuous trace. Disable stitching if you prefer stepping one hour file at a time with `‹ Hour` / `Hour ›` (`Ctrl+Left` / `Ctrl+Right`).
3. **Auto-loaded Annotations:** If a matching `.ANA` (and/or `*_pred.ANA`) exists in the search locations above, it loads automatically into the **Manual** (and **Predicted**) track.

### Easy Scrolling & Zooming Controls
* **Overview Bar (top plot):** Shows a full-recording min/max envelope and colored annotation strip. **Click** anywhere on the overview bar to jump the main viewport there, or **drag** the shaded region box/edges to pan and resize the time window.
* **Mouse Wheel Navigation (over the main signal trace):**
  * `Scroll Wheel`: Zoom time (X-axis) in/out centered on your cursor.
  * `Shift + Wheel`: Pan voltage (Y-axis) up/down.
  * `Ctrl + Wheel`: Zoom voltage (Y-axis) in/out.
* **Scrollbars & Nav Bar:** Drag the horizontal or vertical scrollbars next to the trace, or use the bottom control bar for step panning (`«` `‹` `›` `»`), X-zoom (`−` `+`), Voltage adjustments (`↑` `↓` `Y+` `Y−`, `±V` spinbox, `Fit Y`), and jumping between markers (`‹ M` / `M ›`). To view the entire recording at once, select **Whole recording** in the top toolbar's **Window** dropdown.
* **Window Presets & Snap (`W`):** Choose a preset window width (`5 s` up to `1 h` or `Whole recording`) in the top toolbar's **Window** dropdown. Press **`W`** (or click **Snap**) anytime to snap back to that window width anchored on your cursor.
* **Fit Voltage (`F`):** Press **`F`** to auto-fit the Y-axis to the visible signal (`0.5–99.5%` percentile range).
* **Layout & Theme:** Switch between **Dark mode** and **Light mode** on the toolbar (`View -> Theme`), resize or undock the **Workflow** pane, or restore defaults via **`View -> Reset layout`**.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/main_workspace_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="images/main_workspace_light.jpg">
    <img alt="EPG Studio main workspace with overview bar, zoomed EPG trace, embedded 0–25 Hz spectrogram, and Workflow annotation dock" src="images/main_workspace_dark.jpg" width="760">
  </picture>
  <p><em>Main workspace showing overview navigation, zoomed EPG trace (<code>pd</code>, <code>C</code>, <code>E1</code>), live 0–25 Hz spectrogram, and the Annotate dock.</em></p>
</div>

---

## 4. Frequency Context: Spectrogram & Spectral Power (`Ctrl+T`)

EPG waveforms have characteristic frequency signatures (for example, phloem salivation `E1`, phloem ingestion `E2`, xylem ingestion `G`, and `pd` transitions). EPG Studio provides two synchronized frequency tools:

1. **Embedded Spectrogram (bottom plot):**
   * Toggled with the **Spectrogram** toolbar button (`View -> Spectrogram`).
   * Computes a `0–25 Hz` STFT spectrogram asynchronously whenever the visible window is **`<= 30 minutes`** (`1800 s`), aligned directly under the time axis of the signal trace.
2. **Spectral Power Popup (`Ctrl+T`, `View -> Spectrogram & Spectral Power…`):**
   * Opens a non-modal floating inspector showing **Spectral Power (dB) vs. Frequency (Hz)** for the current view:
     * **Solid curve + peak dot:** Mean spectral power across the visible window, highlighting the dominant peak frequency (`>= 0.4 Hz`).
     * **Dashed curve:** Instantaneous spectral power slice at the current pinned cursor position.
   * **Controls:** Set **Max freq** (`15 Hz`, `25 Hz`, `50 Hz`, or `Nyquist`), toggle **Follow view** to live-update as you scroll/zoom, and check **Spectrogram** inside the popup to display an interactive 2D spectrogram below the line graph (clicking inside it moves the main cursor).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/spectral_power_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="images/spectral_power_light.jpg">
    <img alt="EPG Studio Spectral Power popup showing dominant frequency peak and synchronized 2D spectrogram" src="images/spectral_power_dark.jpg" width="720">
  </picture>
  <p><em>Spectral Power popup (<code>Ctrl+T</code>) with dominant peak marker (4.49 Hz) and collapsible 2D spectrogram.</em></p>
</div>

---

## 5. Manual Annotation & Quality-of-Life Controls

### Placing & Editing Markers
* **Place Pinned Cursor:** **Left-click** anywhere on the main trace to place the pinned vertical cursor (the dashed line tracks live hover position).
* **Insert Mode (`Options`):** Choose between **Insert markers at click cursor** (default, best for careful placement) or **Insert markers at mouse position** (rapid hover-keying).
* **Insert a Waveform:** Press the waveform's hotkey (`1`–`9`, `F10`) or click its colored button in the **Annotate** tab's unified `4×3` grid. Pressing a key within `0.05 s` of an existing marker updates that marker's code; consecutive identical codes are merged automatically.
* **Mark End of Recording (`F12 End` & `⇥ Trace end`):**
  * Press **`F12`** or click **`F12 End`** in the Annotate grid (or **`Edit -> Mark end of recording`**) to place the end-of-recording marker (default code `12`, customizable to `99`—along with its name, color, and shortcut—in `Options -> Waveforms, keys and colours…`) at the cursor/hover position.
  * Click **`⇥ Trace end`** (or **`Edit -> Mark end at end of trace`**) to place the end marker directly at the end of the currently loaded trace. Note that when **`Options -> Stitch hourly files into one trace`** is **turned off** (viewing one hour file at a time), **`⇥ Trace end`** places the end marker at the end of the **currently selected hour** (e.g., the end of Hour 8 in a 12-hour recording), which is handy when you intentionally want to annotate only the first *N* hours of a longer recording.
  * End markers appear directly on the plot and in the Manual table; you can drag them, double-click their `Wave` cell (`12` ↔ `99`) or `Start (s)` cell, right-click to switch code / move to trace end / delete, and undo/redo with `Ctrl+Z` / `Ctrl+Y`. Saving respects your explicit end-marker timestamp and code.
* **Drag-and-Drop Markers:** Hover over any manual marker line until the horizontal resize cursor (`↔`) appears, then **left-drag** it left or right. Movement is smoothly constrained between neighboring markers so bouts stay ordered.
* **Right-Click Context Menu:** Right-click a marker on the plot or a row in the Manual table to change its waveform code or delete it.
* **Table Inline Editing:** Double-click the **Wave** cell (dropdown) or **Start (s)** cell in the Manual table to edit a row directly. Clicking any row centers the plot on that transition.
* **Delete & Undo/Redo:** Press `Del` or `Backspace` (or click **Delete**) to remove the selected marker. Undo/redo up to 200 edits with **`Ctrl+Z`** / **`Ctrl+Shift+Z`** (`Ctrl+Y`).

### Transition Grammar Checks & Saving
* **Live Rule Checking:** The `!` column in the Manual table flags violations of standard EPG transition rules (e.g., recording must start with `NP`, `E2` preceded by `E1`, `pd`/`F`/`G` preceded by `C` and followed by `C` or `NP`, ending with `12`/`99`). Hover over a flagged row or click **`Edit -> Check annotation rules`** (or the warning link below the table) to jump to each issue.
* **Tracks View Mode:** Switch the toolbar **Tracks** dropdown between **Manual + predicted** (split top/bottom overlay bands + comparison columns `Pred` and `Δt (s)`), **Manual**, or **Predicted**.
* **Saving:** Click **Save manual .ANA** (`Ctrl+S`) or **Save as…** (`Ctrl+Shift+S`). Click **Load…** or `File -> New empty manual annotation…` to load or start fresh without touching files on disk until you save.

---

## 6. AI Tools: What's New Compared to DiscoEPG

EPG Studio includes two model families:

1. **Context Segmenter (`EPGContextSegmenter`, recommended):**
   * **0.25 s Frame Resolution:** Outputs predictions every `0.25 s` (`4 Hz`) rather than classifying independent `10.24 s` windows.
   * **Rich Multi-Scale Representation:** Combines a `0.4–25 Hz` STFT log-power spectrum, per-frame voltage level/spread/roughness statistics, raw waveform convolutions, and a dedicated **fine-temporal `pd`/boundary residual branch** (`FineBoundaryBranch`, 64-sample STFT + short-window DC step-contrast features). Per-recording median/quantile normalization preserves voltage level polarity.
   * **Local + Long Context:** Residual dilated convolutions (`±15 s` receptive field) feed into a 2-layer bidirectional GRU over `2 s` pooled tokens spanning up to `30 min` chunks, with smooth cosine overlap-blending across chunk boundaries.
   * **Semi-Markov Viterbi Decoder:** Enforces EPG transition grammar (`GRAMMAR`, plus transitions observed in training when enabled) and minimum bout durations learned from training annotations. Tunable in the **Predict** tab:
     * **Apply grammar and minimum bout lengths:** Disable for raw frame argmax predictions.
     * **Min-duration scale:** Multiplies learned minimum bout lengths (`> 1.0` = fewer, longer bouts).
     * **Prior correction:** Balances predictions against training class frequencies (`0.0` = off, `1.0` = full posterior/prior scaling).
     * **Switch penalty:** Adds an extra penalty per waveform transition (`> 0` = smoother traces with fewer switches).
     * **Use calibrated values:** Restores the optimal settings found during validation calibration.

2. **DiscoEPG Baseline (`disco.py`):**
   * Faithful PyTorch port of `DiscoEPG` (`ResNet`, `CNN1D`, `MLP`, `CNN2D` over `raw`, `fft`, or `spectrogram` features on `10.24 s` windows).
   * Includes bugfixes over the reference package (hour-ordered file concatenation, clamped start indices, `E1e`/unmapped window filtering, `MLP`/`ResNet`/`CNN2D` shape fixes, `EarlyStopper` improvement check, and split ratio fixes).
   * Can also load existing pickled DiscoEPG checkpoints directly via **Browse…** in the Predict tab.

---

## 7. Testing the Shipped Model (`MasterModelv2`)

EPG Studio ships with a pre-trained Context Segmenter checkpoint at:
`models/261201_010808.segmenter.MasterModelv2.n=215/best_model.pt`

You can use this bundled checkpoint both for immediate inference (below) and directly as a starting point for **Fine-tune from a checkpoint** on your own annotated recordings (see [Section 8.2](#82-model-architecture--start-mode); the original training data is not required).

To test it on your own recording:

1. **Open a 100 Hz recording (use a copy!):** Click **Open** (`Ctrl+O`) and load a recording (`.D01`, `.A01`, or 100 Hz numeric text file).
2. **Select the Model:** Open the **Workflow** dock on the right and switch to the **Predict** tab. `261201_010808.segmenter.MasterModelv2.n=215` is selected automatically from `models/`.
3. **Run Prediction:**
   * For the open file, click **Predict current recording** (the calibrated decoder defaults are loaded automatically).
   * To predict an entire folder of recordings at once, click **Predict a folder…**. This writes `<stem>_pred.ANA` alongside each recording without modifying any existing `.ANA` files.
4. **Inspect Model Results on the Trace:**
   * Make sure the toolbar **Tracks** dropdown is set to **Manual + predicted** (or **Predicted**).
   * The predicted bands appear along the lower half of the trace (with dashed markers), and the **Annotate -> Predicted** tab lists every predicted bout (`Code`, `Wave`, `Start (s)`, `Dur (s)`).
   * If a manual `.ANA` is also loaded, the Manual table shows **Pred** (predicted waveform at bout midpoint) and **Δt (s)** (distance to nearest predicted transition), and the Predict tab log reports **overlap rate**, **macro F1**, and **event F1@50** agreement.
5. **Convert & Review Before Analysis:**
   * Click **Copy all to manual** (or press **`Ctrl+Shift+V`** to copy only the visible window) to move predictions onto the editable Manual track.
   * Drag boundaries, fix any labels, verify **`Edit -> Check annotation rules`**, and save with **`Ctrl+S`** as your reviewed `.ANA` (keeping raw predictions separate via **Save predictions** as `*_pred.ANA`).

---

## 8. Training, Fine-Tuning & Resuming Models

Open the **Workflow -> Train** tab to train new models on your own annotated recordings:

### 8.1 Data Selection & In-Memory Subset Filtering
1. Under **Data -> Folders**, click **Add folder…** to add one or more dataset root folders (leave **Include subfolders** checked for nested experiments).
2. EPG Studio scans asynchronously and reports how many recordings paired with `.ANA` files (plus any unmatched signals or `.ANA` files).
3. Click **Show matched files / export…** or **Include / Exclude…** to inspect every file, export a CSV/Markdown inventory report, or **exclude specific datasets or recordings strictly in memory** (nothing on disk is ever moved, renamed, or deleted). Top-level subfolders inside each added **Data -> Folders** root automatically become the **Dataset** groups shown in `Include / Exclude…` (falling back to each recording's parent folder name).
4. Set **Save models to** (default `./models`) and **Run name**.

### 8.2 Model Architecture & Start Mode
* **Model family:** Choose **Context segmenter (recommended)** or **DiscoEPG baseline (sliding windows)**.
* **Start mode:**
  * **From scratch:** Train a new model on the selected data.
  * **Fine-tune from a checkpoint:** Start a new run initialized from an existing `.pt` checkpoint's weights and train on your own data—you can fine-tune directly from the bundled `MasterModelv2` checkpoint using only your own annotated recordings without needing the original training data (consider lowering **LR** to e.g. `0.0005`).
  * **Resume a stopped run:** Continue one of your own locally trained Context Segmenter runs where it left off; this requires `last_model.pt` in that run folder and the original recordings on disk.

### 8.3 Context Segmenter Options
* **Epochs / Batch / Crop length / LR:** Defaults (`40` epochs, batch `8`, `15 min` crops, LR `0.002`) work well for multi-hour 100 Hz datasets.
* **Validation:** `Hold out whole recordings` (recommended when you have `>= 4` recordings, zero recording leakage) or `Hold out a block of each recording` (useful for very small datasets).
* **Val fraction / Patience:** Fraction held out for validation (`0.20`) and early stopping patience (`10` epochs; `0` disables early stopping).
* **Width / Rare-class crops / Seed:** Network channel width (`64` matches `MasterModelv2`; `96` for larger capacity), fraction of training crops centered on rare waveforms (`0.5`), and random seed (`42`).
* **Calibrate decoder on all validation data:** When unchecked (default, fast), calibrates decoder parameters (`duration_scale`, `prior_weight`, `switch_penalty`) on the validation sample (`<= 12 h`); check to run full validation decoding across every held-out recording.

### 8.4 Monitoring & Output Files
The live **TrainingMonitor** plot displays per-batch loss, per-epoch train/validation loss (log scale), validation overlap / macro F1 / event F1@0.5, and stars the best epoch. Each run creates a folder `models/<YYMMDD_HHMMSS>.<arch>.<run_name>.n=<N>/` containing:
* `best_model.pt` — best checkpoint weights, decoder stats, and calibrated decoder config.
* `last_model.pt` — latest epoch + optimizer state (for resuming).
* `training_config.json` — full run configuration and metrics.
* `training_log.csv` — per-epoch metrics history.
* `metrics.val.npz` — final calibrated validation metrics (when calibrated).

---

## 9. Viewing & Evaluating Model Results

In the **Predict** tab, click **Evaluate against annotations…** to open the Evaluation dialog:

1. **Model & Data Target:** Choose any discovered or browsed model checkpoint, then pick the data to evaluate:
   * **Current recording (manual track)** (available when a recording is loaded),
   * **Held-out validation recordings** (shown only if that model's held-out validation files exist locally on your machine), or
   * **Folder of annotated recordings…** (recursively scans a folder; optionally respects your in-memory Train subset filter).
2. **Summary Cards:**
   * **Overlap rate:** Overall sample-level agreement across all labelled samples.
   * **Macro F1:** Equal-weight mean F1 across the 7 model classes (`NP, C, E1, E2, F, G, pd`).
   * **Cohen's κ:** Chance-corrected sample agreement.
   * **Event F1 @ IoU 0.5:** Bout-level detection accuracy requiring at least 50% temporal overlap (IoU `>= 0.5`).
   * **Boundary error (s):** Mean absolute onset error in seconds (capped at `30 s`).
   * **Valid transitions:** Fraction of predicted bout transitions conforming to `GRAMMAR`.
3. **Detailed Tabs & Export:**
   * **Per waveform:** F1, Precision, Recall, IoU, Event F1@0.5, Boundary MAE (s), `Bouts true / pred`, and `Hours true / pred` per class.
   * **Confusion matrix:** Row-normalized percentages (`Manual` rows vs. `Predicted` columns; hover any cell for exact sample counts).
   * **Recordings:** Per-recording scores and an interactive zoomable **Manual vs. Predicted ethogram**.
   * **Export CSV…:** Saves per-class, overall, and per-recording metrics to `.csv`.

---

## 10. Analysis Window: Aphid Feeding Variables (`Ctrl+Shift+F`)

Open **`Analysis -> Feeding Variables…`** (`Ctrl+Shift+F`) to quantify feeding behavior using the pure-Python NPAC-EPGv v1.1 + DiscoEPG calculation engine (`126` total variables: `124` active NPAC-EPGv v1.1 variables plus `d_2ndPr` and `n_veryshortPr`).

### Step 1: Select Reviewed Annotation Sources
* If you currently have a non-empty Manual track open, it is pre-loaded as an in-memory source (`<recording> (Manual)`).
* Click **Add Folder (.ANA)…** (recursive) or **Add .ANA Files…** to load reviewed `.ANA` files read-only.
* **Safety guard:** Unreviewed `*_pred.ANA` files are automatically excluded. Always copy predictions to the Manual track, review/correct them, and save as `.ANA` before running feeding-variable analysis.
* Double-click any row's **Treatment** cell to assign experimental treatment groups for downstream stats.

### Step 2: Configure Calculation Options
* **Duration unit:** `Minutes (min)` (default) or `Seconds (s)`.
* **Truncation:** Toggle the **Walker et al. (2024) truncated wave criterion** (on by default), which adjusts `Calculate_average` and `Calculate_median` when the final waveform before `End` is truncated (`E1`, `E2`, `F`, or `G`).
* **Temporal mode:**
  * `Overall (all variables)`: Computes all **126** variables across the full recording.
  * `Discrete by hour (Hour1..N)`: Computes the **32** core waveform count/sum/average/median variables (`n_`, `s_`, `a_`, `m_` for `Np, C, pd, F, G, E1, E2, sE2`) separately within each 1-hour slice.
  * `Cumulative by hour (Hour0-1..0-N)`: Computes the **32** core waveform variables cumulatively from `0` to `1 h`, `0` to `2 h`, …, `0` to `N h`.

### Step 3: Explore & Export Results
* Click **Compute Feeding Variables**.
* Switch instantaneously between **Long** (tidy table: one row per recording × variable), **Wide (Recordings as Rows)**, and **Wide (Variables as Rows)**.
* **Inspect & Filter:** Use the **Search results…** box to filter rows, click any column header to sort numerically, or hover over headers/cells to read full variable names and formulas. Click **Warnings (N)** if any annotation rule warnings were flagged for a source.
* **Export:**
  * **Copy Table:** Copies the active view as tab-separated text for Excel/R/Python.
  * **Export CSV…:** Writes UTF-8-SIG `.csv` matching the active view.
  * **Export XLSX…:** Writes a multi-sheet Excel workbook containing **`Results`**, **`Variable_Definitions`** (full metadata & formulas), and **`Run_Info`** (configuration, timestamps, warnings, and citations).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/feeding_variables_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="images/feeding_variables_light.jpg">
    <img alt="EPG Studio Aphid Feeding Variables dialog showing computed NPAC-EPGv v1.1 variables and export options" src="images/feeding_variables_dark.jpg" width="720">
  </picture>
  <p><em>Aphid Feeding Variables dialog (<code>Ctrl+Shift+F</code>) computing all 126 variables with Long/Wide views and CSV/XLSX export.</em></p>
</div>

---

## 11. Keyboard Shortcuts & Mouse Controls

| Action | Control / Hotkey |
| :--- | :--- |
| **Place Pinned Cursor** | Left-click on main trace |
| **Insert Waveform Marker** | `1`–`9`, `F10` (customizable via `Ctrl+,`) |
| **Mark End of Recording (`12` / `99`)** | `F12` (or `⇥ Trace end` button; customizable via `Ctrl+,`) |
| **Drag Marker Boundary** | Left-drag manual marker line (`↔` cursor) |
| **Edit / Re-label Marker** | Right-click marker or table row; or double-click `Wave` / `Start (s)` in Manual table |
| **Delete Selected Marker** | `Del` or `Backspace` |
| **Undo / Redo** | `Ctrl+Z` / `Ctrl+Shift+Z` or `Ctrl+Y` |
| **Zoom Time Axis** | Mouse Scroll Wheel (over trace) or `=` / `-` |
| **Pan Time (Half / Full Window)** | `Left` / `Right` and `PgUp` / `PgDown` |
| **Jump to Prev / Next Marker** | `Shift+Left` / `Shift+Right` |
| **Pan / Zoom Voltage Axis** | `Shift+Wheel` / `Ctrl+Wheel` (over trace) |
| **Fit Voltage Axis / Snap Window** | `F` / `W` |
| **Prev / Next Hour (`.D0x`/`.A0x`)** | `Ctrl+Left` / `Ctrl+Right` |
| **Open Recording** | `Ctrl+O` |
| **Save / Save As `.ANA`** | `Ctrl+S` / `Ctrl+Shift+S` |
| **Copy Visible Predictions to Manual** | `Ctrl+Shift+V` |
| **Spectrogram & Spectral Power Popup** | `Ctrl+T` |
| **Aphid Feeding Variables** | `Ctrl+Shift+F` |
| **Waveform Settings / Shortcuts Help** | `Ctrl+,` / `F1` |
