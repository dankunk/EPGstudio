# EPG Studio

**EPG Studio** (`epg-studio`, `v0.2.5` — Alpha) is a fast PyQt6 / PyQtGraph desktop application and PyTorch pipeline for visualizing, annotating, training, evaluating, predicting, and quantifying Electrical Penetration Graph (EPG) recordings.

> [!WARNING]
> **Pre-1.0 Alpha Release (`v0.2.5`) — Back Up Your Data First**
> EPG Studio is currently below `1.0.0` and is an active **alpha release**. Before using EPG Studio on important experiments:
> 1. **Back up your raw recordings and `.ANA` files** and test on **copies of your data** before using it for mission-critical workflows.
> 2. **Verify all AI predictions and calculated feeding variables** manually—always review predictions in the annotation editor before exporting feeding-behavior statistics or publishing results.

---

## Why EPG Studio?

EPG Studio brings signal browsing, human annotation, next-generation AI waveform segmentation, model evaluation, and NPAC-EPGv feeding-variable calculation into a single desktop workspace—without requiring users to juggle separate scripts, spreadsheets, or legacy tools.

### Quality-of-Life & Workflow Highlights

* **Smooth Multi-Hour Navigation & Easy Scrolling:** Peak-envelope downsampling renders 8-hour to 24-hour+ recordings smoothly. Navigate effortlessly with click-to-seek on the full-recording overview bar, **mouse wheel** time zooming, **`Shift+Wheel`** voltage panning, **`Ctrl+Wheel`** voltage zooming, horizontal/vertical scrollbars, window-width presets (`W` to snap), `Fit Y` (`F`), and dedicated keyboard shortcuts (`Left`/`Right`, `PgUp`/`PgDown`, `=`/`-`, `Shift+Left`/`Shift+Right`, `Ctrl+Left`/`Ctrl+Right`).
* **Fast Drag-and-Drop Annotation:** Insert waveforms with single keys (`1`–`9`, `F10`, fully customizable in `Ctrl+,`), **drag and drop transition markers** directly on the signal trace, right-click markers or table rows to re-label/delete, double-click `Wave` or `Start (s)` cells in the Manual table to edit values precisely, undo/redo up to 200 edits (`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`), and validate against EPG transition grammar live.
* **Live Frequency Context (`Spectrogram` & `Ctrl+T`):** An embedded `0–25 Hz` STFT spectrogram tracks your visible window automatically (`<= 30 min`), paired with a non-modal **Spectral Power** inspector (`View -> Spectrogram & Spectral Power…`, `Ctrl+T`) plotting Power (dB) vs. Frequency (Hz) for both the visible window and the exact cursor slice.
* **Built-In Aphid Feeding Variables (`Ctrl+Shift+F`):** Pure-Python engine computing all **126** feeding variables (124 active NPAC-EPGv v1.1 variables plus `d_2ndPr` and `n_veryshortPr` from DiscoEPG), with Walker et al. (2024) truncated waveform handling, `overall` / `discrete` hourly / `cumulative` hourly modes, Long & Wide table views, and UTF-8 `.csv` / multi-sheet `.xlsx` export.
* **Dark & Light Modes:** Toggle between Dark and Light themes at any time from the toolbar or `View -> Theme`.

---

## AI Tools: What's New Compared to DiscoEPG

EPG Studio ships with both a **new Context Segmenter (`EPGContextSegmenter`, recommended)** and a **faithful, bug-fixed PyTorch port of DiscoEPG** (`ResNet`, `CNN1D`, `MLP`, `CNN2D`) so you can compare architectures or load existing pickled DiscoEPG checkpoints directly.

Compared to the original **DiscoEPG** sliding-window approach (which classifies independent `10.24 s` min-max-scaled windows one at a time):

* **40× Finer Temporal Resolution (`0.25 s` frames):** Predicts waveform labels every `0.25 s` (4 Hz) instead of over `10.24 s` chunks, producing sharper bout boundaries and catching brief potential drops (`pd`).
* **Multi-View Signal Encoding & Preserved Voltage Level:** Combines a `0.4–25 Hz` log power spectrum, per-frame voltage/roughness statistics, raw waveform convolutions, and a dedicated **fine-temporal `pd`/boundary branch**—while normalizing per recording so absolute voltage polarity/level (important for separating intracellular vs. extracellular waveforms) is preserved.
* **Long-Range Temporal Context:** Pairs residual dilated local convolutions (`±15 s`) with a bidirectional GRU spanning up to `30 min` chunks (smoothly overlap-blended across chunk boundaries), allowing the model to see surrounding probes and preceding/following waveforms.
* **Biologically Constrained Viterbi Decoding:** Converts frame posteriors through a Numba-accelerated semi-Markov Viterbi decoder that enforces the EPG transition grammar and minimum bout durations learned from training annotations (with tunable `Min-duration scale`, `Prior correction`, and `Switch penalty` controls).
* **Pre-Trained Model Included (`MasterModelv2`):** A pre-trained Context Segmenter (`models/261201_010808.segmenter.MasterModelv2.n=215/best_model.pt`, trained on 215 recordings) is included in the repository so you can test AI segmentation right out of the box.

---

## Quick Start

EPG Studio requires **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**.

1. **Install `uv`** (full guide: [docs.astral.sh/uv/getting-started/installation](https://docs.astral.sh/uv/getting-started/installation/)):
   * **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   * **macOS / Linux (Terminal):**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
   Restart your terminal after installing so `uv` is on your `PATH`.

2. **Clone, install dependencies, and launch:**
   ```bash
   git clone https://github.com/dankunk/EPGstudio.git
   cd EPGstudio
   uv sync
   uv run epg-studio
   ```

> [!NOTE]
> The default `uv.lock` targets **CUDA 12.4** (`cu124`) for Windows/Linux GPU acceleration. If you are on a CPU-only machine, macOS, or a different CUDA version, see the installation notes in [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md#1-installation--launching).

---

## Documentation & Guides

* **[Full User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md):** Step-by-step documentation covering installation, supported file formats and folder structures, scrolling and annotation shortcuts, frequency context (`Spectrogram` & `Ctrl+T`), testing the bundled `MasterModelv2` model, training/fine-tuning models, evaluating model results, and calculating/exporting aphid feeding variables.
* **[Contributing Guide (`CONTRIBUTING.md`)](CONTRIBUTING.md):** Instructions for reporting bugs, requesting features, running tests, and submitting pull requests (including AI-assisted contributions).

---

## License

EPG Studio is open-source software released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Daniel Kunk`). You are free to use, modify, and distribute this software for academic or commercial purposes provided that the copyright and license notice are preserved. If you use EPG Studio in published research or derivative tools, please credit **Daniel Kunk / EPG Studio** along with the foundational EPG references below when reporting feeding variables or DiscoEPG baselines.

## Attribution

* **DiscoEPG (`src/epg_studio/disco.py`, `src/epg_studio/feeding_vars.py`):** Adapted from [HySonLab/ML4Insects](https://github.com/HySonLab/ML4Insects) (`Copyright (c) 2024 HySonLab`, **MIT License**; Dinh et al. 2025, *PLOS ONE* 20(4): e0319484; Quang Dinh et al. 2026, *Smart Agricultural Technology* 13: 101874) with documented bugfixes for `EarlyStopper`, `train_validation_test_split`, `ResNet`, `CNN2D`, and feeding-variable calculations.
* **NPAC-EPGv v1.1 (`src/epg_studio/feeding_vars.py`):** Aphid feeding-variable equations and definitions adapted under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** ([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)) from Garzo, E., Álvarez, A. J., Moreno, A., Walker, G. P., Tjallingii, W. F., & Fereres, A. (2024), *Novel program for automatic calculation of EPG variables*, *Journal of Insect Science*, 24(3): 28 (`DOI: 10.1093/jisesa/ieae063`, Workbook v1.1, 2025).
* **Truncated Waveform Criterion (`src/epg_studio/feeding_vars.py`):** Walker, G. P., Fereres, A., & Tjallingii, W. F. (2024). *Guidelines for conducting, analyzing, and interpreting electrical penetration graph (EPG) experiments on herbivorous piercing-sucking insects*. *Entomologia Experimentalis et Applicata*, 172(7): 564–580 (`DOI: 10.1111/eea.13434`).
* **Foundational Workbook (`src/epg_studio/feeding_vars.py`):** Sarria, E., Cid, M., Garzo, E., & Fereres, A. (2009). *Excel workbook for automatic parameter calculation of EPG data*. *Computers and Electronics in Agriculture*, 67(1–2): 35–42 (`DOI: 10.1016/j.compag.2009.02.006`).
* **Waveform Colour Palette (`src/epg_studio/epg_io.py`):** Based on Paul Tol's colorblind-aware muted/light/vibrant schemes.

---

## Issues & Feedback

Encountered a bug, UI layout issue, file-loading problem, or unexpected model behavior? Please **[open an issue on GitHub](https://github.com/dankunk/EPGstudio/issues)**!

To help us reproduce and fix problems quickly, please follow the issue reporting checklist in **[`CONTRIBUTING.md`](CONTRIBUTING.md#reporting-issues)** (include your EPG Studio version, OS/display scaling, Python/`uv`/PyTorch setup, exact reproduction steps, error tracebacks or Predict-tab logs, and screenshots for UI bugs—without uploading private raw datasets).
