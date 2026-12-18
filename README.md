<h1><img src="src/epg_studio/assets/epg_studio.svg" width="120" align="absmiddle" alt="EPG Studio Logo">&nbsp;&nbsp;EPG Studio</h1>

**Desktop annotation, deep-learning waveform segmentation, and feeding-variable analysis for Electrical Penetration Graph (EPG) recordings.**

[User Guide](docs/USER_GUIDE.md) &nbsp;·&nbsp; [Quick Start](#quick-start) &nbsp;·&nbsp; [AI Models](#ai-tools-whats-new-compared-to-discoepg) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md) &nbsp;·&nbsp; [Report an Issue](#issues--feedback)

[![Release](https://img.shields.io/github/v/release/dankunk/EPGstudio?include_prereleases&label=release&color=e8954f)](https://github.com/dankunk/EPGstudio/releases)
![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![PyQt6 | PyTorch](https://img.shields.io/badge/stack-PyQt6%20%7C%20PyTorch-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-44AA99)](LICENSE)

> [!WARNING]
> **Pre-1.0 Alpha Release (`v0.2.6`) — Back Up Your Data First**
>
> EPG Studio is currently below `1.0.0` and is an active **alpha release**. Before using EPG Studio on important experiments:
> 1. **Back up your raw recordings and `.ANA` files** and work on **copies of your data** first before using it for mission-critical workflows.
> 2. **Verify all AI predictions and calculated feeding variables manually**—always review predictions in the annotation editor before exporting statistics or publishing results.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/main_workspace_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/main_workspace_light.jpg">
    <img alt="EPG Studio main workspace showing an 8-hour recording overview, zoomed waveform trace (pd, C, E1), live 0–25 Hz spectrogram, and interactive annotation table" src="docs/images/main_workspace_dark.jpg" width="800">
  </picture>
  <p><em>Main workspace: full-recording overview bar, peak-envelope signal trace with drag-and-drop markers (<code>pd</code>, <code>C</code>, <code>E1</code>), live 0–25 Hz STFT spectrogram, and Workflow annotation dock.</em></p>
</div>

---

## Key Features & Quality-of-Life Highlights

* **Smooth Multi-Hour Navigation & Easy Scrolling:** Peak-envelope downsampling renders 8-hour to 24-hour+ recordings smoothly. Navigate with click-to-seek on the overview bar, **mouse wheel** time zoom, **`Shift+Wheel`** voltage pan, **`Ctrl+Wheel`** voltage zoom, horizontal/vertical scrollbars, window presets (`W` to snap), `Fit Y` (`F`), and full keyboard shortcuts (`Left`/`Right`, `PgUp`/`PgDown`, `=`/`-`, `Shift+Left`/`Shift+Right`, `Ctrl+Left`/`Ctrl+Right`).
* **Fast Drag-and-Drop Annotation:** Insert waveforms and end-of-recording markers with single keys (`1`–`9`, `F10`, `F12`, plus `⇥ Trace end`; names, codes, colors, and keys are all customizable via `Ctrl+,`), **drag and drop transition markers** directly on the signal trace, right-click markers or table rows to re-label/delete, double-click `Wave` or `Start (s)` cells to edit inline, undo/redo up to 200 edits (`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`), and validate against EPG transition grammar live.
* **Live Frequency Context While Annotating:** Embedded `0–25 Hz` STFT **Spectrogram** synchronized under the trace (`<= 30 min` windows) plus a non-modal **Spectral Power** popup (`Ctrl+T`) for inspecting dominant waveform frequencies.
* **Built-In Aphid Feeding Variables (`Ctrl+Shift+F`):** Pure-Python engine computing all **126** feeding variables (`124` active NPAC-EPGv v1.1 variables + `d_2ndPr` and `n_veryshortPr` from DiscoEPG), with Walker et al. (2024) truncated waveform handling, `overall` / `discrete` hourly / `cumulative` hourly modes, Long & Wide views, and `.csv` / multi-sheet `.xlsx` export.
* **Dark & Light Themes:** Switch themes live from the toolbar or `View -> Theme` (saved across sessions).

---

## Interface & Feature Previews

*Screenshots automatically adapt to your GitHub Dark or Light theme.*

### Real-Time Spectral Power & 2D Spectrogram (`Ctrl+T`)

Inspect frequency-domain signatures (e.g., phloem salivation `E1`, ingestion `E2`, xylem `G`, and `pd` transitions) alongside your waveform trace, with live window-mean PSD, peak frequency detection, instantaneous cursor slice, and a synchronized 2D spectrogram.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/spectral_power_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/spectral_power_light.jpg">
    <img alt="EPG Studio Spectral Power popup showing frequency vs spectral power (dB) with dominant peak marker at 4.49 Hz and 2D spectrogram" src="docs/images/spectral_power_dark.jpg" width="720">
  </picture>
</div>

### Aphid Feeding Variables Calculator (`Ctrl+Shift+F`)

Compute all 126 feeding-behavior variables from reviewed `.ANA` files or the active Manual track in milliseconds, assign treatment labels, toggle Long/Wide views with live search and tooltips, and export to UTF-8 `.csv` or multi-sheet `.xlsx` (`Results`, `Variable_Definitions`, `Run_Info`).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/feeding_variables_dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/feeding_variables_light.jpg">
    <img alt="EPG Studio Aphid Feeding Variables dialog showing computed NPAC-EPGv v1.1 variables, Walker et al. (2024) truncation option, and CSV/XLSX export buttons" src="docs/images/feeding_variables_dark.jpg" width="720">
  </picture>
</div>

### Dark & Light Mode Support

<details>
<summary>Click to view Dark and Light modes side by side</summary>
<br>
<div align="center">
  <img alt="EPG Studio in Dark mode" src="docs/images/main_workspace_dark.jpg" width="48%">
  &nbsp;
  <img alt="EPG Studio in Light mode" src="docs/images/main_workspace_light.jpg" width="48%">
</div>
</details>

---

## AI Tools: What's New Compared to DiscoEPG

EPG Studio ships with both a **new Context Segmenter (`EPGContextSegmenter`, recommended)** and a **faithful, bug-fixed PyTorch port of DiscoEPG** (`ResNet`, `CNN1D`, `MLP`, `CNN2D`) so you can compare baselines or load existing pickled DiscoEPG checkpoints directly.

| Capability | DiscoEPG (Sliding Windows) | EPG Studio (`EPGContextSegmenter`) |
| :--- | :--- | :--- |
| **Temporal Resolution** | Independent `10.24 s` windows | **`0.25 s` frames (4 Hz)** — 40× finer boundaries & short `pd` capture |
| **Signal Encoding** | Single feature view (`raw`, `fft`, or `spectrogram`), MinMax-scaled | **Multi-view encoder** (`0.4–25 Hz` log power spectrum + voltage stats + raw convolutions + **fine `pd`/boundary branch**), preserving DC voltage level |
| **Temporal Context** | None (each `10.24 s` window classified independently) | **Local (`±15 s` dilated ResBlocks) + long-range (`30 min` BiGRU)** with smooth cosine overlap-blending |
| **Sequence Decoding** | Raw window-level argmax | **Numba-accelerated semi-Markov Viterbi decoder** enforcing EPG transition grammar and learned minimum bout durations |
| **Pre-Trained Model** | Bring your own checkpoint | **Bundled `MasterModelv2`** (`models/261201_010808.segmenter.MasterModelv2.n=215/best_model.pt`, trained on 215 recordings) ready for immediate prediction and fine-tuning |

---

## Quick Start

EPG Studio requires **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**.

1. **Install `uv`** ([full installation guide](https://docs.astral.sh/uv/getting-started/installation/)):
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
> The default `uv.lock` targets **CUDA 12.4** (`cu124`) for Windows/Linux GPU acceleration (and falls back automatically to CPU if no compatible GPU is detected). For macOS or CPU-only installation notes, see [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md#1-installation--launching).

---

## Documentation & Contributing

* **[Full User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md):** Complete walkthrough covering installation, supported file formats and folder structures, navigation and annotation shortcuts, frequency context (`Spectrogram` & `Ctrl+T`), testing the bundled `MasterModelv2` model, training/fine-tuning models, evaluating model results, and calculating/exporting aphid feeding variables.
* **[Contributing Guide (`CONTRIBUTING.md`)](CONTRIBUTING.md):** Guidelines for reporting bugs, requesting features, running the automated test suite, and submitting pull requests (including AI-assisted contributions).

---

## Roadmap & Upcoming Publication

* **Method Paper (Coming Soon):** A manuscript describing **EPG Studio** and the **`EPGContextSegmenter`** architecture, training pipeline, and benchmark evaluations in greater detail is currently in preparation.
* **Release Milestones:** Following our **alpha (`v0.2.x-alpha`)** releases, we are working toward a **beta release** (incorporating early user feedback, cross-platform packaging improvements, and workflow polish) and ultimately a stable **`v1.0.0` release**.

---

## Citation

If you use EPG Studio in your research or derivative tools, please cite this GitHub release as:

```bibtex
@misc{kunk2026epgstudio,
  author       = {Kunk, Daniel and Nalam, Vamsi},
  title        = {{EPG Studio}: Desktop Annotation, Deep-Learning Waveform Segmentation, and Feeding-Variable Analysis for Electrical Penetration Graph (EPG) Recordings},
  year         = {2026},
  version      = {v0.2.6-alpha},
  howpublished = {\url{https://github.com/dankunk/EPGstudio/releases/tag/v0.2.6-alpha}},
  url          = {https://github.com/dankunk/EPGstudio},
  note         = {GitHub release, version 0.2.6-alpha}
}
```

When reporting calculated feeding variables or DiscoEPG baselines, please also cite the foundational references listed under [License & Attribution](#license--attribution) below.

---

## License & Attribution

EPG Studio is open-source software released under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Daniel Kunk`). You are free to use, modify, and distribute this software for academic or commercial purposes provided the copyright and license notice are preserved. If you use EPG Studio in published research or derivative tools, please credit **Daniel Kunk & Vamsi Nalam / EPG Studio** along with the foundational EPG references below when reporting feeding variables or DiscoEPG baselines.

* **DiscoEPG (`src/epg_studio/disco.py`, `src/epg_studio/feeding_vars.py`):** Adapted from [HySonLab/ML4Insects](https://github.com/HySonLab/ML4Insects) (`Copyright (c) 2024 HySonLab`, **MIT License**; Dinh et al. 2025, *PLOS ONE* 20(4): e0319484; Quang Dinh et al. 2026, *Smart Agricultural Technology* 13: 101874) with documented bugfixes for `EarlyStopper`, `train_validation_test_split`, `ResNet`, `CNN2D`, and feeding-variable calculations.
* **NPAC-EPGv v1.1 (`src/epg_studio/feeding_vars.py`):** Aphid feeding-variable equations and definitions adapted under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** ([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)) from Garzo, E., Álvarez, A. J., Moreno, A., Walker, G. P., Tjallingii, W. F., & Fereres, A. (2024), *Novel program for automatic calculation of EPG variables*, *Journal of Insect Science*, 24(3): 28 (`DOI: 10.1093/jisesa/ieae063`, Workbook v1.1, 2025).
* **Truncated Waveform Criterion (`src/epg_studio/feeding_vars.py`):** Walker, G. P., Fereres, A., & Tjallingii, W. F. (2024). *Guidelines for conducting, analyzing, and interpreting electrical penetration graph (EPG) experiments on herbivorous piercing-sucking insects*. *Entomologia Experimentalis et Applicata*, 172(7): 564–580 (`DOI: 10.1111/eea.13434`).
* **Foundational Workbook (`src/epg_studio/feeding_vars.py`):** Sarria, E., Cid, M., Garzo, E., & Fereres, A. (2009). *Excel workbook for automatic parameter calculation of EPG data*. *Computers and Electronics in Agriculture*, 67(1–2): 35–42 (`DOI: 10.1016/j.compag.2009.02.006`).
* **Waveform Colour Palette (`src/epg_studio/epg_io.py`):** Based on Paul Tol's colorblind-aware muted/light/vibrant schemes.

---

## Issues & Feedback

Encountered a bug, UI layout issue, file-loading problem, or unexpected model behavior? Please **[open an issue on GitHub](https://github.com/dankunk/EPGstudio/issues)**!

To help us reproduce and fix problems quickly, please follow the issue reporting checklist in **[`CONTRIBUTING.md`](CONTRIBUTING.md#reporting-issues)** (include your EPG Studio version, OS/display scaling, Python/`uv`/PyTorch setup, exact reproduction steps, error tracebacks or Predict-tab logs, and screenshots for UI bugs—without uploading private raw datasets).
