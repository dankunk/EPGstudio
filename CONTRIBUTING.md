# Contributing to EPG Studio

Thank you for helping improve **EPG Studio**! Because EPG Studio is still in **pre-1.0 alpha (`v0.2.5`)**, thoughtful bug reports, documentation improvements, tests, and code fixes make a huge difference.

## AI-Assisted Contributions Policy

**Contributions—including AI-assisted contributions—are welcome!**
Whether you use coding assistants to help diagnose an issue, write tests, or draft a fix, you are welcome to contribute **provided you meet the following standards**:

1. **Understand and verify every line:** You are responsible for the quality, correctness, and safety of any code you submit. Do not open PRs with unreviewed or untested AI-generated diffs.
2. **Disclose AI assistance when relevant:** If a PR or bug analysis was substantially AI-assisted, note it briefly in the PR description along with what you manually verified.
3. **Fully document the issue and the fix:** Both bug reports and pull requests must include complete, reproducible documentation (see sections below).

---

## Reporting Issues

Before opening a new issue, check existing [GitHub Issues](https://github.com/dankunk/EPGstudio/issues) to avoid duplicates. When filing a bug report, **please include all of the following**:

1. **Environment Details:**
   * EPG Studio version (e.g. `v0.2.5`) or git commit hash (`git rev-parse --short HEAD`)
   * Operating system and version (e.g. Windows 11, Ubuntu 24.04, macOS 15)
   * Display resolution and OS scaling factor (e.g. `1920x1080 @ 125%`, especially for UI/layout issues)
   * Python version, `uv` version, PyTorch version, and whether running on CUDA GPU or CPU
2. **Exact Reproduction Steps:**
   * Step-by-step instructions starting from launching `uv run epg-studio`
   * What data format was loaded (`.D0x`, `.A0x`, `.csv`, `.ANA` encoding) and sampling rate (e.g., `100 Hz`), without sharing private datasets
3. **Expected vs. Actual Behavior:**
   * What you expected to happen and what happened instead
4. **Logs, Tracebacks & Screenshots:**
   * Full terminal traceback or messages from the **Predict** tab **Log** box
   * Screenshots or short screen recordings for any UI, clipping, plotting, or theme issues
5. **Data Privacy:**
   * **Never upload private or unpublished raw recordings or `.ANA` files** unless you intentionally want them public. Prefer minimal synthetic snippets or anonymized folder trees.

---

## Submitting Fixes & Pull Requests

### 1. Local Development Setup
```bash
git clone https://github.com/dankunk/EPGstudio.git
cd EPGstudio
uv sync
```

### 2. Run the Automated Test Suite
Before and after making changes, run the full `unittest` suite (headless offscreen Qt supported):
```powershell
# Windows PowerShell
$env:QT_QPA_PLATFORM="offscreen"
uv run python -m unittest discover -s tests -v
```
```bash
# macOS / Linux
QT_QPA_PLATFORM=offscreen uv run python -m unittest discover -s tests -v
```
For UI changes, also launch the app (`uv run epg-studio`) and verify interactively in both **Dark** and **Light** modes across different window/dock widths.

### 3. Documenting Your Fix in a Pull Request
Every pull request must clearly document:
* **Linked Issue:** Reference the issue number (`Fixes #<id>`), or explain the bug/improvement in full if no issue existed.
* **Root Cause:** Explain *why* the bug occurred (e.g., which widget layout constraint, I/O edge case, or model/decoder assumption failed).
* **Summary of Changes:** List modified files and summarize what changed and why.
* **Verification Evidence:**
  * Exact test commands run and their passing results.
  * New or updated unit/UI tests covering the fix (so regressions are caught automatically).
  * Before/after screenshots for any UI change.
* **Scope Discipline:** Keep PRs focused on one bug or feature, preserve existing comments/docstrings unless updating inaccurate ones, and never commit raw data (`.D0x`/`.A0x`/`.ANA`), local paths, or large model checkpoints (`models/**/last_model.pt`).

---

## Codebase Overview (`src/epg_studio/`)

| Module | Responsibility |
| :--- | :--- |
| `app.py` | `EPGStudio` main window, menus, toolbar, Workflow dock, shortcut wiring |
| `ui_controllers.py` | `PlotViewportController`, `AnnotationController`, `WorkflowController` |
| `widgets.py` | `AnnotationTableView`, `AnnotationTableModel`, `MarkerLayer`, `SegmentBand`, `TrainingMonitor`, wheel guards |
| `epg_io.py` | Stylet+ `.D0x`/`.A0x`/text & `.ANA` I/O, sampling-rate detection, `scan_recordings`, grammar rules |
| `segmenter.py`, `decoding.py`, `training.py` | `EPGContextSegmenter`, overlap-blended inference, Numba semi-Markov Viterbi decoder, training loop |
| `disco.py` | PyTorch port of `DiscoEPG` (`ResNet`, `CNN1D`, `MLP`, `CNN2D`) |
| `inference.py` | `load_predictor`, `PredictorCache`, `list_runs` |
| `evaluation.py`, `metrics.py` | Sample/event/boundary/grammar metrics and `EvaluationDialog` |
| `feeding_vars.py`, `feeding_dialog.py` | NPAC-EPGv v1.1 + DiscoEPG feeding-variable engine and `FeedingVariablesDialog` |
| `spectrogram_dialog.py` | Non-modal `Spectral Power` & 2D spectrogram popup (`Ctrl+T`) |
| `dataset_selection.py`, `dataset_dialog.py` | In-memory dataset/recording filtering and stratified splitting |
| `settings_dialog.py`, `theme.py` | Waveform/key/color customization and Dark/Light themes |
| `workers.py` | `TaskWorker` background `QThread` runner for non-blocking I/O, spectrograms, training, and prediction |
