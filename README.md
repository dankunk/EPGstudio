# EPG-Studio (ContextEPG)

**EPG-Studio** is a high-performance Electrical Penetration Graph (EPG) annotation suite and AI segmentation pipeline. 

This repository contains a prototype build designed to bridge legacy Stylet+ workflows with modern sequence-to-sequence deep learning tools. EPG-Studio uses hardware-accelerated rendering to handle multi-million-point time series at 60 FPS and features a multi-paradigm PyTorch engine (1D U-Net / Context Models) for automated waveform classification. As a prototype, it lays the groundwork for full integration with advanced AI segmentation and classification models.

## Core Functionality

* **High-Speed Rendering & Bounded Navigation:** 
  Utilizes CPU peak-envelope downsampling to render full 8-hour (2.8+ million sample) recordings seamlessly. The top overview bar supports click-to-seek navigation, and the main trace features a locked Y-axis (default -5 mV to 5 mV) with horizontal-only scroll-wheel zooming to prevent infinite vertical scaling.
* **Intuitive Annotation Mechanics:** 
  Includes dual cursors (a dynamic hover cursor and a pinned static cursor). Pressing hotkeys (`1`-`7`) drops annotation markers at your selected cursor. Transition boundaries are rendered as vertical lines with a grabbable left-aligned flag (e.g., `NP`, `C`, `E1`), which can be dragged left or right to fine-tune sub-second boundaries.
* **On-Demand STFT Spectrograms:** 
  Press `S` to instantly generate a high-resolution, overflow-safe spectrogram (0-25 Hz) of your current view window or cursor location. This is crucial for distinguishing 4-8 Hz `E1`/`E2` patterns and `pd` subphases.
* **Stylet+ Compatibility & Hourly Stepping:** 
  Native support for parsing binary `.D0x` recordings, `.csv`/`.txt` data, and Stylet+ `.ANA` annotation files. The suite detects sequential hourly files (e.g., `.D01` to `.D02`) and provides top-bar buttons (or `Ctrl+Left/Right`) to step through them seamlessly.
* **Integrated AI Workflows:** 
  Export DiscoEPG-compatible project configurations directly from the GUI. The application includes scaffolding for executing PyTorch 1D U-Net and Context model inference via background worker threads, automatically converting dense predictions into interactive `.ANA` markers.

## AI Architecture Prototype

The suite includes functional scaffolding for three distinct AI segmentation architectures:
1. **DiscoCNN1D:** A sliding-window baseline mimicking legacy 10-second classifier logic.
2. **EPGUNet1D:** A dense sample-to-sample 1D U-Net preserving exact sub-second boundaries (e.g., potential drops).
3. **ContextEPGNet:** A hybrid architecture linking local U-Net features with a global sequence-level Transformer to enforce biological probing state grammar across multi-minute time scales.

## Installation and Execution

This project uses [uv](https://github.com/astral-sh/uv) for fast dependency management and execution.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dankunk/ContextEPG.git
   cd ContextEPG
   ```

2. **Run the application (uv will automatically sync dependencies):**
   ```bash
   uv run epg-studio
   ```

## Directory Structure & Data Loading

The application automatically creates and defaults to an `epgData/` directory in the project root. 
* Place your raw recordings (`.D01`, `.csv`, `.txt`) and existing `.ANA` files inside `epgData/`. 
* When opening a recording, EPG-Studio will automatically look for and load a matching `.ANA` file if it shares the exact same base filename.

## Hotkeys & Controls

| Action | Control / Hotkey |
| :--- | :--- |
| **Place Static Cursor** | Left-Click anywhere on the waveform |
| **Annotate Waveform** | Keys `1` through `7` (Drops marker at the active target cursor) |
| **Fine-Tune Marker** | Drag the colored square flag left or right |
| **Spectrogram Snapshot**| Key `S` |
| **Next/Prev Hour (.D0x)**| `Ctrl+Right` / `Ctrl+Left` |
| **Zoom Time Axis** | Mouse Scroll Wheel |
| **Pan Signal** | Middle-Click Drag (or Left-Click Drag on background) |
| **Jump to Time** | Left-Click the top Overview Bar |

*This tool was generated in colaboration with Google Gemini 4 - Argon.*