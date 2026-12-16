"""Application-wide dark and light themes (palette, stylesheet, pyqtgraph defaults)."""
from __future__ import annotations

from typing import Dict

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

import pyqtgraph as pg

THEMES: Dict[str, Dict[str, object]] = {
    "dark": {
        "BG": "#14181d",
        "PANEL": "#1a1f26",
        "SURFACE": "#212831",
        "RAISED": "#29313b",
        "HOVER": "#323c48",
        "PRESSED": "#262e37",
        "ALT_ROW": "#252c36",
        "BORDER": "#323b46",
        "BORDER_HOVER": "#3e4955",
        "TEXT": "#d9dfe7",
        "MUTED": "#8d98a5",
        "DISABLED": "#5f6973",
        "ACCENT": "#4fa3e0",
        "ACCENT_DIM": "#2f6e9c",
        "ACCENT_HOVER": "#3a82b8",
        "DANGER": "#d9665b",
        "DANGER_BG": "#5a2d2a",
        "DANGER_HOVER": "#6e3531",
        "DANGER_TEXT": "#ffffff",
        "SUCCESS": "#5fb37a",
        "WARNING": "#d8a657",
        "PLOT_BG": "#0f1216",
        "PLOT_FG": "#a9b3be",
        "PLOT_AXIS": "#4b5665",
        "GRID_ALPHA": 0.22,
        "TRACE_COLOR": "#e6ebf0",
        "OVERVIEW_TRACE_COLOR": "#6f8db0",
        "HOVER_LINE_COLOR": (230, 200, 80, 140),
        "LABEL_FILL": (16, 20, 26, 220),
        "MARKER_EMPH": "#ffffff",
        "REGION_BRUSH": (79, 163, 224, 45),
        "SCROLL_HOVER": "#3a4552",
        "LEGEND_BG": (16, 20, 26, 200),
        "POWER_LINE": "#f5c542",
        "POWER_INSTANT": "#ff7a59",
    },
    "light": {
        "BG": "#f3f5f8",
        "PANEL": "#ffffff",
        "SURFACE": "#ffffff",
        "RAISED": "#e9eef4",
        "HOVER": "#dce4ee",
        "PRESSED": "#ced9e6",
        "ALT_ROW": "#f6f8fb",
        "BORDER": "#cfd7e2",
        "BORDER_HOVER": "#9eb0c4",
        "TEXT": "#1b222c",
        "MUTED": "#5a6676",
        "DISABLED": "#99a3b0",
        "ACCENT": "#1f74b8",
        "ACCENT_DIM": "#287ec2",
        "ACCENT_HOVER": "#1c68a5",
        "DANGER": "#c8433a",
        "DANGER_BG": "#fdebe9",
        "DANGER_HOVER": "#f9d6d2",
        "DANGER_TEXT": "#8f221b",
        "SUCCESS": "#257d47",
        "WARNING": "#b57012",
        "PLOT_BG": "#ffffff",
        "PLOT_FG": "#354050",
        "PLOT_AXIS": "#8a96a6",
        "GRID_ALPHA": 0.28,
        "TRACE_COLOR": "#182230",
        "OVERVIEW_TRACE_COLOR": "#4d6d94",
        "HOVER_LINE_COLOR": (196, 124, 0, 190),
        "LABEL_FILL": (255, 255, 255, 235),
        "MARKER_EMPH": "#101620",
        "REGION_BRUSH": (31, 116, 184, 38),
        "SCROLL_HOVER": "#bac6d6",
        "LEGEND_BG": (255, 255, 255, 230),
        "POWER_LINE": "#1f74b8",
        "POWER_INSTANT": "#d9532f",
    },
}

CURRENT_THEME = "dark"

# Module-level colour tokens updated in place whenever apply_theme() runs.
BG = ""
PANEL = ""
SURFACE = ""
RAISED = ""
HOVER = ""
PRESSED = ""
ALT_ROW = ""
BORDER = ""
BORDER_HOVER = ""
TEXT = ""
MUTED = ""
DISABLED = ""
ACCENT = ""
ACCENT_DIM = ""
ACCENT_HOVER = ""
DANGER = ""
DANGER_BG = ""
DANGER_HOVER = ""
DANGER_TEXT = ""
SUCCESS = ""
WARNING = ""
PLOT_BG = ""
PLOT_FG = ""
PLOT_AXIS = ""
GRID_ALPHA = 0.30
TRACE_COLOR = ""
OVERVIEW_TRACE_COLOR = ""
HOVER_LINE_COLOR = (230, 200, 80, 140)
LABEL_FILL = (16, 20, 26, 220)
MARKER_EMPH = ""
REGION_BRUSH = (79, 163, 224, 45)
SCROLL_HOVER = ""
LEGEND_BG = (16, 20, 26, 200)
POWER_LINE = ""
POWER_INSTANT = ""
STYLESHEET = ""


def _sync_tokens(mode: str) -> Dict[str, object]:
    global CURRENT_THEME, STYLESHEET
    key = "light" if str(mode).lower() == "light" else "dark"
    CURRENT_THEME = key
    t = THEMES[key]
    g = globals()
    for k, v in t.items():
        g[k] = v
    STYLESHEET = build_stylesheet(t)
    return t


def build_stylesheet(t: Dict[str, object]) -> str:
    return f"""
QWidget {{ color: {t['TEXT']}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {t['BG']}; }}
QToolTip {{ background: {t['RAISED']}; color: {t['TEXT']}; border: 1px solid {t['BORDER']}; padding: 4px 6px; }}

QMenuBar {{ background: {t['PANEL']}; border-bottom: 1px solid {t['BORDER']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {t['RAISED']}; }}
QMenu {{ background: {t['PANEL']}; border: 1px solid {t['BORDER']}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 14px; border-radius: 3px; }}
QMenu::item:selected {{ background: {t['ACCENT_DIM']}; color: #ffffff; }}
QMenu::separator {{ height: 1px; background: {t['BORDER']}; margin: 4px 6px; }}

QToolBar {{ background: {t['PANEL']}; border: none; border-bottom: 1px solid {t['BORDER']}; padding: 3px 6px; spacing: 4px; }}
QToolBar QToolButton {{ padding: 4px 8px; border-radius: 4px; }}
QToolBar QToolButton:hover {{ background: {t['RAISED']}; }}
QToolBar QToolButton:checked {{ background: {t['ACCENT_DIM']}; color: #ffffff; }}
QToolBar QLabel {{ color: {t['MUTED']}; padding: 0 2px; }}
QToolBar::separator {{ width: 1px; background: {t['BORDER']}; margin: 4px 6px; }}

QStatusBar {{ background: {t['PANEL']}; border-top: 1px solid {t['BORDER']}; color: {t['MUTED']}; }}
QStatusBar QLabel {{ color: {t['MUTED']}; padding: 0 6px; }}

QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {t['PANEL']}; padding: 6px 8px; border-bottom: 1px solid {t['BORDER']}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {t['BORDER']}; background: {t['BG']}; }}
QTabBar::tab {{ background: transparent; color: {t['MUTED']}; padding: 7px 14px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {t['TEXT']}; border-bottom: 2px solid {t['ACCENT']}; }}
QTabBar::tab:hover:!selected {{ color: {t['TEXT']}; }}

QGroupBox {{ border: 1px solid {t['BORDER']}; border-radius: 6px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {t['MUTED']}; }}

QPushButton {{ background: {t['RAISED']}; border: 1px solid {t['BORDER']}; border-radius: 4px; padding: 5px 10px; }}
QPushButton:hover {{ background: {t['HOVER']}; border-color: {t['BORDER_HOVER']}; }}
QPushButton:pressed {{ background: {t['PRESSED']}; }}
QPushButton:disabled {{ color: {t['DISABLED']}; background: {t['SURFACE']}; border-color: {t['BORDER']}; }}
QPushButton[role="primary"] {{ background: {t['ACCENT_DIM']}; border-color: {t['ACCENT']}; color: white; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: {t['ACCENT_HOVER']}; }}
QPushButton[role="primary"]:disabled {{ background: {t['SURFACE']}; border-color: {t['BORDER']}; color: {t['DISABLED']}; }}
QPushButton[role="danger"] {{ background: {t['DANGER_BG']}; border-color: {t['DANGER']}; color: {t['DANGER_TEXT']}; }}
QPushButton[role="danger"]:hover {{ background: {t['DANGER_HOVER']}; }}
QPushButton[role="wave"] {{ text-align: left; padding: 4px 6px; font-weight: 600; }}
QPushButton[role="warning-link"] {{ text-align: left; color: {t['WARNING']}; background: transparent; border: none; padding: 2px; }}
QPushButton[role="warning-link"]:hover {{ text-decoration: underline; background: transparent; }}
QPushButton[role="accent-link"] {{ text-align: left; color: {t['ACCENT']}; background: transparent; border: none; padding: 0px; }}
QPushButton[role="accent-link"]:hover {{ text-decoration: underline; background: transparent; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {t['SURFACE']}; border: 1px solid {t['BORDER']}; border-radius: 4px; padding: 3px 6px;
    selection-background-color: {t['ACCENT_DIM']}; selection-color: #ffffff; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {t['ACCENT']}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {t['PANEL']}; border: 1px solid {t['BORDER']};
                               selection-background-color: {t['ACCENT_DIM']}; selection-color: #ffffff; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 14px; }}

QCheckBox, QRadioButton {{ spacing: 6px; }}
QAbstractSpinBox[stepper="true"] {{ padding-left: 6px; padding-right: 6px; }}
QAbstractSpinBox[stepper="true"]::up-button, QAbstractSpinBox[stepper="true"]::down-button {{ width: 0px; border: none; }}
QAbstractSpinBox[stepper="true"]::up-arrow, QAbstractSpinBox[stepper="true"]::down-arrow {{ width: 0px; height: 0px; }}
QToolButton[role="step"] {{ background: {t['RAISED']}; border: 1px solid {t['BORDER']}; border-radius: 4px;
                           font-weight: 600; padding: 0; min-height: 22px; }}
QToolButton[role="step"]:hover {{ background: {t['HOVER']}; border-color: {t['ACCENT']}; }}
QToolButton[role="step"]:pressed {{ background: {t['ACCENT_DIM']}; color: #ffffff; }}

QToolButton[role="nav"] {{ background: {t['RAISED']}; border: 1px solid {t['BORDER']}; border-radius: 4px;
                          padding: 2px 7px; min-height: 20px; font-size: 9pt; }}
QToolButton[role="nav"]:hover {{ background: {t['HOVER']}; border-color: {t['ACCENT']}; }}
QToolButton[role="nav"]:pressed {{ background: {t['ACCENT_DIM']}; color: #ffffff; }}
QToolButton[role="nav"]:disabled {{ color: {t['DISABLED']}; background: {t['SURFACE']}; border-color: {t['BORDER']}; }}
QFrame[role="navbar"] {{ background: {t['PANEL']}; border-top: 1px solid {t['BORDER']}; border-bottom: 1px solid {t['BORDER']}; }}

QTableView {{ background: {t['SURFACE']}; alternate-background-color: {t['ALT_ROW']}; border: 1px solid {t['BORDER']};
             gridline-color: {t['BORDER']}; selection-background-color: {t['ACCENT_DIM']}; selection-color: white; }}
QHeaderView::section {{ background: {t['PANEL']}; color: {t['MUTED']}; padding: 4px 5px; border: none;
                       border-right: 1px solid {t['BORDER']}; border-bottom: 1px solid {t['BORDER']}; }}
QTableCornerButton::section {{ background: {t['PANEL']}; border: none; }}

QProgressBar {{ background: {t['SURFACE']}; border: 1px solid {t['BORDER']}; border-radius: 4px; height: 14px;
               text-align: center; color: {t['TEXT']}; font-size: 8pt; }}
QProgressBar::chunk {{ background: {t['ACCENT_DIM']}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {t['RAISED']}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {t['SCROLL_HOVER']}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {t['RAISED']}; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {t['SCROLL_HOVER']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {t['BG']}; }}
QSplitter::handle:vertical {{ height: 5px; }}
QSplitter::handle:horizontal {{ width: 5px; }}
QSplitter::handle:hover {{ background: {t['ACCENT_DIM']}; }}

QLabel[role="muted"] {{ color: {t['MUTED']}; }}
QLabel[role="warning"] {{ color: {t['WARNING']}; }}
QLabel[role="title"] {{ font-size: 11pt; font-weight: 600; }}
QLabel[role="metric"] {{ font-size: 15pt; font-weight: 600; }}
QFrame[role="card"] {{ background: {t['PANEL']}; border: 1px solid {t['BORDER']}; border-radius: 6px; }}
QFrame[role="info"] {{ background: {t['PANEL']}; border: 1px solid {t['BORDER']}; border-radius: 6px; }}
QFrame[role="hline"] {{ color: {t['BORDER']}; }}
"""


def current_theme() -> str:
    return CURRENT_THEME


def apply_theme(app: QApplication, mode: str = "dark") -> None:
    t = _sync_tokens(mode)
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, t["BG"]),
        (QPalette.ColorRole.WindowText, t["TEXT"]),
        (QPalette.ColorRole.Base, t["SURFACE"]),
        (QPalette.ColorRole.AlternateBase, t["ALT_ROW"]),
        (QPalette.ColorRole.Text, t["TEXT"]),
        (QPalette.ColorRole.Button, t["RAISED"]),
        (QPalette.ColorRole.ButtonText, t["TEXT"]),
        (QPalette.ColorRole.Light, t["PANEL"]),
        (QPalette.ColorRole.Midlight, t["RAISED"]),
        (QPalette.ColorRole.Mid, t["BORDER"]),
        (QPalette.ColorRole.Dark, t["BORDER_HOVER"]),
        (QPalette.ColorRole.Shadow, t["MUTED"]),
        (QPalette.ColorRole.Highlight, t["ACCENT_DIM"]),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, t["RAISED"]),
        (QPalette.ColorRole.ToolTipText, t["TEXT"]),
        (QPalette.ColorRole.PlaceholderText, t["MUTED"]),
        (QPalette.ColorRole.Link, t["ACCENT"]),
    ]:
        pal.setColor(role, QColor(str(color)))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(str(t["DISABLED"])))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
    pg.setConfigOptions(background=PLOT_BG, foreground=PLOT_FG, antialias=False, useOpenGL=False)


def _enable_major_only_grid(ax: pg.AxisItem) -> None:
    """Restrict an AxisItem to major tick/gridline levels so minor sub-grids don't clutter the plot."""
    if getattr(ax, "_epg_major_only", False):
        return
    orig_tick_values = ax.tickValues

    def _major_tick_values(minVal, maxVal, size):
        levels = orig_tick_values(minVal, maxVal, size)
        if not levels:
            return levels
        if len(levels[0][1]) >= 2 or len(levels) == 1:
            return levels[:1]
        return levels[:2]

    ax.tickValues = _major_tick_values
    ax._epg_major_only = True


def style_plot(pw: pg.PlotWidget, title: str = "") -> None:
    """Consistent axis styling for plot widgets (supports live theme switching)."""
    pw.setBackground(PLOT_BG)
    pi = pw.getPlotItem()
    if title:
        pi.setTitle(f"<span style='color:{MUTED}; font-size:9pt'>{title}</span>")
    for name in ("left", "bottom", "right", "top"):
        ax = pi.getAxis(name)
        ax.enableAutoSIPrefix(False)
        ax.setPen(pg.mkPen(PLOT_AXIS))
        ax.setTextPen(pg.mkPen(PLOT_FG))
        ax.setStyle(tickLength=-4)
        _enable_major_only_grid(ax)
    pi.showGrid(x=True, y=True, alpha=GRID_ALPHA)
    pw.setMenuEnabled(False)
    pi.hideButtons()


def set_role(widget, role: str):
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget


# Initialize dark tokens at import time so theme.* constants are always populated.
_sync_tokens("dark")
