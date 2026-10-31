"""Application-wide dark theme (palette, stylesheet, pyqtgraph defaults)."""
from __future__ import annotations

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication

import pyqtgraph as pg

BG = "#14181d"
PANEL = "#1a1f26"
SURFACE = "#212831"
RAISED = "#29313b"
BORDER = "#323b46"
TEXT = "#d9dfe7"
MUTED = "#8d98a5"
ACCENT = "#4fa3e0"
ACCENT_DIM = "#2f6e9c"
DANGER = "#d9665b"
SUCCESS = "#5fb37a"
WARNING = "#d8a657"
PLOT_BG = "#0f1216"
PLOT_FG = "#a9b3be"
GRID_ALPHA = 0.18

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}

QMenuBar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {RAISED}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 14px; border-radius: 3px; }}
QMenu::item:selected {{ background: {ACCENT_DIM}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}

QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER}; padding: 3px 6px; spacing: 4px; }}
QToolBar QToolButton {{ padding: 4px 8px; border-radius: 4px; }}
QToolBar QToolButton:hover {{ background: {RAISED}; }}
QToolBar QToolButton:checked {{ background: {ACCENT_DIM}; }}
QToolBar QLabel {{ color: {MUTED}; padding: 0 2px; }}
QToolBar::separator {{ width: 1px; background: {BORDER}; margin: 4px 6px; }}

QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 6px; }}

QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {PANEL}; padding: 6px 8px; border-bottom: 1px solid {BORDER}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {BORDER}; background: {BG}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 14px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}

QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}

QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 4px; padding: 5px 10px; }}
QPushButton:hover {{ background: #323c48; border-color: #3e4955; }}
QPushButton:pressed {{ background: #262e37; }}
QPushButton:disabled {{ color: #5f6973; background: {SURFACE}; border-color: {SURFACE}; }}
QPushButton[role="primary"] {{ background: {ACCENT_DIM}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: #3a82b8; }}
QPushButton[role="primary"]:disabled {{ background: {SURFACE}; border-color: {SURFACE}; color: #5f6973; }}
QPushButton[role="danger"] {{ background: #5a2d2a; border-color: {DANGER}; }}
QPushButton[role="danger"]:hover {{ background: #6e3531; }}
QPushButton[role="wave"] {{ text-align: left; padding: 5px 8px; font-weight: 600; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 6px;
    selection-background-color: {ACCENT_DIM}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: {ACCENT_DIM}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 14px; }}

QCheckBox, QRadioButton {{ spacing: 6px; }}
QAbstractSpinBox[stepper="true"] {{ padding-left: 6px; padding-right: 6px; }}
QAbstractSpinBox[stepper="true"]::up-button, QAbstractSpinBox[stepper="true"]::down-button {{ width: 0px; border: none; }}
QAbstractSpinBox[stepper="true"]::up-arrow, QAbstractSpinBox[stepper="true"]::down-arrow {{ width: 0px; height: 0px; }}
QToolButton[role="step"] {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 4px;
                           font-weight: 600; padding: 0; min-height: 22px; }}
QToolButton[role="step"]:hover {{ background: #323c48; border-color: {ACCENT}; }}
QToolButton[role="step"]:pressed {{ background: {ACCENT_DIM}; }}

QTableView {{ background: {SURFACE}; alternate-background-color: #252c36; border: 1px solid {BORDER};
             gridline-color: {BORDER}; selection-background-color: {ACCENT_DIM}; selection-color: white; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; padding: 4px 6px; border: none;
                       border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; }}
QTableCornerButton::section {{ background: {PANEL}; border: none; }}

QProgressBar {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px; height: 14px;
               text-align: center; color: {TEXT}; font-size: 8pt; }}
QProgressBar::chunk {{ background: {ACCENT_DIM}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {RAISED}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #3a4552; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {RAISED}; border-radius: 4px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:vertical {{ height: 5px; }}
QSplitter::handle:hover {{ background: {ACCENT_DIM}; }}

QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[role="title"] {{ font-size: 11pt; font-weight: 600; }}
QLabel[role="metric"] {{ font-size: 15pt; font-weight: 600; }}
QFrame[role="card"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame[role="info"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, BG), (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, SURFACE), (QPalette.ColorRole.AlternateBase, "#252c36"),
        (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, RAISED),
        (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, ACCENT_DIM),
        (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.ToolTipBase, RAISED),
        (QPalette.ColorRole.ToolTipText, TEXT), (QPalette.ColorRole.PlaceholderText, MUTED),
        (QPalette.ColorRole.Link, ACCENT),
    ]:
        pal.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5f6973"))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
    pg.setConfigOptions(background=PLOT_BG, foreground=PLOT_FG, antialias=False, useOpenGL=False)


def style_plot(pw: pg.PlotWidget, title: str = "") -> None:
    """Consistent axis styling for plot widgets."""
    pi = pw.getPlotItem()
    if title:
        pi.setTitle(f"<span style='color:{MUTED}; font-size:9pt'>{title}</span>")
    for name in ("left", "bottom"):
        ax = pi.getAxis(name)
        ax.enableAutoSIPrefix(False)
        ax.setPen(pg.mkPen(BORDER))
        ax.setTextPen(pg.mkPen(PLOT_FG))
        ax.setStyle(tickLength=-4)
    pi.showGrid(x=True, y=True, alpha=GRID_ALPHA)
    pw.setMenuEnabled(False)
    pi.hideButtons()


def set_role(widget, role: str):
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget
