"""Plot layers and Qt models used by the main window and evaluation dialog."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QStyledItemDelegate, QTableView
from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen

from .epg_io import END_CODES, AnnotationPoint, waveform_color, waveform_name, waveforms
from . import theme


def envelope(t: np.ndarray, v: np.ndarray, n_bins: int = 4000):
    """Min/max envelope for an overview trace (no aliasing, unlike stride decimation)."""
    n = len(v)
    if n <= 2 * n_bins:
        return t, v
    step = n // n_bins
    m = step * n_bins
    blocks = v[:m].reshape(n_bins, step)
    lo, hi = blocks.min(1), blocks.max(1)
    tt = t[:m:step]
    x = np.repeat(tt, 2)
    y = np.empty(2 * n_bins, dtype=v.dtype)
    y[0::2], y[1::2] = lo, hi
    return x, y


class _ViewLayer(pg.GraphicsObject):
    """Base class for items that always cover the visible view and paint only the
    visible part of their data."""

    def boundingRect(self) -> QRectF:
        vb = self.getViewBox()
        if vb is None:
            return QRectF()
        return vb.viewRect()

    def viewRangeChanged(self):
        self.prepareGeometryChange()
        self.update()

    def _view(self):
        vb = self.getViewBox()
        return vb.viewRect() if vb is not None else None


class SegmentBand(_ViewLayer):
    """Coloured waveform bands. ``y_frac`` gives the vertical extent as fractions of
    the visible height (0 = bottom, 1 = top), so bands stay put while panning in y."""

    def __init__(self, y_frac=(0.0, 1.0), alpha: int = 40):
        super().__init__()
        self.y_frac = y_frac
        self.alpha = alpha
        self.starts = np.zeros(0)
        self.ends = np.zeros(0)
        self.colors: List[QColor] = []
        self._seg_for_start: Dict[int, int] = {}
        self._seg_for_end: Dict[int, int] = {}
        self.setZValue(-20)

    def set_points(self, points: Sequence[AnnotationPoint], t_end: float):
        indexed = sorted(enumerate(points), key=lambda pair: pair[1].time_sec)
        starts, ends, cols = [], [], []
        seg_for_start: Dict[int, int] = {}
        seg_for_end: Dict[int, int] = {}
        for i, (orig_idx, p) in enumerate(indexed):
            if p.code in END_CODES:      # end markers close a stretch; a later row may start another
                continue
            if i + 1 < len(indexed):
                next_idx, next_p = indexed[i + 1]
                e = next_p.time_sec
            else:
                next_idx = -1
                e = t_end
            if e > p.time_sec:
                seg_idx = len(starts)
                starts.append(p.time_sec)
                ends.append(e)
                c = QColor(waveform_color(p.code))
                c.setAlpha(self.alpha)
                cols.append(c)
                seg_for_start[orig_idx] = seg_idx
                if next_idx >= 0:
                    seg_for_end[next_idx] = seg_idx
        self.set_segments(np.array(starts), np.array(ends), cols)
        self._seg_for_start = seg_for_start
        self._seg_for_end = seg_for_end

    def set_segments(self, starts: np.ndarray, ends: np.ndarray, colors: List[QColor]):
        self.starts, self.ends, self.colors = np.asarray(starts, float), np.asarray(ends, float), colors
        self._seg_for_start = {}
        self._seg_for_end = {}
        self.update()

    def update_point_time(self, point_idx: int, new_t: float) -> bool:
        """Update the segment boundaries adjacent to ``point_idx`` in place."""
        changed = False
        s_i = self._seg_for_start.get(point_idx)
        if s_i is not None and 0 <= s_i < len(self.starts):
            self.starts[s_i] = float(new_t)
            changed = True
        e_i = self._seg_for_end.get(point_idx)
        if e_i is not None and 0 <= e_i < len(self.ends):
            self.ends[e_i] = float(new_t)
            changed = True
        if changed:
            self.update()
        return changed

    def set_y_frac(self, y_frac):
        self.y_frac = y_frac
        self.update()

    def paint(self, p: QPainter, *args):
        r = self._view()
        if r is None or len(self.starts) == 0:
            return
        x0, x1 = r.left(), r.right()
        i0 = max(0, int(np.searchsorted(self.ends, x0)))
        i1 = min(len(self.starts), int(np.searchsorted(self.starts, x1, side="right")))
        y0 = r.top() + self.y_frac[0] * r.height()
        h = (self.y_frac[1] - self.y_frac[0]) * r.height()
        p.setPen(Qt.PenStyle.NoPen)
        px = self.pixelWidth() or 0.0
        for i in range(i0, i1):
            w = max(self.ends[i] - self.starts[i], px)
            p.fillRect(QRectF(self.starts[i], y0, w, h), self.colors[i])


class MarkerLayer(_ViewLayer):
    """Annotation transition markers with label tags drawn at a fixed pixel size.

    Editable layers support hover, drag (constrained between neighbours), click
    selection and a right-click context menu, all handled by this single item."""

    markerMoved = pyqtSignal(int, float, bool)        # index, new time, finished
    dragStarted = pyqtSignal(int)
    markerSelected = pyqtSignal(int)
    markerMenu = pyqtSignal(int, object)              # index, screen QPoint

    HIT_PX = 6

    def __init__(self, editable: bool, tag_at_top: bool = True, prefix: str = ""):
        super().__init__()
        self.editable = editable
        self.tag_at_top = tag_at_top
        self.prefix = prefix
        self.times = np.zeros(0)
        self.codes: List[int] = []
        self.selected = -1
        self.hover = -1
        self._drag = -1
        self._bounds = (-np.inf, np.inf)
        self._min_t: float = -np.inf
        self._max_t: float = np.inf
        self.font = QFont()
        self.font.setPointSizeF(8.0)
        self.font.setBold(True)
        self.setZValue(30 if editable else 25)
        if editable:
            self.setAcceptHoverEvents(True)

    def set_bounds(self, min_t: float = -np.inf, max_t: float = np.inf):
        self._min_t = float(min_t)
        self._max_t = float(max_t)

    def set_points(
        self,
        points: Sequence[AnnotationPoint],
        min_t: Optional[float] = None,
        max_t: Optional[float] = None,
    ):
        self.times = np.array([p.time_sec for p in points], dtype=float)
        self.codes = [int(p.code) for p in points]
        if min_t is not None:
            self._min_t = float(min_t)
        if max_t is not None:
            self._max_t = float(max_t)
        if self.selected >= len(self.codes):
            self.selected = -1
        self.hover = -1
        self.update()

    def set_selected(self, idx: int):
        self.selected = idx
        self.update()

    def _nearest(self, x: float) -> int:
        if len(self.times) == 0:
            return -1
        i = int(np.searchsorted(self.times, x))
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.times)]
        j = min(cands, key=lambda k: abs(self.times[k] - x))
        px = self.pixelWidth() or 1.0
        return j if abs(self.times[j] - x) <= self.HIT_PX * px else -1

    # ---- painting ----
    def paint(self, p: QPainter, *args):
        r = self._view()
        if r is None or len(self.times) == 0:
            return
        i0 = max(0, int(np.searchsorted(self.times, r.left())) - 1)
        i1 = min(len(self.times), int(np.searchsorted(self.times, r.right(), side="right")) + 1)
        if i1 <= i0:
            return
        tr = p.transform()
        top = tr.map(QPointF(r.left(), r.top())).y()
        bot = tr.map(QPointF(r.left(), r.bottom())).y()
        left_px = tr.map(QPointF(r.left(), 0.0)).x()
        right_px = tr.map(QPointF(r.right(), 0.0)).x()
        x_lo_px, x_hi_px = min(left_px, right_px), max(left_px, right_px)
        y_lo, y_hi = min(top, bot), max(top, bot)
        p.save()
        p.resetTransform()
        fm = QFontMetrics(self.font)
        p.setFont(self.font)
        n_vis = i1 - i0
        draw_tags = n_vis <= 400
        last_tag_x = -1e9
        for i in range(i0, i1):
            code = self.codes[i]
            is_end = code in END_CODES
            x = tr.map(QPointF(self.times[i], 0.0)).x()
            col = QColor(waveform_color(code))
            emph = i == self.selected or i == self.hover or i == self._drag
            emph_col = QColor(theme.MARKER_EMPH)
            pen = QPen(emph_col if emph else col, 2.0 if (emph or self.editable) else 1.0)
            if not self.editable:
                pen.setStyle(Qt.PenStyle.DashLine)
            elif is_end:
                pen.setStyle(Qt.PenStyle.DashDotLine)
            p.setPen(pen)
            p.drawLine(QPointF(x, y_lo), QPointF(x, y_hi))
            if draw_tags and (x - last_tag_x > 18 or emph or is_end):
                text = f"{self.prefix}{waveform_name(code)} ({code})" if is_end else (self.prefix + waveform_name(code))
                w = fm.horizontalAdvance(text) + 8
                h = fm.height() + 2
                y = y_lo + 4 if self.tag_at_top else y_hi - h - 4
                tx = x - w - 1 if (x + 1 + w > x_hi_px and x - w - 1 >= x_lo_px) else (x + 1)
                rect = QRectF(tx, y, w, h)
                fill = QColor(col)
                if not self.editable:
                    fill.setAlpha(190)
                p.setPen(QPen(emph_col if emph else QColor(0, 0, 0, 160), 1))
                p.setBrush(QBrush(fill))
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(QColor("#101010") if col.lightness() > 140 else QColor("#ffffff"))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                last_tag_x = max(last_tag_x, tx + w)
        p.restore()

    # ---- interaction (editable layers only) ----
    def hoverEvent(self, ev):
        if not self.editable:
            return
        if ev.isExit():
            if self.hover != -1:
                self.hover = -1
                self.unsetCursor()
                self.update()
            return
        j = self._nearest(ev.pos().x())
        if j >= 0:
            ev.acceptDrags(Qt.MouseButton.LeftButton)
            ev.acceptClicks(Qt.MouseButton.LeftButton)
            ev.acceptClicks(Qt.MouseButton.RightButton)
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.unsetCursor()
        if j != self.hover:
            self.hover = j
            self.update()

    def mouseClickEvent(self, ev):
        if not self.editable:
            ev.ignore()
            return
        j = self._nearest(ev.pos().x())
        if j < 0:
            ev.ignore()
            return
        ev.accept()
        self.selected = j
        self.update()
        self.markerSelected.emit(j)
        if ev.button() == Qt.MouseButton.RightButton:
            self.markerMenu.emit(j, ev.screenPos().toPoint())

    def mouseDragEvent(self, ev):
        if not self.editable or ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        if ev.isStart():
            j = self._nearest(ev.buttonDownPos().x())
            if j < 0:
                ev.ignore()
                return
            self._drag = j
            self.selected = j
            is_end = self.codes[j] in END_CODES
            min_bound = (self._min_t + 0.01) if (is_end and math.isfinite(self._min_t)) else self._min_t
            max_bound = self._max_t if is_end else ((self._max_t - 0.01) if math.isfinite(self._max_t) else self._max_t)
            lo = max(self.times[j - 1] + 0.01 if j > 0 else -np.inf, min_bound)
            hi = min(self.times[j + 1] - 0.01 if j + 1 < len(self.times) else np.inf, max_bound)
            if lo > hi:
                cur = float(self.times[j])
                lo = cur
                hi = cur
            self._bounds = (lo, hi)
            self.markerSelected.emit(j)
            self.dragStarted.emit(j)
        if self._drag < 0:
            ev.ignore()
            return
        ev.accept()
        lo, hi = self._bounds
        t = float(np.clip(ev.pos().x(), lo, hi))
        t = round(t, 2)
        if t < lo and math.isfinite(lo):
            t = math.ceil(lo * 100.0 - 1e-9) / 100.0
        if t > hi and math.isfinite(hi):
            t = math.floor(hi * 100.0 + 1e-9) / 100.0
        if t < lo or t > hi:
            t = float(np.clip(ev.pos().x(), lo, hi))
        self.times[self._drag] = t
        self.update()
        idx = self._drag
        if ev.isFinish():
            self._drag = -1
        self.markerMoved.emit(idx, t, ev.isFinish())


class AnnotationTableModel(QAbstractTableModel):
    """Table of annotation rows. ``kind="manual"`` rows are editable (start time
    and waveform) and compared against predictions; ``kind="pred"`` rows are
    read-only and compared against the manual track."""

    def __init__(self, kind: str = "manual"):
        super().__init__()
        self.kind = kind
        other = "Pred" if kind == "manual" else "Manual"
        self.HEADERS = ["Code", "Wave", "Start (s)", "Dur (s)", other, "Δt (s)", "!"]
        self.TIPS = ["Stylet+ code",
                     "Waveform" + (" (double-click to change)" if kind == "manual" else ""),
                     "Transition time" + (" — double-click to type a new time" if kind == "manual" else ""),
                     "Bout duration",
                     f"{'Predicted' if kind == 'manual' else 'Manual'} waveform at the middle of this bout",
                     f"Distance to the nearest {'predicted' if kind == 'manual' else 'manual'} transition",
                     "Annotation rule issue (hover for details)"]
        self.points: List[AnnotationPoint] = []
        self.durations = np.zeros(0)
        self.other_names: List[str] = []
        self.other_codes: List[int] = []
        self.other_delta = np.zeros(0)
        self.issues: dict = {}
        self.on_edit = None      # callable(row, column, value) -> bool

    def set_data(self, points: Sequence[AnnotationPoint], other: Sequence[AnnotationPoint], t_end: float,
                 issues: Optional[dict] = None):
        self.beginResetModel()
        self.points = list(points)
        times = np.array([p.time_sec for p in self.points])
        nxt = np.append(times[1:], t_end) if len(times) else times
        self.durations = np.maximum(0.0, nxt - times)
        self.issues = issues or {}
        self.other_names, self.other_codes = [], []
        self.other_delta = np.full(len(times), np.nan)
        pp = sorted(other, key=lambda q: q.time_sec)
        if pp and len(times):
            pt = np.array([q.time_sec for q in pp])
            body = np.array([q.time_sec for q in pp if q.code not in END_CODES])
            idx = np.searchsorted(pt, times + self.durations / 2.0, side="right") - 1
            for i in idx:
                c = pp[i].code if i >= 0 and pp[i].code not in END_CODES else -1
                self.other_codes.append(c)
                self.other_names.append(waveform_name(c) if c >= 0 else "")
            if len(body):
                if len(body) > 1:
                    k = np.clip(np.searchsorted(body, times), 1, len(body))
                    self.other_delta = np.minimum(np.abs(times - body[k - 1]),
                                                  np.abs(times - body[np.minimum(k, len(body) - 1)]))
                else:
                    self.other_delta = np.abs(times - body[0])
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.points)

    def columnCount(self, parent=QModelIndex()):
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.HEADERS[section]
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.ToolTipRole:
            return self.TIPS[section]
        return None

    def flags(self, index):
        f = super().flags(index)
        if self.kind == "manual" and index.isValid() and index.column() in (1, 2):
            f |= Qt.ItemFlag.ItemIsEditable
        return f

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.EditRole or not index.isValid() or self.on_edit is None:
            return False
        return bool(self.on_edit(index.row(), index.column(), value))

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        p = self.points[r]
        if role == Qt.ItemDataRole.EditRole:
            if c == 1:
                return p.code
            if c == 2:
                return f"{p.time_sec:.2f}"
        if role == Qt.ItemDataRole.DisplayRole:
            if c == 0:
                return str(p.code)
            if c == 1:
                return waveform_name(p.code)
            if c == 2:
                return f"{p.time_sec:.2f}"
            if c == 3:
                return "" if p.code in END_CODES else f"{self.durations[r]:.2f}"
            if c == 4:
                return self.other_names[r] if r < len(self.other_names) else ""
            if c == 5:
                d = self.other_delta[r] if r < len(self.other_delta) else np.nan
                return "" if not np.isfinite(d) else f"{d:.2f}"
            if c == 6:
                return "!" if r in self.issues else ""
        if role == Qt.ItemDataRole.BackgroundRole:
            if c == 1:
                return QBrush(QColor(waveform_color(p.code)))
            if c == 4 and r < len(self.other_codes) and self.other_codes[r] >= 0:
                col = QColor(waveform_color(self.other_codes[r]))
                col.setAlpha(170)
                return QBrush(col)
            if c == 6 and r in self.issues:
                return QBrush(QColor(theme.WARNING))
        if role == Qt.ItemDataRole.ForegroundRole and c in (1, 4, 6):
            if c == 1 and QColor(waveform_color(p.code)).lightness() <= 140:
                return QBrush(QColor("#ffffff"))
            return QBrush(QColor("#101010"))
        if role == Qt.ItemDataRole.FontRole and c == 2 and self.kind == "manual":
            f = QFont()
            f.setUnderline(False)
            return f
        if role == Qt.ItemDataRole.ToolTipRole:
            if r in self.issues:
                return "\n".join(self.issues[r])
            if self.kind == "manual" and c in (1, 2):
                return "Double-click to edit"
        if role == Qt.ItemDataRole.TextAlignmentRole and c in (0, 2, 3, 5, 6):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter) if c in (2, 3, 5) else int(Qt.AlignmentFlag.AlignCenter)
        return None


class AnnotationTableView(QTableView):
    """Annotation table that sizes columns to never clip headers or values,
    expanding proportionally when extra width is available and scrolling
    horizontally when the dock is narrow."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fitting = False
        self._user_resized = False
        self._last_hidden_mask: Optional[Tuple[bool, ...]] = None

        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(22)

        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(False)
        hh.setHighlightSections(False)
        hh.setTextElideMode(Qt.TextElideMode.ElideNone)
        hh.setMinimumSectionSize(22)
        hh.sectionResized.connect(self._on_section_resized)

    def _on_section_resized(self, _logical_index: int, _old_size: int, _new_size: int) -> None:
        if not self._fitting and self.isVisible():
            self._user_resized = True

    def _column_min_widths(self) -> Dict[int, int]:
        model = self.model()
        if model is None:
            return {}
        n_cols = model.columnCount()
        hh_fm = self.horizontalHeader().fontMetrics()
        cell_fm = self.fontMetrics()
        wave_names = [w.name for w in waveforms()] or ["pd-II3"]
        longest_wave = max(wave_names, key=lambda s: cell_fm.horizontalAdvance(s))
        points = getattr(model, "points", ())
        durations = getattr(model, "durations", ())

        min_widths: Dict[int, int] = {}
        for c in range(n_cols):
            if self.isColumnHidden(c):
                continue
            hdr = str(model.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole) or "")
            hdr_w = hh_fm.horizontalAdvance(hdr) + (12 if c == 6 else 14)

            if c == 0:
                sample = max((str(p.code) for p in points), key=len, default="12")
                if len(sample) < 2:
                    sample = "12"
            elif c in (1, 4):
                sample = longest_wave
            elif c == 2:
                sample = max((f"{p.time_sec:.2f}" for p in points), key=len, default="28800.00")
                if len(sample) < 8:
                    sample = "28800.00"
            elif c == 3:
                sample = max((f"{float(d):.2f}" for d in durations), key=len, default="14400.00")
                if len(sample) < 8:
                    sample = "14400.00"
            elif c == 5:
                sample = "999.99"
            else:
                sample = "!"

            cell_w = cell_fm.horizontalAdvance(sample) + (12 if c == 6 else 14)
            min_widths[c] = max(24 if c == 6 else 36, hdr_w, cell_w)
        return min_widths

    def fit_columns(self, force: bool = False) -> None:
        if self._user_resized and not force:
            return
        model = self.model()
        if model is None:
            return
        min_widths = self._column_min_widths()
        if not min_widths:
            return

        avail = self.viewport().width()
        if avail <= 0:
            avail = max(0, self.width() - 2)

        total_min = sum(min_widths.values())
        widths = dict(min_widths)
        if avail > total_min:
            extra = avail - total_min
            flex = [c for c in (1, 2, 3, 4, 5) if c in min_widths] or list(min_widths.keys())
            weight_sum = sum(min_widths[c] for c in flex)
            if weight_sum > 0:
                distributed = 0
                for c in flex:
                    share = int(extra * min_widths[c] / weight_sum)
                    widths[c] += share
                    distributed += share
                rem = extra - distributed
                if rem > 0:
                    widest = max(flex, key=lambda c: min_widths[c])
                    widths[widest] += rem

        self._fitting = True
        try:
            for c, w in widths.items():
                if self.columnWidth(c) != w:
                    self.setColumnWidth(c, w)
        finally:
            self._fitting = False

    def reset_column_sizing(self) -> None:
        self._user_resized = False
        self.fit_columns(force=True)

    def sync_hidden_columns(self) -> None:
        model = self.model()
        if model is None:
            return
        mask = tuple(self.isColumnHidden(c) for c in range(model.columnCount()))
        if mask != self._last_hidden_mask:
            self._last_hidden_mask = mask
            self.reset_column_sizing()
        else:
            self.fit_columns(force=False)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self.fit_columns(force=False)

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        QTimer.singleShot(0, lambda: self.fit_columns(force=False))


class WaveformDelegate(QStyledItemDelegate):
    """Drop-down editor listing the configured waveforms."""

    def createEditor(self, parent, option, index):
        from .epg_io import waveforms
        cb = QComboBox(parent)
        cur = index.data(Qt.ItemDataRole.EditRole)
        if cur in END_CODES:
            cb.addItem(f"{waveform_name(12)}  (12)", 12)
            cb.addItem(f"{waveform_name(99)}  (99)", 99)
        else:
            for w in waveforms(include_end=False):
                cb.addItem(f"{w.name}  ({w.code})", w.code)
        return cb

    def setEditorData(self, editor, index):
        i = editor.findData(index.data(Qt.ItemDataRole.EditRole))
        editor.setCurrentIndex(max(0, i))
        editor.showPopup()

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


class TimeDelegate(QStyledItemDelegate):
    """Line editor for start times (seconds, two decimals)."""

    def createEditor(self, parent, option, index):
        from PyQt6.QtGui import QDoubleValidator
        from PyQt6.QtWidgets import QLineEdit
        ed = QLineEdit(parent)
        v = QDoubleValidator(0.0, 1e7, 2, ed)
        v.setNotation(QDoubleValidator.Notation.StandardNotation)
        ed.setValidator(v)
        ed.setAlignment(Qt.AlignmentFlag.AlignRight)
        return ed

    def setEditorData(self, editor, index):
        editor.setText(index.data(Qt.ItemDataRole.EditRole))
        editor.selectAll()

    def setModelData(self, editor, model, index):
        txt = editor.text().strip().replace(",", ".")
        if txt:
            model.setData(index, txt, Qt.ItemDataRole.EditRole)


# ---------------------------------------------------------------------------
# Wheel handling: never let the mouse wheel edit values or zoom static plots
# ---------------------------------------------------------------------------

def _scroll_ancestor(w):
    from PyQt6.QtWidgets import QScrollArea
    p = w.parentWidget() if w is not None else None
    while p is not None:
        if isinstance(p, QScrollArea):
            return p
        p = p.parentWidget()
    return None


def forward_wheel(widget, ev) -> bool:
    """Send a wheel event to the scroll area containing ``widget`` (if any)."""
    from PyQt6.QtWidgets import QApplication
    sa = _scroll_ancestor(widget)
    if sa is not None:
        QApplication.sendEvent(sa.verticalScrollBar(), ev)
    return True


from PyQt6.QtCore import QEvent, QObject  # noqa: E402
from PyQt6.QtWidgets import QAbstractSpinBox, QComboBox, QLabel, QVBoxLayout, QWidget  # noqa: E402


class WheelGuard(QObject):
    """Application-wide filter: the mouse wheel over a number box or drop-down
    scrolls the surrounding panel instead of changing the value. Values change
    only by typing, the +/- buttons, or the arrow keys."""

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel:
            target = obj
            if not isinstance(target, (QAbstractSpinBox, QComboBox)) and isinstance(obj, QWidget):
                parent = obj.parentWidget()
                if isinstance(parent, (QAbstractSpinBox, QComboBox)):
                    target = parent
            if isinstance(target, (QAbstractSpinBox, QComboBox)):
                return forward_wheel(target, ev)
        return False


def add_step_buttons(sb: QAbstractSpinBox) -> bool:
    """Put explicit − / + buttons either side of a spin box (held = auto-repeat).
    The spin box is swapped for the container in whatever layout holds it."""
    from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QToolButton
    parent = sb.parentWidget()
    lay = parent.layout() if parent is not None else None
    if lay is None:
        return False
    box = QWidget(parent)
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(2)
    if lay.replaceWidget(sb, box) is None:
        box.deleteLater()
        return False
    # NoButtons collapses the text field under a stylesheet (Qt quirk), so the
    # built-in arrows are kept and styled to zero width instead (see theme.py).
    sb.setProperty("stepper", True)
    sb.style().unpolish(sb)
    sb.style().polish(sb)
    sb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    sb.setMinimumWidth(56)
    for text, step in (("−", -1), ("+", 1)):
        b = QToolButton(box)
        b.setText(text)
        b.setAutoRepeat(True)
        b.setAutoRepeatDelay(350)
        b.setAutoRepeatInterval(60)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setFixedWidth(22)
        b.setToolTip("Decrease" if step < 0 else "Increase")
        b.setProperty("role", "step")
        b.clicked.connect(lambda _c=False, st=step: (sb.stepBy(st), sb.editingFinished.emit()))
        if step < 0:
            h.addWidget(b)
            h.addWidget(sb, 1)
        else:
            h.addWidget(b)
    return True


class _PassWheel(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel:
            return forward_wheel(self.owner, ev)
        return False


class LogAxis(pg.AxisItem):
    """Log-scale axis labelled at 1-2-5 steps (…, 0.05, 0.1, 0.2, 0.5, 1, 2, …)
    instead of pyqtgraph's default of labelling every minor tick."""

    def tickValues(self, minVal, maxVal, size):
        if not self.logMode:
            return super().tickValues(minVal, maxVal, size)
        import math
        lo, hi = min(minVal, maxVal), max(minVal, maxVal)
        for steps in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1,)):
            vals = [d + math.log10(k) for d in range(math.floor(lo) - 1, math.ceil(hi) + 1) for k in steps
                    if lo <= d + math.log10(k) <= hi]
            if steps == (1, 2, 5) and len(vals) < 3:
                continue          # narrow range: use finer steps
            if steps != (1,) and len(vals) > 9:
                continue          # wide range: decades only
            break
        return [(1.0, vals)]

    def tickStrings(self, values, scale, spacing):
        if not self.logMode:
            return super().tickStrings(values, scale, spacing)
        out = []
        for v in values:
            x = 10 ** v
            out.append(f"{x:.4g}" if x < 1 else f"{x:g}")
        return out


class TrainingMonitor(QWidget):
    """Live training curves in the style of SLEAP / TensorBoard: a per-batch
    training loss trace plus per-epoch training and validation loss on a log
    axis, with the best epoch starred. The plot is display-only: it does not
    pan or zoom, and the mouse wheel scrolls the surrounding panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.header = QLabel("No training run yet")
        self.header.setWordWrap(True)
        theme.set_role(self.header, "muted")
        lay.addWidget(self.header)
        self.plot = pg.PlotWidget(axisItems={"left": LogAxis("left")})
        theme.style_plot(self.plot)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.getPlotItem().getViewBox().setMouseEnabled(False, False)
        self.plot.setLogMode(y=True)
        self.plot.setLabel("bottom", "Epoch")
        self.plot.setLabel("left", "Loss (log scale)")
        self.plot.setMinimumHeight(220)
        self.plot.getPlotItem().showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        self.legend = self.plot.addLegend(
            offset=(-8, 8), labelTextColor=theme.MUTED, brush=pg.mkBrush(*theme.LEGEND_BG)
        )
        self.batch_curve = self.plot.plot(pen=pg.mkPen(QColor(79, 163, 224, 110), width=1), name="train (batches)")
        self.train_curve = self.plot.plot(pen=pg.mkPen(theme.ACCENT, width=2), symbol="o", symbolSize=6,
                                          symbolBrush=theme.ACCENT, symbolPen=None, name="train")
        self.val_curve = self.plot.plot(pen=pg.mkPen("#e8954f", width=2), symbol="o", symbolSize=6,
                                        symbolBrush="#e8954f", symbolPen=None, name="validation")
        self.best = self.plot.plot(pen=None, symbol="star", symbolSize=15, symbolBrush="#f2d15c",
                                   symbolPen=pg.mkPen("#101010"), name="best")
        self._filter = _PassWheel(self)
        self.plot.viewport().installEventFilter(self._filter)
        self.plot.installEventFilter(self._filter)
        lay.addWidget(self.plot)
        self.reset()

    def apply_theme(self):
        theme.style_plot(self.plot)
        self.plot.getPlotItem().showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        if self.legend is not None:
            self.legend.setBrush(pg.mkBrush(*theme.LEGEND_BG))
            self.legend.setLabelTextColor(theme.MUTED)
        self.train_curve.setPen(pg.mkPen(theme.ACCENT, width=2))
        self.train_curve.setSymbolBrush(theme.ACCENT)

    def reset(self, total_epochs: int = 0, title: str = ""):
        self.total = total_epochs
        self.bx, self.by = [], []
        self.ex, self.etrain, self.eval = [], [], []
        for c in (self.batch_curve, self.train_curve, self.val_curve, self.best):
            c.setData([], [])
        self.header.setText(title or "No training run yet")
        self.plot.setXRange(0, max(1, total_epochs), padding=0.02)
        self.plot.setYRange(-1.3, 0.5, padding=0)    # 0.05 - 3 on the log axis until data arrives

    def add_batch(self, epoch_frac: float, loss: float):
        if loss <= 0 or not np.isfinite(loss):
            return
        self.bx.append(epoch_frac)
        self.by.append(loss)
        self.batch_curve.setData(self.bx, self.by)
        self._autorange()

    def add_epoch(self, epoch: int, train_loss: float, val_loss: Optional[float], best_epoch: Optional[int],
                  summary: str = ""):
        self.ex.append(epoch)
        self.etrain.append(max(train_loss, 1e-6))
        self.eval.append(max(val_loss, 1e-6) if val_loss is not None and np.isfinite(val_loss) else np.nan)
        self.train_curve.setData(self.ex, self.etrain)
        vx = [x for x, v in zip(self.ex, self.eval) if np.isfinite(v)]
        vy = [v for v in self.eval if np.isfinite(v)]
        self.val_curve.setData(vx, vy)
        if best_epoch in self.ex:
            v = self.eval[self.ex.index(best_epoch)]
            if np.isfinite(v):
                self.best.setData([best_epoch], [v])
        head = f"Epoch {epoch}" + (f" / {self.total}" if self.total else "")
        if val_loss is not None and np.isfinite(val_loss):
            head += f"   ·   train {train_loss:.3f}   ·   validation {val_loss:.3f}"
        if best_epoch:
            head += f"   ·   best epoch {best_epoch}"
        self.header.setText(head + (f"\n{summary}" if summary else ""))
        self._autorange()

    def _autorange(self):
        xmax = max([self.total] + self.bx + self.ex + [1])
        self.plot.setXRange(0, xmax, padding=0.02)
        vals = [v for v in self.by + self.etrain + self.eval if np.isfinite(v) and v > 0]
        if vals:
            lo, hi = np.log10(min(vals)), np.log10(max(vals))
            pad = max(0.05, (hi - lo) * 0.08)
            self.plot.setYRange(lo - pad, hi + pad, padding=0)
