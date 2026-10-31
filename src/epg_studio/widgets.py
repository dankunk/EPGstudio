"""Plot layers and Qt models used by the main window and evaluation dialog."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen

from .epg_io import END_CODES, AnnotationPoint, waveform_color, waveform_name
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
        self.setZValue(-20)

    def set_points(self, points: Sequence[AnnotationPoint], t_end: float):
        pts = sorted(points, key=lambda p: p.time_sec)
        starts, ends, cols = [], [], []
        for i, p in enumerate(pts):
            if p.code in END_CODES:
                break
            e = pts[i + 1].time_sec if i + 1 < len(pts) else t_end
            if e > p.time_sec:
                starts.append(p.time_sec); ends.append(e)
                c = QColor(waveform_color(p.code)); c.setAlpha(self.alpha); cols.append(c)
        self.set_segments(np.array(starts), np.array(ends), cols)

    def set_segments(self, starts: np.ndarray, ends: np.ndarray, colors: List[QColor]):
        self.starts, self.ends, self.colors = np.asarray(starts, float), np.asarray(ends, float), colors
        self.update()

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
        self.font = QFont()
        self.font.setPointSizeF(8.0)
        self.font.setBold(True)
        self.setZValue(30 if editable else 25)
        if editable:
            self.setAcceptHoverEvents(True)

    def set_points(self, points: Sequence[AnnotationPoint]):
        self.times = np.array([p.time_sec for p in points], dtype=float)
        self.codes = [int(p.code) for p in points]
        if self.selected >= len(self.codes):
            self.selected = -1
        self.hover = -1
        self.update()

    def set_selected(self, idx: int):
        self.selected = idx
        self.update()

    def set_time(self, idx: int, t: float):
        if 0 <= idx < len(self.times):
            self.times[idx] = t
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
            x = tr.map(QPointF(self.times[i], 0.0)).x()
            col = QColor(waveform_color(code))
            emph = i == self.selected or i == self.hover or i == self._drag
            pen = QPen(QColor("#ffffff") if emph else col, 2.0 if (emph or self.editable) else 1.0)
            if not self.editable:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(x, y_lo), QPointF(x, y_hi))
            if draw_tags and (x - last_tag_x > 18 or emph):
                text = self.prefix + waveform_name(code)
                w = fm.horizontalAdvance(text) + 8
                h = fm.height() + 2
                y = y_lo + 4 if self.tag_at_top else y_hi - h - 4
                rect = QRectF(x + 1, y, w, h)
                fill = QColor(col)
                if not self.editable:
                    fill.setAlpha(190)
                p.setPen(QPen(QColor("#ffffff") if emph else QColor(0, 0, 0, 160), 1))
                p.setBrush(QBrush(fill))
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(QColor("#101010"))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                last_tag_x = x + w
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
            lo = self.times[j - 1] + 0.01 if j > 0 else -np.inf
            hi = self.times[j + 1] - 0.01 if j + 1 < len(self.times) else np.inf
            self._bounds = (lo, hi)
            self.markerSelected.emit(j)
            self.dragStarted.emit(j)
        if self._drag < 0:
            ev.ignore()
            return
        ev.accept()
        t = float(np.clip(ev.pos().x(), *self._bounds))
        t = round(t, 2)
        self.times[self._drag] = t
        self.update()
        idx = self._drag
        if ev.isFinish():
            self._drag = -1
        self.markerMoved.emit(idx, t, ev.isFinish())


class AnnotationTableModel(QAbstractTableModel):
    HEADERS = ["Code", "Wave", "Start (s)", "Dur (s)", "Pred", "Δt (s)", "!"]
    TIPS = ["Stylet+ code", "Waveform", "Transition time (click a row to jump there)", "Bout duration",
            "Predicted waveform at the middle of this bout", "Distance to the nearest predicted transition",
            "Annotation rule issue (hover for details)"]

    def __init__(self):
        super().__init__()
        self.points: List[AnnotationPoint] = []
        self.durations = np.zeros(0)
        self.pred_names: List[str] = []
        self.pred_codes: List[int] = []
        self.pred_delta = np.zeros(0)
        self.issues: dict = {}
        self.show_pred = True

    def set_data(self, points: Sequence[AnnotationPoint], pred: Sequence[AnnotationPoint], t_end: float,
                 issues: Optional[dict] = None):
        self.beginResetModel()
        self.points = list(points)
        times = np.array([p.time_sec for p in self.points])
        nxt = np.append(times[1:], t_end) if len(times) else times
        self.durations = np.maximum(0.0, nxt - times)
        self.issues = issues or {}
        self.pred_names, self.pred_codes = [], []
        self.pred_delta = np.full(len(times), np.nan)
        pp = [q for q in sorted(pred, key=lambda q: q.time_sec)]
        if pp and len(times):
            pt = np.array([q.time_sec for q in pp])
            body = np.array([q.time_sec for q in pp if q.code not in END_CODES])
            mids = times + self.durations / 2.0
            idx = np.searchsorted(pt, mids, side="right") - 1
            for i in idx:
                c = pp[i].code if i >= 0 else -1
                self.pred_codes.append(c)
                self.pred_names.append(waveform_name(c) if c >= 0 else "")
            if len(body):
                k = np.clip(np.searchsorted(body, times), 1, len(body)) if len(body) > 1 else np.zeros(len(times), int)
                if len(body) > 1:
                    self.pred_delta = np.minimum(np.abs(times - body[k - 1]), np.abs(times - body[np.minimum(k, len(body) - 1)]))
                else:
                    self.pred_delta = np.abs(times - body[0])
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

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        p = self.points[r]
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
                return self.pred_names[r] if r < len(self.pred_names) else ""
            if c == 5:
                d = self.pred_delta[r] if r < len(self.pred_delta) else np.nan
                return "" if not np.isfinite(d) else f"{d:.2f}"
            if c == 6:
                return "!" if r in self.issues else ""
        if role == Qt.ItemDataRole.BackgroundRole:
            if c == 1:
                return QBrush(QColor(waveform_color(p.code)))
            if c == 4 and r < len(self.pred_codes) and self.pred_codes[r] >= 0:
                col = QColor(waveform_color(self.pred_codes[r]))
                col.setAlpha(170)
                return QBrush(col)
            if c == 6 and r in self.issues:
                return QBrush(QColor(theme.WARNING))
        if role == Qt.ItemDataRole.ForegroundRole and c in (1, 4, 6):
            return QBrush(QColor("#101010"))
        if role == Qt.ItemDataRole.ToolTipRole and r in self.issues:
            return "\n".join(self.issues[r])
        if role == Qt.ItemDataRole.TextAlignmentRole and c in (0, 2, 3, 5, 6):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter) if c in (2, 3, 5) else int(Qt.AlignmentFlag.AlignCenter)
        return None
