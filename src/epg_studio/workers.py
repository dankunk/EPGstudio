"""Background task runner so long work never blocks the UI thread."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal


class TaskWorker(QThread):
    """Runs ``fn(task)`` in a thread. ``fn`` receives this worker and may call
    ``task.report(msg, frac)``, ``task.log(msg)``, ``task.epoch(row)`` and poll
    ``task.stopped()``. The return value is emitted with ``done``."""

    progress = pyqtSignal(str, float)
    message = pyqtSignal(str)
    epoch_done = pyqtSignal(dict)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, fn: Callable[["TaskWorker"], Any], name: str = "task", parent=None):
        super().__init__(parent)
        self.fn = fn
        self.name = name
        self._stop = False

    def stop(self):
        self._stop = True

    def stopped(self) -> bool:
        return self._stop

    def report(self, msg: str, frac: float):
        self.progress.emit(msg, float(frac))

    def log(self, msg: str):
        self.message.emit(msg)

    def epoch(self, row: dict):
        self.epoch_done.emit(dict(row))

    def run(self):
        try:
            result = self.fn(self)
            if self._stop:
                self.cancelled.emit()
            else:
                self.done.emit(result)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:  # surfaced to the user in a dialog
            tb = traceback.format_exc(limit=4)
            self.failed.emit(f"{exc}\n\n{tb}")
