"""Single cancellable Qt worker for long-running analysis and exports."""

from collections.abc import Callable
from threading import Event

from PySide6.QtCore import QThread, Signal


class TaskWorker(QThread):
    progress_changed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        task: Callable[[Callable[[int, int | None], None], Callable[[], bool]], object],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._task = task
        self._cancelled = Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _progress(self, current: int, total: int | None) -> None:
        self.progress_changed.emit(current, total or 0)

    def run(self) -> None:
        try:
            value = self._task(self._progress, self.is_cancelled)
        except (
            Exception
        ) as exc:  # Qt boundary: present a concise French message in the window.
            self.failed.emit(str(exc))
        else:
            self.completed.emit(value)
