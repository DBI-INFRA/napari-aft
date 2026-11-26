"""Background jobs (Run AFT, Scan, Batch): one napari ``thread_worker`` at a time behind a
start button, a Cancel button, a progress bar and a status line.

The job is a ``core`` progress generator (yields ``(done, total)``, returns its result), so
the worker reports progress and can be cancelled between steps. Its result arrives on the
GUI thread (``on_done``). Only errors and cancellation go to the status line. While it runs,
the start button is disabled and Cancel enabled. When it ends, the progress bar shows 1 of 1
if the section has a result (``has_result``), else 0. Then ``on_finished`` runs, where the
section re-enables its start button.
"""

from __future__ import annotations

from collections.abc import Callable, Generator


class BackgroundTask:
    """``button`` and ``cancel_button`` are magicgui buttons, ``progress`` a QProgressBar.
    ``set_status`` sets the section's status line, and ``cancelled`` is its text after
    Cancel."""

    def __init__(
        self,
        button,
        cancel_button,
        progress,
        set_status: Callable[[str], None],
        cancelled: str,
        has_result: Callable[[], bool],
        on_finished: Callable[[], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ):
        self.button, self.cancel_button = button, cancel_button
        self.progress = progress
        self._set_status = set_status
        self._cancelled = cancelled
        self._has_result = has_result
        self._on_finished = on_finished
        self._on_progress = on_progress
        self.worker = None
        cancel_button.changed.connect(self.cancel)

    @property
    def idle(self) -> bool:
        return self.worker is None

    def start(
        self,
        job: Callable[[], Generator],
        on_done: Callable,
    ):
        """Run ``job()`` (a progress generator) in a thread worker and return the worker. The
        status line is cleared while the progress bar shows the job."""
        from napari.qt.threading import thread_worker

        @thread_worker(start_thread=False)
        def work():
            return (yield from job())

        w = work()
        w.yielded.connect(self._progress)
        w.returned.connect(on_done)
        w.errored.connect(lambda e: self._set_status(f"Error: {e}"))
        w.aborted.connect(lambda: self._set_status(self._cancelled))
        w.finished.connect(self._finished)
        self.worker = w
        self.button.enabled = False
        self.cancel_button.enabled = True
        self.progress.setRange(0, 0)
        self._set_status("")
        w.start()
        return w

    def cancel(self, *_):
        if self.worker is not None:
            self.worker.quit()

    def _progress(self, v):
        done, total = v
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        if self._on_progress is not None:
            self._on_progress(done, total)

    def _finished(self):
        self.worker = None
        self.cancel_button.enabled = False
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if self._has_result() else 0)
        if self._on_finished is not None:
            self._on_finished()
