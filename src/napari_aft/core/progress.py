"""Progress generators (napari-free). Every long computation in ``core`` is a generator
that yields ``(done, total)`` and *returns* its result (``res = yield from ...``). The
widget's thread worker can then show progress and cancel between steps.

``drain`` runs one to completion (the blocking functions: ``run``, ``scan``, ``batch``, ...).
``scaled`` nests one inside a larger computation, with its steps rescaled into a slice of the
outer progress.
"""

from __future__ import annotations

from collections.abc import Callable, Generator

# progress units per outer step (e.g. per window size or per image)
UNITS = 1000
Progress = Callable[[int, int], None]


def drain(gen: Generator, progress: Progress | None = None):
    """Run a progress generator to completion and return its return value."""
    while True:
        try:
            done, total = next(gen)
        except StopIteration as stop:
            return stop.value
        if progress is not None:
            progress(done, total)


def scaled(gen: Generator, offset: int, span: int, total: int):
    """Run ``gen``, yielding its (done, t) as (offset + span * done // t, total), and
    return its return value."""
    while True:
        try:
            done, t = next(gen)
        except StopIteration as stop:
            return stop.value
        yield offset + span * done // max(t, 1), total
