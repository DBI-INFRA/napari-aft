"""Connections to the viewer and its layers, kept so they can all be dropped when the widget
closes (napari keeps the viewer alive after a dock widget is gone, and a callback into a
deleted widget raises)."""

from __future__ import annotations

import contextlib


class Connections:
    """(emitter, callback) pairs: the viewer's layer list, layers, camera, dims and theme."""

    def __init__(self):
        self._pairs: list = []

    def connect(self, emitter, callback):
        """Connect and remember the pair for ``disconnect_all``."""
        emitter.connect(callback)
        self._pairs.append((emitter, callback))

    def disconnect_all(self, *_):
        """Disconnect every pair. Errors from an emitter that is gone are ignored."""
        while self._pairs:
            emitter, callback = self._pairs.pop()
            with contextlib.suppress(Exception):  # the emitter may be gone
                emitter.disconnect(callback)

    def __len__(self) -> int:
        return len(self._pairs)


class LayerEvents:
    """``callback`` connected to some events (by name) of one layer at a time. ``follow``
    another layer (or None) drops the old connections. Events a layer lacks (e.g. ``units``
    before napari 0.6) are skipped."""

    def __init__(self, callback, *names: str):
        self.callback, self.names = callback, names
        self.layer = None

    def follow(self, layer):
        old = self.layer
        for name in self.names:
            if old is not None and (em := getattr(old.events, name, None)):
                with contextlib.suppress(Exception):  # the layer may be gone
                    em.disconnect(self.callback)
            if layer is not None and (em := getattr(layer.events, name, None)):
                em.connect(self.callback)
        self.layer = layer
