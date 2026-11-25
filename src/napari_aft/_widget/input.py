"""Input section: the image layer (and its channel) and the labels layer; the analysed 2D
planes and the pixel size are read here.

One 2D plane is analysed: the chosen channel along the channel axis (or the RGB sample),
the viewer's current slice along any other leading axis. The labels combo prefers the newest
``*_cp_masks_NNN`` of napari-cellposesam and hides its ``*_cp_outlines_*``; when that
companion plugin is installed (npe2 discovery, never imported) a button opens it. The pixel
size is the one detected for the image layer (``core.pixel_size``: layer scale with length
units, else the file's metadata), whose scale / units events are followed; without one,
every length is in px.
"""

from __future__ import annotations

import re

import numpy as np
from magicgui.widgets import ComboBox, SpinBox
from qtpy.QtGui import QPalette

from .._layers import is_ours
from ..core import pixel_size as pxs
from .events import LayerEvents
from .form import svg_icon, tool_button

COMPANION = "napari-cellposesam"
CP_MASKS = re.compile(r"_cp_masks_(\d+)$")
CP_OUTLINES = re.compile(r"_cp_outlines_\d+$")
NONE_LABELS = "(none: whole field)"


def cellpose_companion() -> tuple[str, str] | None:
    """(plugin name, widget display name) of napari-cellposesam if npe2 discovers it. The
    plugin is never imported here."""
    try:
        from npe2 import PluginManager

        pm = PluginManager.instance()
        pm.discover()
        mf = pm.get_manifest(COMPANION)
    except Exception:
        return None
    widgets = getattr(mf.contributions, "widgets", None) or []
    return (COMPANION, widgets[0].display_name if widgets else "")


def _level0(layer):
    """The data of a layer (the full-resolution level of a multiscale one)."""
    return layer.data[0] if getattr(layer, "multiscale", False) else layer.data


def sort_labels_layers(layers) -> list:
    """Labels layers for the combo: newest ``*_cp_masks_NNN`` first (highest NNN, then most
    recently added), then the others in reverse layer order; ``*_cp_outlines_*`` and this
    plugin's own outputs are hidden."""
    from napari.layers import Labels

    labs = [
        (i, lyr)
        for i, lyr in enumerate(layers)
        if isinstance(lyr, Labels)
        and not CP_OUTLINES.search(lyr.name)
        and not is_ours(lyr)
    ]
    cp = [
        (int(m.group(1)), i, lyr)
        for i, lyr in labs
        if (m := CP_MASKS.search(lyr.name))
    ]
    cp.sort(key=lambda t: (t[0], t[1]), reverse=True)
    other = [lyr for i, lyr in reversed(labs) if not CP_MASKS.search(lyr.name)]
    return [lyr for _, _, lyr in cp] + other


class InputSection:
    """The *Input* group box; provides the analysed planes and the pixel size."""

    def __init__(self, shared):
        self.shared = shared
        self.viewer = shared.viewer
        self._detected = (
            pxs.NO_PIXEL_SIZE
        )  # pixel size detected for the image layer
        self._pixel_events = LayerEvents(
            self._detect_pixel_size, "scale", "units"
        )
        self.image_combo = ComboBox(choices=self._image_choices, nullable=True)
        self.channel_axis = ComboBox(
            choices=[("current slice", -1)],
            tooltip="Axis holding the channels; other leading axes use the "
            "viewer's current slice",
        )
        self.channel = SpinBox(
            min=0,
            max=0,
            tooltip="Index along the channel axis (0-based); RGB: 0 R, 1 G, 2 B",
        )
        self.labels_combo = ComboBox(
            choices=self._labels_choices,
            tooltip="Optional cell labels (any Labels layer); without, the whole "
            "field is analysed. Prefers the newest *_cp_masks_NNN "
            "(napari-cellposesam); *_cp_outlines_* are hidden.",
        )
        self.companion = cellpose_companion()
        self.cellpose_button = None
        if self.companion:
            self.cellpose_button = tool_button(
                "Cellpose…",
                "Open the Cellpose-SAM plugin (napari-cellposesam)",
            )
            self.cellpose_button.clicked.connect(self._open_cellpose)
        form = shared.form
        form.add_section(
            "Input",
            [
                ("Image", self.image_combo, None),
                ("Channel axis", self.channel_axis, None),
                ("Channel", self.channel, None),
                ("Labels", self.labels_combo, self.cellpose_button),
            ],
        )
        form.set_row_visible(self.channel_axis, False)
        form.set_row_visible(self.channel, False)
        self.image_combo.changed.connect(self._on_image_changed)
        self.channel_axis.changed.connect(self._on_channel_axis)
        self.channel.changed.connect(self._on_channel)
        # not ``changed``: magicgui does not emit it for the None choice
        self.labels_combo.native.currentIndexChanged.connect(
            lambda *_: shared.selection_changed.emit()
        )

    def stop(self):
        """Stop following the image layer (the widget is closing)."""
        self._pixel_events.follow(None)

    def update_icon(self):
        """The Cellpose icon in the button text colour (re-run on style changes)."""
        if self.cellpose_button is not None:
            self.cellpose_button.setIcon(
                svg_icon(
                    "new_labels",
                    self.cellpose_button.palette()
                    .color(QPalette.ColorRole.ButtonText)
                    .name(),
                )
            )

    def _open_cellpose(self, *_):
        name, widget = self.companion
        self.viewer.window.add_plugin_dock_widget(name, widget or None)

    # -- choices ------------------------------------------------------------------------------
    def _image_choices(self, *_):
        from napari.layers import Image

        return [
            (lyr.name, lyr)
            for lyr in self.viewer.layers
            if isinstance(lyr, Image) and not is_ours(lyr)
        ]

    def _labels_choices(self, *_):
        return [(NONE_LABELS, None)] + [
            (lyr.name, lyr) for lyr in sort_labels_layers(self.viewer.layers)
        ]

    def reset_choices(self):
        """Re-read the layer list into the image and labels combos."""
        self.image_combo.reset_choices()
        self.labels_combo.reset_choices()

    def select_default(self):
        """An image if none is chosen (the last one), then update the dependent rows."""
        if self.image_combo.value is None and self.image_combo.choices:
            self.image_combo.value = self.image_combo.choices[-1]
        self._on_image_changed()

    def layer_added(self, lyr, had_labels):
        """A new input layer: the newest ``*_cp_masks`` (or the first labels) and the first
        image are chosen."""
        from napari.layers import Image, Labels

        if (
            isinstance(lyr, Labels)
            and not is_ours(lyr)
            and (CP_MASKS.search(lyr.name) or had_labels is None)
        ):
            self.labels_combo.value = lyr  # newest cp_masks wins
        if (
            isinstance(lyr, Image)
            and not is_ours(lyr)
            and self.image_combo.value is None
        ):
            self.image_combo.value = lyr

    def select_batch_image(
        self, image, channel_axis: int | None, channel: int | None
    ):
        """Choose a layer opened from a batch row: the image, its channel axis and
        channel."""
        self.image_combo.value = image
        if channel_axis is not None:
            self.channel_axis.value = channel_axis
        if channel is not None:
            self.channel.value = channel

    def select_labels(self, layer):
        self.labels_combo.value = layer

    # -- the analysed plane -------------------------------------------------------------------
    @property
    def image_layer(self):
        return self.image_combo.value

    @property
    def labels_layer(self):
        return self.labels_combo.value

    def _leading_axes(self, layer) -> int:
        return layer.ndim - 2

    def _channel_axis_value(self) -> int:
        """Selected channel axis of the image layer, -1 = none (widget visibility not used, so
        this also works while the dock is hidden)."""
        lyr = self.image_layer
        if lyr is None or self._leading_axes(lyr) == 0:
            return -1
        v = self.channel_axis.value
        return -1 if v is None else int(v)

    def _channel_active(self) -> bool:
        lyr = self.image_layer
        return lyr is not None and (
            bool(getattr(lyr, "rgb", False)) or self._channel_axis_value() >= 0
        )

    def _on_image_changed(self, *_):
        lyr = self.image_layer
        lead = self._leading_axes(lyr) if lyr is not None else 0
        if lead > 0:
            shape = _level0(lyr).shape
            choices = [("current slice", -1)] + [
                (f"axis {i} (n={shape[i]})", i) for i in range(lead)
            ]
            self.channel_axis.choices = choices
            small = [i for i in range(lead) if shape[i] <= 8]
            self.channel_axis.value = small[0] if small else -1
        self.shared.form.set_row_visible(self.channel_axis, lead > 0)
        if lyr is not self._pixel_events.layer:
            self._pixel_events.follow(lyr)
        self._detect_pixel_size()
        self._on_channel_axis()

    def _on_channel_axis(self, *_):
        lyr = self.image_layer
        ax = self._channel_axis_value()
        if lyr is not None and getattr(lyr, "rgb", False):
            self.channel.max = 2
        elif ax >= 0:
            self.channel.max = max(_level0(lyr).shape[ax] - 1, 0)
        self.shared.form.set_row_visible(self.channel, self._channel_active())
        self.shared.selection_changed.emit()

    def _on_channel(self, *_):
        self.shared.selection_changed.emit()

    def _slice_index(self, layer) -> tuple:
        """Index tuple selecting the analysed 2D plane: channel axis -> channel, other leading
        axes -> the viewer's current step (napari's layer.ndim excludes an RGB axis)."""
        lead = layer.ndim - 2
        step = tuple(self.viewer.dims.current_step)
        off = len(step) - layer.ndim
        ax = self._channel_axis_value()
        idx = []
        for i in range(lead):
            if i == ax:
                idx.append(int(self.channel.value))
            else:
                k = off + i
                idx.append(int(step[k]) if 0 <= k < len(step) else 0)
        return tuple(idx)

    def image_plane(
        self, layer=None, lazy: bool = False
    ) -> tuple[np.ndarray, int | None]:
        """(2D image, 1-based channel or None) of the chosen image layer (or of ``layer``,
        with the same channel axis / channel and the current slice). With ``lazy`` the plane
        keeps the layer's array type (e.g. dask), so a caller reading only a crop does not
        load the whole plane."""
        lyr = self.image_layer if layer is None else layer
        idx = self._slice_index(lyr)
        # any index loads a zarr array, so a plain 2D layer is not indexed
        plane = _level0(lyr)[idx] if idx else _level0(lyr)
        if not lazy:
            plane = np.asarray(plane)
        ch = int(self.channel.value) + 1 if self._channel_active() else None
        if getattr(lyr, "rgb", False):
            plane = plane[..., int(self.channel.value)]
        return plane, ch

    def labels_plane(self, copy: bool = True, layer=None) -> np.ndarray | None:
        """2D labels of the current slice of the chosen labels layer (or of ``layer``); a
        copy unless ``copy`` is False (the synchronous preview reads it on the GUI thread, so
        painting cannot race it)."""
        lyr = self.labels_layer if layer is None else layer
        if lyr is None:
            return None
        data = self._current_plane(lyr)
        # copy: painting must not reach a running worker
        return np.array(data) if copy else np.asarray(data)

    def planes(
        self, copy: bool = True, lazy: bool = False
    ) -> tuple[np.ndarray, int | None, np.ndarray | None]:
        """(image plane, 1-based channel or None, labels plane or None) as ``image_plane``
        and ``labels_plane`` give them. Raises ValueError if the image plane is not 2D or the
        labels do not match it."""
        image, ch = self.image_plane(lazy=lazy)
        if image.ndim != 2:
            raise ValueError(
                f"analysed plane has shape {image.shape}. "
                "Choose the channel axis or RGB channel."
            )
        labels = self.labels_plane(copy=copy)
        if labels is not None and labels.shape != image.shape:
            raise ValueError(
                f"labels {labels.shape} != image plane {image.shape}"
            )
        return image, ch, labels

    def _current_plane(self, layer):
        """The 2D plane of a (non-RGB) layer's data at the viewer's current slice."""
        data = _level0(layer)
        if data.ndim > 2:
            step = tuple(self.viewer.dims.current_step)
            off = len(step) - data.ndim
            data = data[
                tuple(
                    int(step[off + i]) if off + i >= 0 else 0
                    for i in range(data.ndim - 2)
                )
            ]
        return data

    # -- pixel size ---------------------------------------------------------------------------
    def _detect_pixel_size(self, *_):
        lyr = self.image_layer
        self._detected = (
            pxs.from_layer(lyr) if lyr is not None else pxs.NO_PIXEL_SIZE
        )
        self.shared.pixel_size_changed.emit()

    def pixel_size(self) -> pxs.PixelSize:
        """Pixel size detected for the image layer (``NO_PIXEL_SIZE`` if none)."""
        return self._detected
