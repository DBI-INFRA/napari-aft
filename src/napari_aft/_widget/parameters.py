"""Preprocessing section and the AFT tab's parameters: the parameters of every analysis,
presets, warnings and the µm readouts.

Presets: *Default* (standard AFT) is built in; *Import…* / *Export…* read and write YAML
(``core.params_yaml``). A preset in µm is converted to px for the image's pixel size, and
again whenever it changes, while window / σ / erosion still equal the last conversion;
editing one of them makes the parameters px (*Custom*). Without a pixel size a µm preset is
not applied. A spin box turns orange (with the reason in its tooltip) for settings that
inflate the order parameter or give no grid. Typed values apply when the entry is finished
(Enter or leaving the box), so an even window size is made odd only then. Label erosion and
*Exclude border cells* are shown only with a labels layer.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from magicgui.widgets import CheckBox, ComboBox, FloatSpinBox, SpinBox
from qtpy.QtWidgets import QFileDialog, QStyle

from ..core import params_yaml
from ..core import pixel_size as pxs
from ..core.aft import AFTParams
from .form import NOT_STANDARD, info_label, pair, readout, tool_button

DEFAULT = "Default"
CUSTOM = "Custom"
PRESET_FILTERS = {
    "px": "YAML, lengths in px (*.yaml *.yml)",
    "um": "YAML, lengths in µm (*.yaml *.yml)",
}
WARN_STYLE = "QAbstractSpinBox { color: #e6a000; border: 1px solid #e6a000; }"
CUSTOM_TIP = "Edited parameters (not a saved preset)"
NO_PIXEL_SIZE = (
    "the image has no pixel size (a layer scale with length units, or the file's "
    "metadata)"
)


class ParametersSection:
    """The *Preprocessing* group box and the parameters of the *AFT* tab; provides
    ``params()`` / ``paramset()``."""

    def __init__(self, shared):
        self.shared = shared
        self.presets: dict[str, dict] = {
            DEFAULT: params_yaml.DEFAULT_PRESET_DICT
        }
        self.warnings: dict[str, bool] = {}
        self._tips: dict = {}
        self._applying = False
        # the µm lengths of the last µm preset with the px values they gave
        self._um_follow: tuple[dict, tuple] | None = None
        self.readouts = {k: readout() for k in ("sigma", "erosion", "window")}
        self._build_preprocessing()
        self._build_aft()
        for w in self._numbers:
            # typed values apply when the entry is finished, not per keystroke
            w.native.setKeyboardTracking(False)
        shared.pixel_size_changed.connect(self.on_pixel_size)
        shared.selection_changed.connect(self._on_selection)
        self._on_selection()

    def _build_preprocessing(self):
        self.sigma = FloatSpinBox(
            value=0.0,
            min=0.0,
            max=100.0,
            step=0.5,
            tooltip=f"Gaussian pre-blur σ in px; 0 = off. {NOT_STANDARD}",
        )
        self.erosion = SpinBox(
            value=0,
            min=0,
            max=500,
            tooltip="Per-label erosion (px) before windows are assigned to cells; "
            f"0 = off. {NOT_STANDARD}",
        )
        self.exclude_border = CheckBox(
            text="Exclude border cells",
            value=False,
            tooltip=f"Drop labels touching the image edge. {NOT_STANDARD}",
        )
        self.shared.form.add_section(
            "Preprocessing",
            [
                ("Pre-blur σ (px)", self.sigma, None, self.readouts["sigma"]),
                (
                    "Label erosion (px)",
                    self.erosion,
                    None,
                    self.readouts["erosion"],
                ),
                ("", self.exclude_border, None),
            ],
        )
        for w in (self.sigma, self.erosion, self.exclude_border):
            w.changed.connect(self._on_param)

    def _build_aft(self):
        self.preset = ComboBox(choices=self._preset_choices, value=DEFAULT)
        self.import_button = tool_button(
            "Import…",
            "Import a parameter preset (.yaml)",
            QStyle.StandardPixmap.SP_DialogOpenButton,
        )
        self.export_preset_button = tool_button(
            "Export…",
            "Export the current parameters as a preset (.yaml)",
            QStyle.StandardPixmap.SP_DialogSaveButton,
        )
        self.window_size = SpinBox(
            value=33,
            min=pxs.MIN_WINDOW,
            max=2001,
            step=2,
            tooltip="AFT window (px); an even value is made odd",
        )
        self.overlap = FloatSpinBox(
            value=0.5,
            min=0.05,
            max=1.0,
            step=0.05,
            tooltip="Grid step = int(window × overlap): a LARGER value means a "
            "LARGER step (less overlap).",
        )
        self.nrad = SpinBox(
            value=2,
            min=1,
            max=50,
            tooltip="Order-parameter neighbourhood in windows: (2n+1)² block",
        )
        self.ithr = FloatSpinBox(
            value=0.0,
            min=-1e12,
            max=1e12,
            step=1.0,
            tooltip="Window analysed iff mean(window) > this",
        )
        self.ethr = FloatSpinBox(
            value=0.0,
            min=0.0,
            max=1.0,
            step=0.05,
            tooltip="Windows with eccentricity < this are discarded (0 = off)",
        )
        self.n_null = SpinBox(value=20, min=0, max=1000)
        self.preset_info = info_label()
        self.preset_info.setStyleSheet("color: #e6a000;")
        self.shared.form.add_page(
            "AFT",
            [
                (
                    "Preset",
                    self.preset,
                    pair(self.import_button, self.export_preset_button),
                ),
                (None, self.preset_info, None),
                (
                    "Window size (px)",
                    self.window_size,
                    None,
                    self.readouts["window"],
                ),
                ("Overlap", self.overlap, None),
                ("Neighbourhood radius", self.nrad, None),
                ("Intensity threshold", self.ithr, None),
                ("Eccentricity threshold", self.ethr, None),
                ("Null permutations", self.n_null, None),
            ],
        )
        self._numbers = (
            self.sigma,
            self.erosion,
            self.window_size,
            self.overlap,
            self.nrad,
            self.ithr,
            self.ethr,
            self.n_null,
        )
        for w in (self.overlap, self.ethr, self.nrad, self.window_size):
            self._tips[id(w)] = w.tooltip
        self.preset.changed.connect(
            lambda v: (
                self.apply_preset(v)
                if v != CUSTOM and not self._applying
                else None
            )
        )
        self.import_button.clicked.connect(lambda: self.import_preset())
        self.export_preset_button.clicked.connect(lambda: self.export_preset())
        self.window_size.changed.connect(self._on_window)
        for w in (self.overlap, self.nrad, self.ithr, self.ethr, self.n_null):
            w.changed.connect(self._on_param)

    def _on_selection(self, *_):
        """Label erosion and Exclude border cells only apply to labels."""
        on = self.shared.inputs.labels_layer is not None
        self.shared.form.set_row_visible(self.erosion, on)
        self.shared.form.set_row_visible(self.exclude_border, on)

    # -- values -------------------------------------------------------------------------------
    def params(self) -> AFTParams:
        return AFTParams(
            self.window_size.value,
            self.overlap.value,
            self.nrad.value,
            self.ithr.value,
            self.ethr.value,
            self.sigma.value,
            float(self.erosion.value),
        )

    def paramset(self, name: str | None = None) -> params_yaml.ParamSet:
        """The current parameters; with lengths that follow a µm preset and a pixel size,
        also those µm lengths (a batch converts them per image)."""
        ps = params_yaml.ParamSet(
            name or self.preset.value,
            self.params(),
            int(self.n_null.value),
            bool(self.exclude_border.value),
        )
        um, size = self.um_lengths(), self.shared.inputs.pixel_size()
        if um is not None and size.known:
            ps = replace(ps, lengths_um=dict(um), um_per_px=size.um)
        return ps

    # -- µm lengths ---------------------------------------------------------------------------
    def _length_values(self) -> tuple:
        return (
            int(self.window_size.value),
            round(float(self.sigma.value), 2),
            int(self.erosion.value),
        )

    def um_lengths(self) -> dict | None:
        """µm lengths that window / σ / erosion follow (from the last µm preset), or None
        (px preset, or a length edited since)."""
        f = self._um_follow
        return (
            f[0] if f is not None and self._length_values() == f[1] else None
        )

    def _lengths(self, window: int, sigma: float, erosion: int) -> list:
        """(name, control, value) of the lengths, for ``_range_error`` and setting."""
        return [
            ("window size", self.window_size, int(window)),
            ("pre-blur σ", self.sigma, float(sigma)),
            ("label erosion", self.erosion, int(erosion)),
        ]

    @staticmethod
    def _range_error(targets: list) -> str | None:
        """The first (name, control, value) outside its control's range, as a message."""
        for name, w, v in targets:
            if not w.min <= v <= w.max:
                return f"{name} {v} is outside the range {w.min} to {w.max}"
        return None

    def on_pixel_size(self):
        """The pixel size may have changed: convert µm-preset lengths again, update the
        readouts."""
        self._reconvert_um()
        self.update_info()

    def _reconvert_um(self):
        """Lengths that follow a µm preset are converted again for the pixel size (the
        preset stays selected); without a pixel size the last px values are kept."""
        um, size = self.um_lengths(), self.shared.inputs.pixel_size()
        if um is None or not size.known:
            return
        c = params_yaml.conversion(um, size.um)
        targets = self._lengths(*(c[k][2] for k in params_yaml.LENGTHS))
        if err := self._range_error(targets):
            self.shared.status.emit(
                f"Preset '{self.preset.value}' not converted for this pixel size: {err}."
            )
            self._um_follow = None
            self._show_custom()
            return
        was = self._applying
        self._applying = True
        try:
            for _, w, v in targets:
                w.value = v
        finally:
            self._applying = was
        self._um_follow = (um, self._length_values())

    def _update_readouts(self, p: AFTParams):
        """µm readouts of the lengths (hidden without a pixel size, the fields then fill
        the row) and the warning for a µm preset that cannot be converted."""
        size = self.shared.inputs.pixel_size()
        on = size.known
        um = pxs.lengths_um(p, size.um) if on else {}
        vals = {
            "sigma": "blur_sigma_um",
            "erosion": "erosion_um",
            "window": "window_size_um",
        }
        for k, lab in self.readouts.items():
            lab.setText(pxs.fmt_um(um[vals[k]]) if on else "")
            lab.setVisible(on)
        text = ""
        if self.um_lengths() is not None and not on:
            text = (
                f"⚠ µm preset not converted: {NO_PIXEL_SIZE}; the px values are from "
                "the last conversion."
            )
        self.preset_info.setText(text)
        self.preset_info.setVisible(bool(text))

    # -- presets ------------------------------------------------------------------------------
    def _preset_choices(self, *_):
        return [*self.presets, CUSTOM]

    def _show_custom(self):
        """Select *Custom* without applying anything."""
        self._applying = True
        self.preset.value = CUSTOM
        self.shared.form.combo_tip(self.preset, CUSTOM_TIP)
        self._applying = False

    def apply_preset(self, name: str) -> bool:
        """Set all controls from a preset (px; erosion rounded to whole px). A µm preset is
        converted for the image's pixel size (and again whenever it changes, until a length
        is edited); without a pixel size it is not applied. Returns False, with nothing
        set, if a value is outside its control's range."""
        ps = params_yaml.from_dict(self.presets[name])
        if ps.is_um:
            size = self.shared.inputs.pixel_size()
            if not size.known:
                self.shared.status.emit(
                    f"Preset '{name}' gives lengths in µm, but {NO_PIXEL_SIZE}."
                )
                self._show_custom()
                return True
            ps = ps.to_px(size.um)
        p = ps.params
        targets = [
            *self._lengths(p.window_size, p.blur_sigma, round(p.erosion_px)),
            ("overlap", self.overlap, p.overlap),
            ("neighbourhood radius", self.nrad, p.neighbourhood_radius),
            ("intensity threshold", self.ithr, p.intensity_thresh),
            ("eccentricity threshold", self.ethr, p.eccentricity_thresh),
            ("null permutations", self.n_null, ps.n_null),
        ]
        if err := self._range_error(targets):
            self.shared.status.emit(f"Preset '{name}' not applied: {err}.")
            if self.preset.value == name:
                self._show_custom()
            return False
        self._applying = True
        try:
            for _, w, v in targets:
                w.value = v
            self.exclude_border.value = ps.exclude_border
            self.preset.value = name
        finally:
            self._applying = False
        self._um_follow = (
            (ps.lengths_um, self._length_values()) if ps.is_um else None
        )
        self.shared.form.combo_tip(
            self.preset,
            "Parameter preset (Default = standard AFT); Import… / Export… read and "
            "write YAML",
        )
        self.update_info()
        return True

    def import_preset(self, path: str | None = None) -> str | None:
        """Add a YAML preset to the combo (by its ``name``) and apply it."""
        status = self.shared.status.emit
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self.shared.dialog_parent,
                "Import AFT preset",
                "",
                "YAML (*.yaml *.yml)",
            )
            if not path:
                return None
        try:
            d = params_yaml.load_dict(path)
        except Exception as e:
            status(f"Import failed: {e}")
            return None
        d = {k: v for k, v in d.items() if k != "provenance"}
        name = str(d.get("name") or Path(path).stem)
        if name in (DEFAULT, CUSTOM):
            name = f"{name} ({Path(path).stem})"
        before = dict(self.presets)
        self.presets[name] = d
        self.preset.reset_choices()
        if not self.apply_preset(name):
            self.presets = before
            self.preset.reset_choices()
            return None
        return name

    def export_preset(
        self,
        path: str | None = None,
        name: str | None = None,
        units: str | None = None,
    ) -> Path | None:
        """Write the current parameters as a preset. ``units``: ``px`` or ``um`` (lengths in
        µm, converted per image on import; needs a pixel size); None = µm if the lengths
        follow a µm preset, else px. The file dialog offers µm when a pixel size is known."""
        ps = self.paramset(name)
        size = self.shared.inputs.pixel_size()
        if path is None:
            filters = [PRESET_FILTERS["px"]] + (
                [PRESET_FILTERS["um"]] if size.known else []
            )
            path, chosen = QFileDialog.getSaveFileName(
                self.shared.dialog_parent,
                "Export AFT preset",
                "aft_preset.yaml",
                ";;".join(filters),
                PRESET_FILTERS["um" if ps.is_um else "px"],
            )
            if not path:
                return None
            units = "um" if chosen == PRESET_FILTERS["um"] else "px"
        units = units or ("um" if ps.is_um else "px")
        if units == "um" and not ps.is_um:
            if not size.known:
                self.shared.status.emit(f"Export in µm: {NO_PIXEL_SIZE}.")
                return None
            ps = ps.in_um(size.um)
        elif units == "px":
            ps = replace(ps, lengths_um=None)
        if name is None:
            name = (
                self.preset.value
                if self.preset.value != CUSTOM
                else Path(path).stem
            )
        return params_yaml.save(path, replace(ps, name=name))

    # -- changes ------------------------------------------------------------------------------
    def _on_window(self, v):
        if v % 2 == 0:  # even sizes are made odd
            self.window_size.value = v + 1
            return
        self._on_param()

    def _on_param(self, *_):
        if not self._applying and self.preset.value != CUSTOM:
            self._show_custom()
        self.update_info()

    def _flag(self, key: str, widget, active: bool, msg: str):
        """Warning indicator: coloured spinbox + the explanation in its tooltip."""
        self.warnings[key] = active
        widget.native.setStyleSheet(WARN_STYLE if active else "")
        base = self._tips.get(id(widget), "")
        widget.tooltip = f"⚠ {msg}\n\n{base}" if active else base

    def update_info(self, *_):
        """Warnings and readouts for the current parameters; then ``params_changed``."""
        p = self.params()
        self._flag(
            "eccentricity",
            self.ethr,
            p.eccentricity_thresh >= 0.4,
            "Eccentricity threshold ≥ 0.4 inflates the order parameter by selecting aligned windows.",
        )
        self._flag(
            "radius",
            self.nrad,
            p.neighbourhood_radius == 1 and p.overlap < 1,
            "Radius 1: the order parameter is inflated by window overlap (neighbours share "
            "pixels with the centre window).",
        )
        self._flag(
            "step",
            self.overlap,
            p.step < 1,
            "Grid step int(window × overlap) < 1 px: increase it.",
        )
        self._update_readouts(p)
        self.shared.params_changed.emit(p)
