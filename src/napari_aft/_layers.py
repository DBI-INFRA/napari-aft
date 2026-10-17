"""AFTRun -> napari layers (Vectors, local-order Image, eroded labels, labels coloured by cell OP).

All output layers are 2D and take the image layer's y/x ``scale``, ``translate`` (and ``units``),
so they overlay the analysed plane however it is displayed; the analysis itself is in px. Every
layer carries ``metadata["napari_aft"]`` (parameters in px, plugin version, input layer names).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core.run import AFTRun

VECTOR_CMAP = (
    "twilight"  # cyclic: -90° and +90° (the same axis) get the same colour
)
OP_CMAP = "viridis"
NAN_RGBA = (0.5, 0.5, 0.5, 1.0)
# vector colouring: mode -> (feature, colormap, contrast limits); local order is NaN at grid edges / outside cells
VECTOR_COLOURS = {
    "orientation": ("theta_deg", VECTOR_CMAP, (-90.0, 90.0)),
    "local order": ("local_order", OP_CMAP, (0.0, 1.0)),
}


def yx_transform(layer) -> tuple[np.ndarray, np.ndarray]:
    """(scale, translate) of the last two axes of a layer."""
    return np.asarray(layer.scale[-2:], float), np.asarray(
        layer.translate[-2:], float
    )


def vectors_data(run: AFTRun, line_frac: float = 0.9):
    """(data (N, 2, 2), features) for a napari Vectors layer: one centred segment of length
    line_frac*step per valid window. theta is CCW from +x with y UP, so in (row, col) the
    direction is (-sin θ, cos θ)."""
    res = run.result
    ok = np.isfinite(res.theta)
    ii, jj = np.nonzero(ok)
    th = res.theta[ok]
    L = line_frac * max(res.params.step, 1)
    d = np.stack([-np.sin(th), np.cos(th)], axis=1) * L
    centre = np.stack([res.rpos[ii], res.cpos[jj]], axis=1).astype(float)
    data = np.stack([centre - d / 2, d], axis=1)
    feats = pd.DataFrame(
        {
            "theta_deg": np.degrees(th),
            "eccentricity": res.eccentricity[ok],
            "local_order": run.local_order[ok],
            "row": ii,
            "col": jj,
        }
    )
    return data, feats


def op_colormap(cells: pd.DataFrame, cmap: str = OP_CMAP, clim=(0.0, 1.0)):
    """DirectLabelColormap: label -> colour of its order parameter (NaN grey, 0 transparent)."""
    from napari.utils.colormaps import DirectLabelColormap, ensure_colormap

    cm = ensure_colormap(cmap)
    colors = {None: np.zeros(4), 0: np.zeros(4)}
    for L, op in zip(
        cells["label"].to_numpy(),
        cells["order_parameter"].to_numpy(),
        strict=True,
    ):
        if np.isfinite(op):
            colors[int(L)] = cm.map(
                np.clip([(op - clim[0]) / (clim[1] - clim[0])], 0, 1)
            )[0]
        else:
            colors[int(L)] = np.asarray(NAN_RGBA)
    return DirectLabelColormap(color_dict=colors)


def _nan_grey(name: str):
    """Colormap with NaN -> NAN_RGBA (napari's default NaN colour is transparent)."""
    from napari.utils.colormaps import ensure_colormap

    return ensure_colormap(name).model_copy(
        update={"name": f"{name}_aft", "nan_color": np.asarray(NAN_RGBA)}
    )


def vector_colour_kw(mode: str) -> dict:
    feat, cmap, clim = VECTOR_COLOURS[mode]
    return {
        "edge_color": feat,
        "edge_colormap": _nan_grey(cmap),
        "edge_contrast_limits": clim,
    }


def set_vector_colour(layer, mode: str):
    """Recolour an AFT Vectors layer in place (feature colormap; recorded in metadata)."""
    kw = vector_colour_kw(mode)
    if (
        layer.edge_color_mode != "colormap"
    ):  # cycle mode would map NaN through a categorical map
        layer.edge_color_mode = "direct"
    layer.edge_colormap = kw["edge_colormap"]
    layer.edge_contrast_limits = kw[
        "edge_contrast_limits"
    ]  # before edge_color: this setter emits no event
    layer.edge_color = kw["edge_color"]
    layer.edge_color_mode = "colormap"
    layer.events.edge_color()  # redraw
    layer.metadata = {**layer.metadata, "vector_colour": mode}


def layer_names(stem: str) -> dict[str, str]:
    return {
        "vectors": f"{stem}_AFT_vectors",
        "local_order": f"{stem}_AFT_local_order",
        "eroded": f"{stem}_AFT_eroded_labels",
        "cell_op": f"{stem}_AFT_cell_OP",
    }


def _replace(viewer, name: str, add):
    """Replace this plugin's previous output; a user layer of that name is left alone (the
    new layer is then auto-renamed)."""
    if name in viewer.layers and "napari_aft" in viewer.layers[name].metadata:
        viewer.layers.remove(name)
    return add()


def add_run_layers(
    viewer,
    run: AFTRun,
    image_layer,
    metadata: dict,
    stem: str | None = None,
    vector_colour: str = "orientation",
) -> dict:
    """Add (or replace) the output layers of ``run``; returns {kind: layer}. ``vector_colour``:
    a ``VECTOR_COLOURS`` key."""
    stem = stem or image_layer.name
    names = layer_names(stem)
    scale, translate = yx_transform(image_layer)
    md = {"napari_aft": metadata}
    units = getattr(
        image_layer, "units", None
    )  # napari >= 0.6; keeps units consistent
    uk = {"units": tuple(units[-2:])} if units is not None else {}
    p = run.params
    out = {}
    data, feats = vectors_data(run)
    out["vectors"] = _replace(
        viewer,
        names["vectors"],
        lambda: viewer.add_vectors(
            data,
            features=feats,
            name=names["vectors"],
            **vector_colour_kw(vector_colour),
            edge_width=max(1.0, p.step / 8),
            vector_style="line",
            length=1.0,
            scale=scale,
            translate=translate,
            metadata={**md, "vector_colour": vector_colour},
            **uk,
        ),
    )
    out["local_order"] = _replace(
        viewer,
        names["local_order"],
        lambda: viewer.add_image(
            run.local_order,
            name=names["local_order"],
            colormap=OP_CMAP,
            contrast_limits=(0, 1),
            scale=scale * p.step,
            translate=translate + scale * p.radius,
            opacity=0.6,
            visible=False,
            metadata=md,
            **uk,
        ),
    )
    if run.per_cell:
        out["eroded"] = _replace(
            viewer,
            names["eroded"],
            lambda: viewer.add_labels(
                run.eroded,
                name=names["eroded"],
                scale=scale,
                translate=translate,
                opacity=0.4,
                visible=False,
                metadata=md,
                **uk,
            ),
        )
        feats = run.cells.copy()
        feats.insert(0, "index", feats["label"].to_numpy())
        out["cell_op"] = _replace(
            viewer,
            names["cell_op"],
            lambda: viewer.add_labels(
                run.labels,
                name=names["cell_op"],
                scale=scale,
                translate=translate,
                opacity=0.3,
                features=feats,
                colormap=op_colormap(run.cells),
                metadata=md,
                **uk,
            ),
        )
    if image_layer in viewer.layers:
        viewer.layers.selection.active = out["vectors"]
    return out


def focus_cell(
    viewer, run: AFTRun, label: int, image_layer=None, margin: float = 1.5
) -> bool:
    """Centre and zoom the camera on a cell (bounding box of the analysed label)."""
    from scipy.ndimage import find_objects

    if run.labels is None or label <= 0:
        return False
    objs = find_objects(run.labels, max_label=int(label))
    sl = objs[int(label) - 1] if len(objs) >= label else None
    if sl is None:
        return False
    scale, translate = (
        yx_transform(image_layer)
        if image_layer is not None
        else (np.ones(2), np.zeros(2))
    )
    lo = np.array([sl[0].start, sl[1].start], float)
    hi = np.array([sl[0].stop, sl[1].stop], float)
    centre = translate + scale * (lo + hi - 1) / 2
    extent = (hi - lo) * scale * margin
    scene = getattr(
        viewer, "scene", None
    )  # napari >= 0.9: viewer.scene.camera/canvas
    camera = scene.camera if scene is not None else viewer.camera
    canvas = getattr(scene, "canvas", None) or getattr(viewer, "canvas", None)
    # older napari has no public canvas size: assume a typical canvas
    size = np.asarray(canvas.size if canvas is not None else (600, 600), float)
    camera.center = tuple(centre)
    camera.zoom = float(np.min(size / np.maximum(extent, 1e-9)))
    return True
