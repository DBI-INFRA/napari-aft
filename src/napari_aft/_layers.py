"""AFTRun -> napari layers (Vectors, local-order and eccentricity Images on the window grid, eroded
labels, labels coloured by cell OP; with a second channel the co-orientation cos 2(θA − θB) on
the window grid);
live preview -> a Vectors layer on the crop and/or (parameter preview) a Shapes layer with one
window and one neighbourhood block to scale.

All output layers are 2D and take the image layer's y/x ``scale``, ``translate`` (and ``units``),
so they overlay the analysed plane however it is displayed; the analysis itself is in px. Every
layer carries ``metadata["napari_aft"]`` (parameters in px, plugin version, input layer names;
with a pixel size also the pixel size, its source and the lengths in µm).

Lifecycle: an output replaces this plugin's earlier layer of its name (``replace_ours``) and
its napari-renamed copies (``name [k]``, created while a user layer holds the name); layers
the user made are never removed or changed (``is_ours``).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ._viewport import yx_transform
from .core.aft import window_grid
from .core.run import AFTRun, CropPreview

OURS = "napari_aft"  # metadata key of every output layer
# cyclic: -90° and +90° (the same axis) get the same colour
VECTOR_CMAP = "twilight"
OP_CMAP = "viridis"
ECC_CMAP = "magma"
COORIENT_CMAP = "PiYG"  # diverging: −1 orthogonal (pink), 0 unrelated, +1 same angle (green)
COORIENT_NOTE = (
    "cos 2(θA − θB) per window (1 = same angle, 0 = unrelated, −1 = orthogonal); "
    "not in standard AFT"
)
NAN_RGBA = (0.5, 0.5, 0.5, 1.0)
# preview overlay: window and neighbourhood block (categorical slots 4 and 1, dark steps)
SCALE_COLOURS = {"window": "#c98500", "neighbourhood": "#3987e5"}
# vector colouring: mode -> (feature, colormap, contrast limits); local order is NaN at grid edges / outside cells
VECTOR_COLOURS = {
    "orientation": ("theta_deg", VECTOR_CMAP, (-90.0, 90.0)),
    "local order": ("local_order", OP_CMAP, (0.0, 1.0)),
}


# -- lifecycle --------------------------------------------------------------------------------
def is_ours(layer) -> bool:
    """True for a layer this plugin made (an output, never an input)."""
    return OURS in getattr(layer, "metadata", {})


def remove_ours(viewer, name: str):
    """Remove this plugin's layers named ``name``, or ``name [k]`` as napari renames it when
    a user layer holds ``name``; user layers are never removed."""
    for lyr in [
        lyr
        for lyr in viewer.layers
        if re.fullmatch(rf"{re.escape(name)}( \[\d+\])?", lyr.name)
        and is_ours(lyr)
    ]:
        viewer.layers.remove(lyr)


def replace_ours(viewer, name: str, add):
    """Replace this plugin's previous output; a user layer of that name is left alone (the
    new layer is then auto-renamed)."""
    remove_ours(viewer, name)
    return add()


def _on_image(image_layer) -> dict:
    """Layer kwargs placing px data on the image layer: its y/x scale, translate and units
    (napari >= 0.6; keeps the units consistent)."""
    scale, translate = yx_transform(image_layer)
    units = getattr(image_layer, "units", None)
    uk = {"units": tuple(units[-2:])} if units is not None else {}
    return {"scale": scale, "translate": translate, **uk}


def _on_grid(image_layer, p) -> dict:
    """``_on_image`` for an array on the window grid (one element per window: scale = step,
    the first window centre at radius)."""
    kw = _on_image(image_layer)
    scale, translate = kw["scale"], kw["translate"]
    return {
        **kw,
        "scale": scale * p.step,
        "translate": translate + scale * p.radius,
    }


def _add_grid_image(viewer, name, data, cmap, clim, placement, metadata):
    """Replace this plugin's hidden window-grid Image ``name`` (local order, eccentricity,
    cos 2 maps)."""
    return replace_ours(
        viewer,
        name,
        lambda: viewer.add_image(
            data,
            name=name,
            colormap=cmap,
            contrast_limits=clim,
            opacity=0.6,
            visible=False,
            metadata=metadata,
            **placement,
        ),
    )


def _cell_features(cells: pd.DataFrame) -> pd.DataFrame:
    """The per-cell table as Labels features (napari looks rows up by ``index`` = label)."""
    feats = cells.copy()
    feats.insert(0, "index", feats["label"].to_numpy())
    return feats


# -- layer data -------------------------------------------------------------------------------
def vectors_data(run: AFTRun | CropPreview, line_frac: float = 0.9):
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


def op_colormap(
    cells: pd.DataFrame,
    cmap: str = OP_CMAP,
    clim=(0.0, 1.0),
    column: str = "order_parameter",
):
    """DirectLabelColormap: label -> colour of its ``column`` value (default the order
    parameter; NaN grey, 0 transparent)."""
    from napari.utils.colormaps import DirectLabelColormap, ensure_colormap

    cm = ensure_colormap(cmap)
    colors = {None: np.zeros(4), 0: np.zeros(4)}
    for L, op in zip(
        cells["label"].to_numpy(),
        cells[column].to_numpy(),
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
    # cycle mode would map NaN through a categorical map
    if layer.edge_color_mode != "colormap":
        layer.edge_color_mode = "direct"
    layer.edge_colormap = kw["edge_colormap"]
    # before edge_color: this setter emits no event
    layer.edge_contrast_limits = kw["edge_contrast_limits"]
    layer.edge_color = kw["edge_color"]
    layer.edge_color_mode = "colormap"
    layer.events.edge_color()  # redraw
    layer.metadata = {**layer.metadata, "vector_colour": mode}


def recolour_vectors(viewer, mode: str):
    """Recolour every AFT vectors layer in the viewer (run and preview: those whose metadata
    has a ``vector_colour``)."""
    from napari.layers import Vectors

    for lyr in viewer.layers:
        if (
            isinstance(lyr, Vectors)
            and is_ours(lyr)
            and "vector_colour" in lyr.metadata
        ):
            set_vector_colour(lyr, mode)


# -- run layers -------------------------------------------------------------------------------
def layer_names(stem: str) -> dict[str, str]:
    return {
        "vectors": f"{stem}_AFT_vectors",
        "local_order": f"{stem}_AFT_local_order",
        "eccentricity": f"{stem}_AFT_eccentricity",
        "eroded": f"{stem}_AFT_eroded_labels",
        "cell_op": f"{stem}_AFT_cell_OP",
        "coorientation": f"{stem}_AFT_coorientation",
    }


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
    md = {OURS: metadata}
    on_image, on_grid = (
        _on_image(image_layer),
        _on_grid(image_layer, run.params),
    )
    out = {}
    data, feats = vectors_data(run)
    out["vectors"] = replace_ours(
        viewer,
        names["vectors"],
        lambda: viewer.add_vectors(
            data,
            features=feats,
            name=names["vectors"],
            **vector_colour_kw(vector_colour),
            edge_width=max(1.0, run.params.step / 8),
            vector_style="line",
            length=1.0,
            metadata={**md, "vector_colour": vector_colour},
            **on_image,
        ),
    )
    out["local_order"] = _add_grid_image(
        viewer,
        names["local_order"],
        run.local_order,
        OP_CMAP,
        (0, 1),
        on_grid,
        md,
    )
    out["eccentricity"] = _add_grid_image(
        viewer,
        names["eccentricity"],
        run.result.eccentricity,
        ECC_CMAP,
        (0, 1),
        on_grid,
        md,
    )
    if run.result_b is not None:
        out["coorientation"] = _add_grid_image(
            viewer,
            names["coorientation"],
            run.coorientation,
            COORIENT_CMAP,
            (-1, 1),
            on_grid,
            {**md, "values": COORIENT_NOTE},
        )
    else:
        # from an earlier two-channel run
        remove_ours(viewer, names["coorientation"])
    if run.per_cell:
        out["eroded"] = replace_ours(
            viewer,
            names["eroded"],
            lambda: viewer.add_labels(
                run.eroded,
                name=names["eroded"],
                opacity=0.4,
                visible=False,
                metadata=md,
                **on_image,
            ),
        )
        out["cell_op"] = replace_ours(
            viewer,
            names["cell_op"],
            lambda: viewer.add_labels(
                run.labels,
                name=names["cell_op"],
                opacity=0.3,
                features=_cell_features(run.cells),
                colormap=op_colormap(run.cells),
                metadata=md,
                **on_image,
            ),
        )
    if image_layer in viewer.layers:
        viewer.layers.selection.active = out["vectors"]
    return out


# -- live preview -----------------------------------------------------------------------------
def preview_names(stem: str) -> dict[str, str]:
    return {
        "preview": f"{stem}_AFT_preview",
        "scale": f"{stem}_AFT_scale",
    }


def scale_shapes(box: tuple[int, int, int, int], p):
    """(rectangles in image px, labels): one window and the (2n+1)² neighbourhood block (the
    px covered by its windows) around the grid window nearest the centre of the crop ``box``
    = (row0, row1, col0, col1)."""
    rpos, cpos = window_grid((box[1] - box[0], box[3] - box[2]), p)
    if len(rpos) == 0 or len(cpos) == 0:
        return [], []
    c = np.array(
        [box[0] + rpos[len(rpos) // 2], box[2] + cpos[len(cpos) // 2]], float
    )

    def rect(half):
        lo, hi = c - half - 0.5, c + half + 0.5  # pixel edges
        return np.array([lo, [lo[0], hi[1]], hi, [hi[0], lo[1]]])

    n = p.neighbourhood_radius
    return [rect(p.radius), rect(n * p.step + p.radius)], [
        "window",
        "neighbourhood",
    ]


def update_preview_layers(
    viewer,
    image_layer,
    metadata: dict,
    box: tuple[int, int, int, int],
    params,
    prev: CropPreview | None = None,
    scale: bool = True,
    stem: str | None = None,
    vector_colour: str = "orientation",
    layers: dict | None = None,
) -> dict:
    """Show the preview Vectors of ``prev`` (if given) and, if ``scale``, the Shapes with one
    window and one neighbourhood block of ``params`` on the crop ``box``; add the layers or
    update ``layers`` (the dict this returned before) in place, and remove the one not
    shown. The user's active layer stays active, so drawing a rectangle in a Shapes layer is
    not interrupted.

    Every property set refreshes a layer (napari redraws its thumbnail), so an update sets
    only what changed: the vectors are in image px (the crop offset is in the data, the
    translate is the image's) and the scale shapes are replaced only if they moved."""
    stem = stem or image_layer.name
    names = preview_names(stem)
    on_image = _on_image(image_layer)
    translate = on_image["translate"]
    md = {OURS: {**metadata, "preview_box_px": list(box)}}
    width = max(1.0, params.step / 8)
    layers = {k: v for k, v in (layers or {}).items() if v in viewer.layers}
    active = viewer.layers.selection.active
    if prev is None:
        remove_layers(viewer, {"preview": layers.pop("preview", None)})
    elif "preview" in layers:
        data, feats = _preview_vectors(prev)
        vec = layers["preview"]
        vec.data = data
        vec.features = feats
        if not np.array_equal(vec.translate, translate):
            vec.translate = translate
        if vec.edge_width != width:
            vec.edge_width = width
        vec.metadata = {**vec.metadata, **md}
        set_vector_colour(vec, vector_colour)
    else:
        data, feats = _preview_vectors(prev)
        layers["preview"] = replace_ours(
            viewer,
            names["preview"],
            lambda: viewer.add_vectors(
                data,
                features=feats,
                name=names["preview"],
                **vector_colour_kw(vector_colour),
                edge_width=width,
                vector_style="line",
                length=1.0,
                metadata={**md, "vector_colour": vector_colour},
                **on_image,
            ),
        )
    if not scale:
        remove_layers(viewer, {"scale": layers.pop("scale", None)})
    else:
        rects, what = scale_shapes(box, params)
        edge = list(SCALE_COLOURS.values())[: len(rects)]
        if "scale" in layers:
            shp = layers["scale"]
            moved = len(shp.data) != len(rects) or any(
                not np.array_equal(a, b)
                for a, b in zip(shp.data, rects, strict=True)
            )
            if moved:
                shp.data = []  # replace all shapes (their count can change)
                if rects:
                    shp.add_rectangles(
                        rects, edge_color=edge, face_color="transparent"
                    )
            if list(shp.features.get("what", [])) != what:
                shp.features = {"what": what}
            if moved or np.any(shp.edge_width != width):
                shp.edge_width = width
            shp.metadata = {**shp.metadata, **md}
        else:
            layers["scale"] = replace_ours(
                viewer,
                names["scale"],
                lambda: viewer.add_shapes(
                    rects,
                    shape_type="rectangle",
                    features={"what": what},
                    text={
                        "string": "{what}",
                        "anchor": "upper_left",
                        "size": 8,
                    },
                    edge_color=edge or "white",
                    face_color="transparent",
                    edge_width=width,
                    name=names["scale"],
                    metadata=md,
                    **on_image,
                ),
            )
    if active is not None and active in viewer.layers:
        viewer.layers.selection.active = active
    return layers


def _preview_vectors(prev: CropPreview):
    """``vectors_data`` of the preview in image px (the crop offset added)."""
    data, feats = vectors_data(prev)
    data[:, 0] += prev.offset
    return data, feats


def remove_layers(viewer, layers: dict):
    """Remove the layers of ``layers`` (outputs this plugin made) still in the viewer."""
    for lyr in layers.values():
        if lyr is not None and lyr in viewer.layers:
            viewer.layers.remove(lyr)
