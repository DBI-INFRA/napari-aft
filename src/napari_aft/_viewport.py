"""Viewer coordinates: the y/x transform of a layer, the camera and canvas, the field of view
as a box in an image layer's px, and zooming to a cell. napari's public API
only (``viewer.scene`` from napari 0.9, ``viewer.camera`` / ``viewer.canvas`` before)."""

from __future__ import annotations

import numpy as np


def yx_transform(layer) -> tuple[np.ndarray, np.ndarray]:
    """(scale, translate) of the last two axes of a layer."""
    return np.asarray(layer.scale[-2:], float), np.asarray(
        layer.translate[-2:], float
    )


def camera_canvas(viewer):
    """(camera, canvas size (h, w) in screen px)."""
    # napari >= 0.9: viewer.scene.camera/canvas
    scene = getattr(viewer, "scene", None)
    camera = scene.camera if scene is not None else viewer.camera
    canvas = getattr(scene, "canvas", None) or getattr(viewer, "canvas", None)
    # older napari has no public canvas size: assume a typical canvas
    size = np.asarray(canvas.size if canvas is not None else (600, 600), float)
    return camera, size


def view_box(viewer, image_layer) -> tuple[float, float, float, float]:
    """(row0, row1, col0, col1) of the current field of view in the image layer's px (pixel
    edges; ``run_crop`` clips it to the image)."""
    camera, size = camera_canvas(viewer)
    scale, translate = yx_transform(image_layer)
    centre = np.asarray(camera.center[-2:], float)
    half = size / max(float(camera.zoom), 1e-9) / 2
    lo = (centre - half - translate) / scale + 0.5
    hi = (centre + half - translate) / scale + 0.5
    return lo[0], hi[0], lo[1], hi[1]


def focus_cell(
    viewer, labels: np.ndarray | None, label: int, image_layer=None, margin=1.5
) -> bool:
    """Centre and zoom the camera on a cell (bounding box of ``label`` in the analysed
    ``labels``, placed as ``image_layer``)."""
    from scipy.ndimage import find_objects

    if labels is None or label <= 0:
        return False
    objs = find_objects(labels, max_label=int(label))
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
    camera, size = camera_canvas(viewer)
    camera.center = tuple(centre)
    camera.zoom = float(np.min(size / np.maximum(extent, 1e-9)))
    return True
