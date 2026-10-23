# napari-aft

A napari plugin for **AFT (Alignment by Fourier Transform)**, from Marcotti et al. (2021),
*Front. Comput. Sci.* 3:745831. It measures the local fibre orientation in overlapping windows
and computes the AFT **order parameter**, either for the whole field of view or per cell from
any Labels layer, and helps choose the length scale (window × neighbourhood) on which it is
measured.

- Per-cell or whole-field AFT with vectors, local-order and eccentricity layers and a per-cell
  table, exported as CSV with the parameters as a re-importable YAML preset.
- A live preview of the window size on the current view, and a scan of the order parameter
  over window sizes and neighbourhood radii.
- Batch analysis of a folder of images, with optional masks (`mask_<name>` or Cellpose
  `*_cp_masks` naming).

The AFT maths is vectorised and agrees with the AFT authors' published code to floating-point
round-off. A few optional additions are labelled "not in standard AFT" everywhere, and they
are all off in the *Default* preset.

Status: alpha. Not yet on PyPI.

## Installation

```bash
pip install -e .              # from a clone; later: pip install napari-aft
pip install -e ".[all]"       # also installs napari with its default Qt backend
pip install -e ".[cellpose]"  # also installs the optional companion napari-cellposesam
```

napari-aft needs Python ≥ 3.11 and napari ≥ 0.6.
Files are read with [bioio](https://github.com/bioio-devs/bioio) (the batch, and pixel sizes
from file metadata).

### Image formats

The required readers cover TIFF (including ImageJ calibration), OME-TIFF and PNG / JPG
(`bioio-tifffile`, `bioio-ome-tiff`, `bioio-imageio`). For other formats, install the bioio
reader plugin yourself; bioio picks it up automatically, and the batch then lists those files
as images. For example:

```bash
pip install bioio-nd2         # Nikon .nd2
pip install bioio-lif         # Leica .lif
pip install bioio-czi         # Zeiss .czi
pip install bioio-ome-zarr    # OME-Zarr
pip install bioio-bioformats  # many more, through Bio-Formats (needs Java)
```

See the list of reader plugins in [bioio's README](https://github.com/bioio-devs/bioio)
(their licences differ; check them for your use). Restart napari after installing a reader
plugin, since plugins are discovered when napari-aft is imported. These plugins serve the
batch and the pixel-size metadata; to open such files in napari itself you need a napari
reader plugin, e.g. [ndevio](https://github.com/ndev-kit/ndevio), which uses the installed
bioio readers.
Segmentation is not part of the plugin: any Labels layer (or mask file) is accepted. The
optional companion napari-cellposesam (Cellpose-SAM; the `[cellpose]` extra) can be opened
from the *Input* section when it is installed.

## Usage

Open an image, or *File > Open Sample > napari-aft > AFT gratings* (synthetic gratings at
known angles plus noise, with quadrant labels), then *Plugins > AFT (napari-aft)*. The widget
has the *Input* and *Preprocessing* sections on top and below them the tabs *AFT* (shown
first), *Parameter search*, *Results* and *Batch*; most controls explain themselves in their
tooltip. Background jobs show a progress bar; their status line reports only errors and
cancellation.

### Input

- Pick the image, and its channel if the layer has a channel axis. Other leading axes (e.g.
  time or z) use the viewer's current slice: one 2D plane is analysed at a time.
- Optionally pick a Labels layer. The newest `*_cp_masks_NNN` from napari-cellposesam is
  preferred, and its `*_cp_outlines_*` layers are hidden. Without labels, the whole field is
  analysed.
- The pixel size is detected, not entered (see [Units](#units)). Without one, everything is
  in px.

### Preprocessing

Not in standard AFT, off by default: pre-blur σ, and, with a Labels layer chosen, label
erosion (whole px) and excluding border cells. With a pixel size, σ and the erosion show
their µm value beside the field.

### AFT

- Window size, overlap, neighbourhood radius, intensity and eccentricity thresholds (the
  AFT parameters), and *Null permutations* (the permutation null: `order_null` /
  `order_excess` in the results, the dashed null in the scan).
- A typed number applies when the entry is finished (Enter, or leaving the box). Even window
  sizes are then made odd. A *larger* overlap value means a *larger* step.
- Presets: *Default* (standard AFT) is built in. *Import…* / *Export…* read
  and write YAML presets, with lengths in px or, given a pixel size, in µm (see
  [Units](#units)).
- With a pixel size, the window size shows its µm value.
- A spinbox turns orange for an eccentricity threshold ≥ 0.4 (which inflates the OP by
  selection) and for radius 1 (inflated by window overlap). Its tooltip explains why.
- *Vector colour*: the vectors coloured by angle (cyclic colormap) or by local order; it
  also recolours existing vectors layers.
- *Live preview*: tick it to re-run AFT on the current view every time a parameter, the input
  or the view changes; `*_AFT_preview` shows the vectors, coloured as *Vector colour* says.
  Views larger than 1024 × 1024 px are cut to their centre (to 128 × 128 windows for dense
  grids). The crop sits on the full image's window grid, so its vectors are those a full run
  gives there.
- *Parameter preview*: tick it to show one window and one neighbourhood block to scale on
  the current view (`*_AFT_scale`); it works with or without the live preview.

*Run AFT* runs in the background and can be cancelled. It adds these layers:

- `*_AFT_vectors`: one segment per window, coloured as *Vector colour* says.
- `*_AFT_local_order`: the per-window local OP on the window grid.
- `*_AFT_eccentricity`: the per-window eccentricity of the spectrum on the window grid
  (NaN where a window is not analysed or rejected by the thresholds); it is also in the
  windows CSV.
- `*_AFT_eroded_labels`.
- `*_AFT_cell_OP`: the labels coloured by cell OP, with the per-cell table in `features`,
  so hovering shows it.

### Parameter search

The window × neighbourhood on which the order parameter is measured.

- *Scan*: the order parameter versus *Window sizes (px)*, one line per *Neighbourhood
  radius*, on the analysed plane (per cell with labels, else the whole field), with the
  current preprocessing and the other *AFT* parameters. With *Null permutations* > 0 the
  permutation null is drawn dashed and `order_excess` is plotted below. After a scan with
  labels, *Plot* shows the median over cells or one cell. AFT runs once per window size;
  other radii reuse its angles, so adding radii is cheap. The scan runs in the background and
  can be cancelled.
- As in the paper, there is no automatic optimum. Choosing the length scale on the data you
  later test is circular; prefer pilot images or a fixed a-priori choice, and report the
  sensitivity.

### Results

The per-cell table of the last run: *Cell*, *OP*, *OP excess* (with the permutation null) and
*Windows*; click a row to zoom to that cell. *Export results…* writes the three files
described under [Outputs](#outputs), named after the image as it was at the run, and lists
them under the button.

### Batch

Every image of a folder is analysed with the current
*Preprocessing* and *AFT* parameters, exactly as *Run AFT* followed by *Export* would analyse
it (same plane, same files, same values).

- *Image folder*: the images, i.e. every file whose format an installed bioio reader
  plugin reads (see [Image formats](#image-formats); subfolders are not searched). Other
  files are listed at the end of the table as not read, with the reason (no installed bioio
  reader for that extension), so a format whose plugin is missing is not silently dropped.
- *Mask folder* (optional; empty = the image folder) and *Mask names*, the pairing rule for
  an image `name.tif` (the mask may have another extension, e.g. a Cellpose `.png`):

  | Mask names | mask of `name.tif` |
  |---|---|
  | auto (default) | `mask_name.*`, else `name_cp_masks[_NNN].*`, else `name.*` in a separate mask folder |
  | `mask_<name>` | `mask_name.*` |
  | `<name>_cp_masks` (Cellpose) | `name_cp_masks.*` or `name_cp_masks_NNN.*` (napari-cellposesam; the highest NNN) |
  | same name (mask folder) | `name.*` in a separate mask folder |
  | none: whole field | no masks; every image is analysed as a whole field |

  Pairs are found by name, not by sorted order. An image
  without a mask is analysed as a whole field (*none: whole field* in the *Mask* column). An
  ambiguous name (several images of one name, or several masks for an image) is **skipped
  and listed**. Files named like masks (`mask_*`, `*_cp_masks*`) or like Cellpose side
  outputs (`*_cp_outlines*`, `*_cp_output`, `*_outlines`, `*_flows`) are never analysed as
  images. The table lists every image with its mask (or why it is skipped), then the masks
  that no image uses, the files ignored and the files not read; a line under it counts them.
- Masks are read as labels (one region per value: per-cell results), or as one region
  (label 1) when the mask has a single non-zero value, e.g. 0/255.
- *Channel*: files are read in bioio's dimensions (T, C, Z, Y, X, and S for RGB samples).
  *Channel* (0-based) picks the channel along C, or the RGB sample (0 R, 1 G, 2 B); it is
  ignored for single-channel files. A file with T or Z longer than 1 (a stack or time
  series), several scenes, or both channels and RGB samples is not analysed: it is reported
  as an error. Masks must be one 2D plane.
- The pixel size is each file's metadata. With a pixel size the files get their µm columns;
  a µm preset is converted to px for each image, and an image without a pixel size is then
  an error (never silently px).
- *Output folder*: empty = `<image folder>/output`. It must not be the
  image or mask folder; earlier results of the same names are replaced.
- *Run batch* runs in the background (progress per image, *Cancel*). An error in one image
  (bioio's message for a file it cannot read, not a 2D plane, a mask of another size, …) is
  reported in its row and the batch goes on. Afterwards the table shows each image's order
  parameter or error.
- *Open output folder* opens it. *Open in viewer* adds the selected image (and its mask as
  labels) to the viewer with the batch's channel and selects them in *Input*, so *Run AFT*
  shows that image's layers and gives its batch result. The file's pixel size becomes the
  layers' scale (µm).

## Outputs

Per image (*Export results…* or *Batch*), with `<stem>` the image (layer or file) name plus
`_C<channel>` when a channel was chosen:

- `<stem>_AFT_cells.csv`: one row per cell (label 0 = the whole field): `file`, `channel`,
  `label`, `n_windows`, `n_valid_windows`, `n_order_centres`, `order_parameter` (the AFT
  order parameter: median over the cell's neighbourhood centres), `order_parameter_mean`,
  `order_null` and `order_excess` (with the permutation null), `director_angle_deg`,
  `director_coherence_R`, `circular_spread_deg`, `mean_eccentricity`, `area_px`,
  `area_eroded_px`, `touches_border`, `centroid_x_px`, `centroid_y_px`,
  `cell_long_axis_deg`, `cell_aspect_ratio`, `director_vs_long_axis_cos2dtheta`,
  `mean_window_vs_long_axis_cos2dtheta`, then the parameters (`window_size`, `overlap`,
  `neighbourhood_radius`, `intensity_thresh`, `eccentricity_thresh`, `blur_sigma`,
  `erosion_px`). Only `order_parameter` (and the window counts) are standard AFT. With a
  second channel (co-orientation, from Python; see [Python API](#python-api)),
  `n_coorient_windows`, `agreement_cos2d`, `median_abs_diff_deg` (and with the permutation
  null `agreement_null`, `agreement_excess`) follow the parameters. With a pixel size, these
  µm columns follow: `pixel_size_um`, `area_um2`, `area_eroded_um2`, `centroid_x_um`,
  `centroid_y_um`, `window_size_um`, `step_um`, `neighbourhood_extent_um`, `blur_sigma_um`,
  `erosion_um`.
- `<stem>_AFT_windows.csv`: one row per analysed window: `label`, `row`, `col`, `x`, `y`
  (window centre, px), `theta_rad`, `theta_deg`, `eccentricity`, `window_mean`; with a second
  channel also `theta_b_rad`, `theta_b_deg`, `eccentricity_b`, `window_mean_b` (that
  channel's values), `angle_diff_deg` (the axial difference θA − θB in (−90, 90]) and
  `cos2_angle_diff`; with a pixel size also `x_um`, `y_um`.
- `<stem>_AFT_params.yaml`: the parameters in the preset format, so they can be re-imported
  with *Import…* (in µm if they came from a µm preset); the provenance (plugin version, input
  names, channel, the parameters in px; with a second channel its layer (or file) and
  channel under `coorientation`; with a pixel size also the pixel size, its source and the
  lengths in µm; for a batch also the file names, mask type and pairing rule) sits under
  `provenance:`.

Per batch, `AFT_batch_summary.csv` in the output folder, rewritten after every image (a
cancelled batch keeps the images done): one row per image with `image`, `mask`,
`mask_type` (labels / binary / none), `channel`, `status` (ok / skipped / error), `error`
(the reason), `n_cells`, `n_windows`, `n_valid_windows`, `median_order_parameter`,
`median_cell_order_parameter`, `output_stem`, `pixel_size_um` and `pixel_size_source`
(file metadata / none; manual from Python), with a co-orientation channel (from Python)
also `channel_b` and `median_cell_agreement_cos2d` (the median of the cells'
`agreement_cos2d`), then one row per unused mask (status `unused mask`).
`median_order_parameter` is the order parameter of the image's window grid, with every window
whose centre lies in the mask (with labels: in any cell) analysed and neighbours across cells
included. `median_cell_order_parameter` (not in standard AFT) is the median of the cells'
order parameters.

NaN is written as an empty field. The co-orientation and µm columns are only ever added after
the others, so without a second channel and a pixel size the files are exactly the
single-channel px files.

## Units

The analysis always runs in pixels. A pixel size only adds µm readouts and µm export columns,
and converts presets defined in µm; all of this is not in standard AFT. Without a pixel size
everything is in px, exactly as without this feature. The output layers take the image
layer's scale, translate and units, so they overlay a scaled image.

**Pixel size**: detected, not entered, in this order:

1. *layer*: the image layer's y/x scale with a length unit in its `units` (napari ≥ 0.6).
   napari's default unit is `pixel`, which is not a length, so a scale without a length unit
   (or a scale of exactly 1) is never taken as µm.
2. *file metadata*: `physical_pixel_sizes` from bioio: OME metadata (with its unit), ImageJ
   calibration, vendor formats; for a layer, of the file it was opened from (or of a bioio
   reader object in its metadata). TIFF resolution tags without ImageJ or OME metadata are
   ignored, because they are usually a default (1 px per unit, 72 dpi).
3. *none*: px only.

The batch uses each file's metadata. To set a pixel size by hand, give the image layer a
scale with a length unit (`layer.scale`, `layer.units`). Pixels that are not square use the
mean of y and x (the provenance says so).

**µm presets.** A preset can give the window size, pre-blur σ and erosion in µm
(`length_unit: um`, preset file version 3); they are converted to px for each image's pixel
size, so the same preset gives 49 px at 0.124 µm/px and 9 px at 0.624 µm/px for a 6.05 µm
window. Rules: the window becomes the nearest odd number of px (at least 5), σ is rounded to
0.01 px, the erosion to whole px (halves up); the neighbourhood radius (windows) and overlap
have no unit. The widget converts again when the pixel size changes, until a length is
edited (then the values are px). Without a pixel size a µm preset is not applied (a message
says so). *Export…* writes µm when the lengths come from a µm preset (or when the µm file
type is chosen in the dialog); px presets are still written as version 2, and version 1 files (`{px, um}` lengths) are read with their px values.

## Conventions

**Angle convention**: degrees in (−90, 90], counter-clockwise from +x,
with **y pointing up** on the displayed image.

**AFT behaviour to be aware of:**
- A window belongs to a mask or cell iff its **centre pixel** does.
- The spectrum is the plain |FFT| (no log), with the DC term kept, so eccentricities are low.
- The OP neighbourhood excludes centres within *n* windows of the **image grid** edge (not
  the cell edge). Small cells can therefore get NaN.
- With the default threshold of 0, background windows are analysed when there are no labels.

The estimator is biased toward the image axes: a +30° grating reads ≈ +28.5°, while 0°, 45°
and 90° are exact.

**Not in standard AFT** (all neutral or off in the *Default* preset):
- Gaussian pre-blur σ.
- Per-label erosion, which only changes which windows are assigned to a cell.
- Excluding border cells.
- The per-cell director, coherence and spread.
- The cell long axis and the alignment to it (per-cell columns).
- A mean-based OP.
- A permutation null (`order_null`, `order_excess`).
- In the batch: label masks (per-cell results), the median cell OP, pairing by name,
  Cellpose mask names, images without a mask analysed as a whole field, and channel
  selection.
- Pixel sizes, µm readouts, µm presets and the µm export columns (see [Units](#units)).
- Co-orientation of two channels and its permutation null (from Python only; see
  [Python API](#python-api)).

## Python API

The core is napari-free (`napari_aft.core`):

```python
from napari_aft.core import AFTParams, per_cell_aft, field_aft

op, res = field_aft(
    image, AFTParams(window_size=33, overlap=0.5, neighbourhood_radius=2)
)
cells = per_cell_aft(image, labels, AFTParams(49, erosion_px=8), n_null=20)

from napari_aft.core.scan import scan, scan_summary

# one row per window × radius × cell; AFT runs once per window size
df = scan(
    image,
    labels,
    AFTParams(erosion_px=8),
    window_sizes=[25, 33, 49],
    radii=[1, 2, 3],
    n_null=20,
)
median = scan_summary(df)  # median over cells per (window, radius)

from napari_aft.core import params_yaml
from napari_aft.core.batch import batch
from napari_aft.core.pairing import pair_folder

# a folder of images with mask_<name> / <name>_cp_masks masks
pairing = pair_folder("images/", rule="auto")
print(pairing.describe())  # what will be analysed, skipped, unused, ignored
summary = batch(
    pairing, "images/output", params_yaml.DEFAULT_PRESET, channel=0
)

# a preset in µm, converted per image from each file's pixel size (or um_per_px=...)
um = params_yaml.ParamSet(
    "6 µm windows",
    AFTParams(),
    lengths_um={"window_size": 6.05, "blur_sigma": 0.0, "erosion": 1.0},
)
summary = batch(pairing, "images/output_um", um)

from napari_aft.core.run import run

# co-orientation of two channels (not in the widget): both channels with the same
# parameters; per cell agreement_cos2d = mean cos 2(θA − θB) (1 = same angles, 0 = unrelated,
# −1 = orthogonal), median_abs_diff_deg and n_coorient_windows, over the windows valid in
# both; with n_null also agreement_null / agreement_excess
r = run(
    channel_a, labels, AFTParams(erosion_px=8), n_null=20, image_b=channel_b
)
r.cells[["label", "agreement_cos2d", "median_abs_diff_deg"]]
summary = batch(
    pairing,
    "images/output_co",
    params_yaml.DEFAULT_PRESET,
    channel=1,
    channel_b=0,
)

# FFT threads: workers=1 when running several images in parallel (default -1 = all
# cores); also on per_cell_aft, field_aft and batch
r = run(channel_a, labels, AFTParams(erosion_px=8), workers=1)

from napari_aft.core.vectors import vectors_data

# the *_AFT_vectors segments without napari: data (N, 2, 2) = (start, projection) in
# (row, col) px, length line_frac × step; features theta_deg, eccentricity, local_order, ...
data, feats = vectors_data(r, line_frac=0.9)
```

## Development

```bash
pip install -e . --group dev  # pip >= 25.1; or: uv sync
prek install                  # ruff check + ruff format (and more) on every commit
python -m pytest              # or: tox, for the CI matrix
npe2 validate napari-aft --imports  # manifest schema + every python_name imports
```

The code: `napari_aft.core` is napari-free (the AFT maths, runs, scan, co-orientation, file
reading, pairing and batch, exports, presets); `napari_aft._widget` is the dock widget, one
module per section or tab plus the shared layout (group boxes and tabs), plot and background
jobs; `napari_aft._layers` makes the output layers. The widget tests in `tests/widget/` mirror its
sections. Each module's docstring says what it holds.

Linting and formatting use [ruff](https://docs.astral.sh/ruff/) (`ruff check`, which also
sorts imports, and `ruff format`), configured in `pyproject.toml` and run through
[prek](https://github.com/j178/prek) (hooks in `.pre-commit-config.yaml`). Run all hooks by
hand with `prek run --all-files`.

The tests use synthetic images only (generated in code, or written to a temporary folder).
`tests/test_regression.py` compares the AFT maths with fixtures generated from the AFT
authors' published Python code; `tests/fixtures/make_fixtures.py` regenerates them (it needs
a clone of that code and its dependencies, including cv2).

## Citation

If you use this plugin, cite the AFT paper:

> Marcotti S, Belo de Freitas D, Troughton LD, Kenny FN, Shaw TJ, Stramer BM, Oakes PW (2021).
> *A Workflow for Rapid Unbiased Quantification of Fibrillar Feature Alignment in Biological Images.*
> Front. Comput. Sci. 3:745831. doi:10.3389/fcomp.2021.745831

The periodic + smooth decomposition is from Moisan L. (2011), *Periodic plus smooth image
decomposition*, J Math Imaging Vis 39:161–179.

## Licence

MIT (see `LICENSE`). napari-aft re-implements the AFT maths of the AFT authors' published code,
[OakesLab/AFT-Alignment_by_Fourier_Transform](https://github.com/OakesLab/AFT-Alignment_by_Fourier_Transform)
(`Python_implementation/AFT_tools.py`), which is distributed under the MIT licence,
Copyright (c) 2024 OakesLab. Its notice is reproduced in `LICENSE`, as its licence requires.
