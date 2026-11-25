"""Pairing the images of a folder with their masks, by file name; napari-free.

``pair_folder`` pairs by name, not by sorted order. Rules for an image ``name.tif``:

* ``prefix``: the mask is ``mask_name.*``.
* ``cellpose``: ``name_cp_masks.*`` or ``name_cp_masks_NNN.*`` (Cellpose /
  napari-cellposesam); with several NNN the highest is used.
* ``same``: ``name.*`` in a separate mask folder.
* ``auto``: the first of prefix, cellpose, same that finds a mask.
* ``none``: no masks; every image is analysed as a whole field.

Masks are looked up in the mask folder (default: the image folder) and may have another
extension than their image. Names are compared without the reader extension, so ``a.ome.tif``
is ``a``. An image also matches by its name without the last suffix (``a.ome``), as
Cellpose names the mask of ``a.ome.tif`` ``a.ome_cp_masks.png``. With a mask rule, an image
for which no mask is found is analysed as a whole field (``mask`` None, listed as such); an
image whose name is ambiguous (several images of that name, or several masks for it) is
skipped and listed. Files named like masks (``mask_*``, ``*_cp_masks*``) or like Cellpose
side outputs (``*_cp_outlines*``, ``*_cp_output``, ``*_outlines``, ``*_flows``) are never
analysed as images; masks that no image uses are listed as unused.

The images of a folder are its files (and directories, e.g. ``.ome.zarr``) whose extension an
installed bioio plugin reads (``core.reading.image_extensions``); other files are listed as
not readable, with the reason.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .reading import image_extensions, is_image_name

MASK_PREFIX = "mask_"
CP_MASK = re.compile(r"^(?P<image>.+)_cp_masks(?:_(?P<n>\d+))?$")
SIDE_OUTPUT = re.compile(
    r"_(?:cp_outlines(?:_\d+)?|cp_output|outlines|flows)$"
)

RULE_AUTO, RULE_PREFIX, RULE_CELLPOSE, RULE_SAME, RULE_NONE = (
    "auto",
    "prefix",
    "cellpose",
    "same",
    "none",
)
# rule -> the names it pairs, for ``name.tif``
RULES = {
    RULE_AUTO: "mask_name.*, else name_cp_masks[_NNN].*, else name.* "
    "in a separate mask folder",
    RULE_PREFIX: "mask_name.*",
    RULE_CELLPOSE: "name_cp_masks.* or name_cp_masks_NNN.* (Cellpose; highest NNN)",
    RULE_SAME: "name.* in a separate mask folder",
    RULE_NONE: "no masks: every image as a whole field",
}
AUTO_ORDER = (RULE_PREFIX, RULE_CELLPOSE, RULE_SAME)


def natural_key(name: str) -> list:
    """Sort key: digit runs as numbers (``img2`` before ``img10``)."""
    return [
        int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)
    ]


def scan_folder(
    folder: str | Path,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """(images, other files with the reason) directly in ``folder``, natural order: images
    are the files (and directories, e.g. ``.ome.zarr``) whose extension an installed bioio
    reader plugin reads, any case; other files are listed as not readable (subfolders and
    hidden files are skipped)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    exts = image_extensions()
    images, others = [], []
    for f in sorted(folder.iterdir(), key=lambda f: natural_key(f.name)):
        if f.name.startswith("."):
            continue
        if is_image_name(f.name, exts):
            images.append(f)
        elif f.is_file():
            ext = "".join(f.suffixes[-1:]).lower() or "(no extension)"
            others.append((f, f"no installed bioio reader for {ext} files"))
    return images, others


def base_name(name: str, exts: tuple[str, ...]) -> str:
    """``name`` without its reader extension from ``exts`` (longest first), e.g. ``a`` for
    ``a.ome.tif``; without the last suffix if none matches."""
    low = name.lower()
    return next(
        (name[: -len(e)] for e in exts if low.endswith(e)), Path(name).stem
    )


def mask_kind(stem: str) -> str | None:
    """``prefix`` / ``cellpose`` if ``stem`` is named like a mask, ``side`` for a Cellpose
    side output, else None (an image)."""
    if SIDE_OUTPUT.search(stem):
        return "side"
    if CP_MASK.match(stem):
        return RULE_CELLPOSE
    if stem.startswith(MASK_PREFIX) and len(stem) > len(MASK_PREFIX):
        return RULE_PREFIX
    return None


@dataclass
class BatchItem:
    """One image of a batch: its mask (None = whole field), the rule that found it, and why
    it is skipped ("" = analysed)."""

    image: Path
    mask: Path | None = None
    rule: str = ""
    skip: str = ""


@dataclass
class Pairing:
    """Result of ``pair_folder``: every image in natural order, the masks no image uses, the
    files ignored and the files no bioio reader reads, each with the reason."""

    image_dir: Path
    mask_dir: Path
    rule: str
    items: list[BatchItem] = field(default_factory=list)
    unused_masks: list[tuple[Path, str]] = field(default_factory=list)
    ignored: list[tuple[Path, str]] = field(default_factory=list)
    # files no installed bioio reader reads (e.g. notes, tables; or a format whose bioio
    # plugin is not installed)
    unreadable: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def to_run(self) -> list[BatchItem]:
        return [it for it in self.items if not it.skip]

    def describe(self) -> str:
        """One line: what will be analysed and what is not."""
        run = self.to_run
        paired = sum(it.mask is not None for it in run)
        if self.rule == RULE_NONE:
            how = "whole field"
        elif paired == len(run):
            how = f"{paired} with a mask"
        else:
            how = f"{paired} with a mask, {len(run) - paired} without: whole field"
        parts = [f"{len(self.items)} images: {len(run)} to analyse ({how})"]
        if skipped := len(self.items) - len(run):
            parts.append(f"{skipped} skipped")
        if self.unused_masks:
            parts.append(f"{len(self.unused_masks)} unused masks")
        if self.ignored:
            parts.append(f"{len(self.ignored)} files ignored")
        return "; ".join(parts) + "."


def pair_folder(
    image_dir: str | Path,
    mask_dir: str | Path | None = None,
    rule: str = RULE_AUTO,
) -> Pairing:
    """Pair the images of ``image_dir`` with masks from ``mask_dir`` (None = the image folder)
    by ``rule`` (see the module docstring)."""
    if rule not in RULES:
        raise ValueError(
            f"unknown pairing rule {rule!r}; one of {list(RULES)}"
        )
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir) if mask_dir else image_dir
    files, unreadable = scan_folder(image_dir)
    separate = mask_dir.resolve() != image_dir.resolve()
    if rule == RULE_SAME and not separate:
        raise ValueError("same-name masks need a separate mask folder")
    out = Pairing(image_dir, mask_dir, rule, unreadable=unreadable)
    exts = image_extensions()
    images, masks = [], []
    for f in files:
        kind = mask_kind(f.stem)
        if kind == "side":
            out.ignored.append((f, "Cellpose side output"))
        elif kind is None:
            images.append(f)
        elif separate or rule == RULE_NONE:
            out.ignored.append((f, "named like a mask"))
        else:
            masks.append(f)
    if separate and rule != RULE_NONE:
        mask_files, other = scan_folder(mask_dir)
        masks = [f for f in mask_files if mask_kind(f.stem) != "side"]
        unreadable += other
    # candidates per image stem and rule
    found: dict[str, dict[str, list[Path]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for m in masks:
        kind = mask_kind(m.stem)
        base = base_name(m.name, exts)
        if kind == RULE_PREFIX:
            found[RULE_PREFIX][base[len(MASK_PREFIX) :]].append(m)
        elif kind == RULE_CELLPOSE:
            found[RULE_CELLPOSE][CP_MASK.match(m.stem)["image"]].append(m)
        if separate:
            found[RULE_SAME][base].append(m)
    # names an image matches by; a mask has one name per rule, so it is found once
    keys = {
        f: dict.fromkeys((base_name(f.name, exts), f.stem)) for f in images
    }
    stems = defaultdict(list)
    for f in images:
        for k in keys[f]:
            stems[k].append(f)
    order = AUTO_ORDER if rule == RULE_AUTO else (rule,)
    used, superseded, claimed = set(), {}, {}
    for f in images:
        item = BatchItem(f)
        out.items.append(item)
        if rule == RULE_NONE:
            continue
        for r in order:
            for k in keys[f]:
                for m in found[r].get(k, []):
                    claimed.setdefault(m, f.name)
        same = {g for k in keys[f] for g in stems[k]}
        if len(same) > 1:
            item.skip = "several images named " + ", ".join(
                sorted((g.name for g in same), key=natural_key)
            )
            continue
        for r in order:
            cands = [m for k in keys[f] for m in found[r].get(k, [])]
            if not cands:
                continue
            if r == RULE_CELLPOSE:
                n = {m: int(CP_MASK.match(m.stem)["n"] or -1) for m in cands}
                top = max(n.values())
                for m in cands:
                    if n[m] < top:
                        superseded[m] = "superseded by a higher _cp_masks_NNN"
                cands = [m for m in cands if n[m] == top]
            if len(cands) > 1:
                item.skip = "several masks: " + ", ".join(
                    m.name for m in cands
                )
                used.update(cands)
            else:
                item.mask, item.rule = cands[0], r
                used.add(cands[0])
            break
        # no mask found: item.mask stays None and the image is analysed as a whole field
    for m in masks:
        if m in used:
            continue
        if m in superseded:
            why = superseded[m]
        elif m in claimed:
            why = f"another mask of {claimed[m]} is used"
        else:
            why = "no image of that name"
        out.unused_masks.append((m, why))
    return out
