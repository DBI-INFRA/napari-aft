import pytest
import yaml

from napari_aft.core import AFTParams
from napari_aft.core import params_yaml as py

FIB = py.ParamSet(
    "Fibroblast",
    AFTParams(49, 0.5, 2, 5.0, 0.1, 2.0, 8.0),
    n_null=7,
    exclude_border=True,
)
# structure of a version-1 preset (lengths as {px, um} + pixel_size_um)
V1 = {
    "napari_aft_params": 1,
    "name": "Fibroblast actin, 6 µm window (provisional)",
    "pixel_size_um": 0.12353,
    "preprocessing": {
        "blur_sigma": {"px": 2.0, "um": 0.24706},
        "erosion": {"px": 8.0, "um": 0.98824},
        "exclude_border": False,
    },
    "aft": {
        "window_size": {"px": 49, "um": 6.05297},
        "overlap": 0.5,
        "neighbourhood_radius": 2,
        "intensity_threshold": 0.0,
        "eccentricity_threshold": 0.0,
        "null_permutations": 20,
    },
}


def test_roundtrip_px_only(tmp_path):
    f = py.save(tmp_path / "p.yaml", FIB, provenance={"image": "x"})
    d = yaml.safe_load(f.read_text())
    assert d["napari_aft_params"] == py.SCHEMA_VERSION == 2 and "pixel_size_um" not in d
    assert d["aft"]["window_size"] == 49 and d["preprocessing"] == {
        "blur_sigma": 2.0,
        "erosion": 8,
        "exclude_border": True,
    }
    assert "erosion: 8\n" in f.read_text() and not any(
        isinstance(v, dict) for v in d["aft"].values()
    )
    back = py.load(f)
    assert (
        back.params == FIB.params
        and back.n_null == 7
        and back.exclude_border
        and back.name == "Fibroblast"
    )


def test_version1_reads_px_and_ignores_um(tmp_path):
    ps = py.from_dict(V1)
    assert (
        ps.params == AFTParams(49, 0.5, 2, 0.0, 0.0, 2.0, 8.0)
        and ps.n_null == 20
        and not ps.exclude_border
    )
    f = tmp_path / "v1.yaml"
    f.write_text(yaml.safe_dump(V1, sort_keys=False, allow_unicode=True))
    assert py.load(f).params == ps.params
    only_um = {
        **V1,
        "aft": {"window_size": {"px": None, "um": 6.05}},
    }  # no px -> default
    assert py.from_dict(only_um).params.window_size == AFTParams().window_size


def test_neighbourhood_radius_key_is_read():
    d = py.to_dict(FIB)
    assert "neighbourhood_radius" not in d["aft"]
    d["aft"]["neighbourhood_radius"] = d["aft"].pop("neighborhood_radius") + 1
    assert py.from_dict(d).params.neighborhood_radius == FIB.params.neighborhood_radius + 1


def test_import_ignores_provenance(tmp_path):
    f = py.save(
        tmp_path / "p.yaml",
        FIB,
        provenance={"aft": {"window_size": 999}, "x": [1, 2]},
    )
    d = yaml.safe_load(f.read_text())
    assert "provenance" in d
    assert py.load(f).params == FIB.params


def test_default_and_invalid(tmp_path):
    assert py.from_dict(py.DEFAULT_PRESET_DICT).params == AFTParams()
    (tmp_path / "bad.yaml").write_text("foo: 1\n")
    with pytest.raises(ValueError):
        py.load(tmp_path / "bad.yaml")
    with pytest.raises(ValueError):
        py.from_dict(
            {
                **py.DEFAULT_PRESET_DICT,
                "napari_aft_params": py.SCHEMA_VERSION + 1,
            }
        )


# -- presets in µm (schema version 3) --------------------------------------------------------
UM = py.ParamSet(
    "Fibroblast µm",
    AFTParams(overlap=0.5, neighborhood_radius=2, eccentricity_thresh=0.1),
    n_null=7,
    lengths_um={"window_size": 6.05, "blur_sigma": 0.25, "erosion": 1.0},
)


def test_um_preset_roundtrip_and_per_image_px(tmp_path):
    f = py.save(tmp_path / "um.yaml", UM, provenance={"image": "x"})
    d = yaml.safe_load(f.read_text())
    assert d["napari_aft_params"] == py.UM_SCHEMA_VERSION == 3
    assert d["length_unit"] == "um" and d["aft"]["window_size"] == 6.05
    assert d["preprocessing"] == {
        "blur_sigma": 0.25,
        "erosion": 1,
        "exclude_border": False,
    }
    back = py.load(f)
    assert back.is_um and back.lengths_um == UM.lengths_um
    assert back.n_null == 7 and back.params.eccentricity_thresh == 0.1
    # the same µm preset at two pixel sizes
    hi, lo = back.to_px(0.124), back.to_px(0.624)
    assert (
        hi.params.window_size,
        hi.params.blur_sigma,
        hi.params.erosion_px,
    ) == (
        49,
        2.02,
        8.0,
    )
    assert (
        lo.params.window_size,
        lo.params.blur_sigma,
        lo.params.erosion_px,
    ) == (
        9,
        0.4,
        2.0,
    )
    assert hi.um_per_px == 0.124 and hi.lengths_um == UM.lengths_um
    assert hi.params.overlap == lo.params.overlap == 0.5
    assert py.conversion(UM.lengths_um, 0.124)["window_size"] == pytest.approx(
        (6.05, 6.05 / 0.124, 49)
    )
    with pytest.raises(ValueError, match="needs a pixel size"):
        back.to_px(None)
    assert FIB.to_px(None) is FIB  # a px preset needs none
    # a µm preset converted and saved again stays the same µm preset
    assert yaml.safe_load(py.save(tmp_path / "again.yaml", hi).read_text()) == {
        k: v for k, v in d.items() if k != "provenance"
    } | {"name": "Fibroblast µm"}


def test_px_to_um_export_roundtrip(tmp_path):
    um = FIB.in_um(0.124)
    assert um.lengths_um == pytest.approx(
        {"window_size": 6.076, "blur_sigma": 0.248, "erosion": 0.992}
    )
    back = py.load(py.save(tmp_path / "u.yaml", um))
    assert back.to_px(0.124).params == FIB.params  # same image: same px
    assert back.to_px(0.624).params.window_size == 9


def test_schema_versions_and_um_errors():
    # version 3 must say its length unit. px in version 3 is read as version 2.
    v3px = {**py.to_dict(FIB), "napari_aft_params": 3, "length_unit": "px"}
    assert py.from_dict(v3px).params == FIB.params and not py.from_dict(v3px).is_um
    assert py.to_dict(py.from_dict(v3px))["napari_aft_params"] == 2
    with pytest.raises(ValueError, match="needs length_unit"):
        py.from_dict({**py.to_dict(FIB), "napari_aft_params": 3})
    with pytest.raises(ValueError, match="needs length_unit"):
        py.from_dict({**v3px, "length_unit": "inch"})
    with pytest.raises(ValueError, match="newer than 3"):
        py.from_dict({**v3px, "napari_aft_params": 4})
    um = py.to_dict(UM)
    with pytest.raises(ValueError, match=r"needs aft\.window_size"):
        py.from_dict({**um, "aft": {"overlap": 0.5}})
    with pytest.raises(ValueError, match=">= 0"):
        py.from_dict({**um, "preprocessing": {"erosion": -1}})
    # version 1 {px, um} files still give their px, never their µm
    assert not py.from_dict(V1).is_um
