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
# structure of a version-1 preset (lengths as {px, um} + pixel_size_um), e.g. the project's provisional one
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
    assert (
        d["napari_aft_params"] == py.SCHEMA_VERSION == 2
        and "pixel_size_um" not in d
    )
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


def test_import_ignores_provenance(tmp_path):
    f = py.save(
        tmp_path / "p.yaml",
        FIB,
        provenance={"aft": {"window_size": 999}, "x": [1, 2]},
    )
    d = yaml.safe_load(f.read_text())
    assert "provenance" in d
    assert py.load(f).params == FIB.params


def test_reference_and_invalid(tmp_path):
    assert py.from_dict(py.REFERENCE_DICT).params == AFTParams()
    (tmp_path / "bad.yaml").write_text("foo: 1\n")
    with pytest.raises(ValueError):
        py.load(tmp_path / "bad.yaml")
    with pytest.raises(ValueError):
        py.from_dict(
            {**py.REFERENCE_DICT, "napari_aft_params": py.SCHEMA_VERSION + 1}
        )
