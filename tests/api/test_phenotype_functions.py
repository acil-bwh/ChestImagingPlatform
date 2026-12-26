"""The phenotype functions give the same values as the phenotype classes."""
import importlib
import inspect

import numpy as np
import pandas as pd
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from cip_python import api, phenotypes

SELECTION = {"regions": ["WholeLung", 3], "types": ["Vessel"],
             "pairs": [("LeftLung", "Vessel")]}
# The same structures, as the classes expect them
NAMES = {"chest_regions": ["WholeLung", "LeftLung"],
         "chest_types": ["Vessel"], "pairs": [["LeftLung", "Vessel"]]}
STRUCTURES = [("WholeLung", "WildCard"), ("LeftLung", "WildCard"),
              ("WildCard", "Vessel"), ("LeftLung", "Vessel")]


@pytest.fixture
def label_map():
    array = np.zeros((16, 16, 16), np.uint16)
    array[1:7, 2:14, 1:15] = api.parse_region("RightLung")
    array[9:15, 2:14, 1:15] = api.parse_region("LeftLung")
    array[11:13, 5:9, 1:15] = api.label_from("LeftLung", "Vessel")
    return api.Volume(array, (0.7, 0.7, 1.5))


@pytest.fixture
def ct(label_map):
    noise = np.random.default_rng(0).integers(-150, 150, label_map.shape)
    return label_map.with_array((noise - 850).astype(np.int16))


@pytest.fixture
def particles():
    n = 40
    rng = np.random.default_rng(0)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.c_[np.zeros((n, 2)), np.arange(n) * 0.6],
                                deep=True))
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    labels = np.where(np.arange(n) < 25, api.label_from("LeftLung", "Vessel"),
                      api.label_from("RightLung", "Vessel"))
    inner = np.c_[rng.uniform(1.5, 3, n), rng.uniform(1.5, 3, n)]
    ellipse = np.c_[inner, np.zeros(n), inner + 1.2, np.zeros(n)]
    for name, values in {
            "ChestRegionChestType": labels.astype(np.uint16),
            "scale": rng.uniform(0.7, 3, n),
            "h0": np.zeros(n), "h1": -np.ones(n), "h2": -np.ones(n),
            "hevec0": np.tile([0.0, 0, 1], (n, 1)),
            "hevec1": np.tile([1.0, 0, 0], (n, 1)),
            "hevec2": np.tile([0.0, 1, 0], (n, 1)),
            "airwaymetrics-ZC-ellipse": ellipse,
            "airwaymetrics-ZC-mean": rng.uniform(1, 2, (n, 22))}.items():
        array = numpy_to_vtk(values, deep=True)
        array.SetName(name)
        data.GetPointData().AddArray(array)
    return data


def assert_same(table, other):
    assert list(zip(table["Region"], table["Type"])) == STRUCTURES
    assert_equal_tables(table, other)


def assert_equal_tables(table, other, **options):
    # The date is the time when each one was computed
    pd.testing.assert_frame_equal(
        table.drop(columns="Run_TimeStamp"),
        other.drop(columns="Run_TimeStamp"), **options)


def test_parenchyma(ct, label_map):
    names = ["LAA950", "Volume", "Mass"]
    assert_same(
        api.compute_parenchyma_phenotypes(ct, label_map, "case", **SELECTION,
                                          names=names),
        phenotypes.ParenchymaPhenotypes(**NAMES, pheno_names=names).execute(
            label_map.array, "case", label_map.spacing, ct=ct.array))


def test_volume_of_a_region(ct, label_map):
    table = api.compute_parenchyma_phenotypes(ct, label_map, "case",
                                              ["LeftLung"], names=["Volume"])
    voxels = (label_map.array & 255 == 3).sum()
    # Liters
    assert table["Volume"][0] == pytest.approx(voxels * 0.7 * 0.7 * 1.5 / 1e6)


def test_body_composition(ct, label_map):
    assert_same(
        api.compute_body_composition_phenotypes(ct, label_map, "case",
                                                **SELECTION),
        phenotypes.BodyCompositionPhenotypes(**NAMES).execute(
            ct.array, label_map.array, "case", label_map.spacing))


def test_fractal_dimension(label_map, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert_same(
        api.compute_fractal_dimension_phenotypes(label_map, "case",
                                                 **SELECTION),
        phenotypes.FractalDimensionPhenotypes(**NAMES).execute(
            label_map.array, "case", label_map.spacing))
    # It used to leave images in the working directory
    assert not list(tmp_path.iterdir())


def test_biomechanical(label_map):
    image = label_map.with_array(
        np.random.default_rng(0).normal(1, 0.1, label_map.shape))
    table = api.compute_biomechanical_phenotypes(label_map, "case",
                                                 jacobian=image, **SELECTION)
    assert_same(table, phenotypes.BiomechanicalPhenotypes(**NAMES).execute(
        label_map.array, "case", label_map.spacing, image.array))
    values = image.array[label_map.array > 0]
    assert table["JMean"][0] == pytest.approx(values.mean())
    assert table.filter(like="ADI").isna().all(axis=None)


def test_vasculature(particles, tmp_path):
    table = api.compute_vasculature_phenotypes(particles, "case", **SELECTION)
    assert_same(table, phenotypes.VasculaturePhenotypes(**NAMES).execute(
        particles, "case")[0])
    assert table["TBV"][0] > table["TBV"][1] > 0

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(tmp_path / "particles.vtk"))
    writer.SetInputData(particles)
    writer.Write()
    from_file = api.compute_vasculature_phenotypes(tmp_path / "particles.vtk",
                                                   "case", **SELECTION)
    assert_equal_tables(from_file, table, rtol=1e-6)


def test_particles_without_the_arrays(particles):
    particles.GetPointData().RemoveArray("hevec1")
    with pytest.raises(ValueError, match="arrays: hevec1$"):
        api.compute_vasculature_phenotypes(particles, "case")
    with pytest.raises(FileNotFoundError):
        api.compute_airway_phenotypes("missing.vtk", "case")


def test_airways(particles):
    pytest.importorskip("sklearn")
    table = api.compute_airway_phenotypes(particles, "case", **SELECTION)
    values = [vtk_to_numpy(
        particles.GetPointData().GetArray("airwaymetrics-ZC-" + name))
        for name in ("ellipse", "mean")]
    assert list(zip(table["Region"], table["Type"])) == STRUCTURES
    b, a = values[0][:, 0], values[0][:, 1]
    assert table["innerArea"][0] == pytest.approx(np.mean(np.pi * a * b))
    assert table["numPointsTotal"][0] == 40
    fewer = api.compute_airway_phenotypes(particles, "case", ["WholeLung"],
                                          excluded_points=[0, 1])
    assert fewer["numPointsAfterExclusion"][0] == 38
    with pytest.raises(ValueError, match="source"):
        api.compute_airway_phenotypes(particles, "case", source="other")


def test_total_segmentator(ct, label_map):
    labels = label_map.with_array((label_map.array & 255).astype(np.uint16))
    table = api.compute_total_segmentator_phenotypes(
        ct, labels, "case", structures=["spleen", "kidney_right"],
        names=["Volume"])
    assert list(table["Region"]) == ["spleen", "kidney_right"]
    voxel = np.prod(label_map.spacing)
    for value, volume in zip((1, 2), table["Volume"]):
        expected = (labels.array == value).sum() * voxel / 1e6
        assert volume == pytest.approx(expected) or \
            (expected == 0 and (pd.isna(volume) or volume == 0))


@pytest.mark.parametrize("name", [
    name for name in dir(api) if name.endswith("_phenotypes")])
def test_the_interface_is_the_same(name):
    parameters = list(inspect.signature(getattr(api, name)).parameters)
    assert "cid" in parameters
    if "regions" in parameters:
        first = parameters.index("regions")
        assert parameters[first:first + 3] == ["regions", "types", "pairs"]


@pytest.mark.parametrize("name", [
    "totalsegmentator_densitometry",
    "totalsegmentator_bone_tissue_densitometry",
    "totalsegmentator_aortic_branches_densitometry", "vasculature"])
def test_old_modules_still_work(name):
    with pytest.warns(FutureWarning):
        module = importlib.reload(
            importlib.import_module("cip_python.phenotypes." + name))
    assert any(inspect.isclass(value) for value in vars(module).values())
