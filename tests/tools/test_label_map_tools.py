"""Tools that read, change or create label maps."""
import csv

import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api
from cip_python.common import ChestConventions

from .conftest import ORIGIN, SPACING, run

tools = pytest.mark.requires_tools


@tools("ConvertChestRegionChestTypeToLabelMapValue",
       "ConvertLabelMapValueToChestRegionChestType")
@pytest.mark.parametrize("region, type_", [
    ("LeftLung", "Vessel"), ("RightMiddleLobe", "UndefinedType"),
    ("UndefinedRegion", "Airway"), ("WholeLung", "ObliqueFissure")])
def test_convert_label_map_values(region, type_):
    value = api.label_from(region, type_)
    printed = run("ConvertChestRegionChestTypeToLabelMapValue", "-r", region,
                  "-t", type_)
    assert printed.split() == ["Value:", str(value)]
    printed = run("ConvertLabelMapValueToChestRegionChestType", "-v", value)
    assert [line.split("\t")[1] for line in printed.splitlines()] == [
        region, type_]


@tools("GetStructuresInLabelMap")
def test_get_structures_in_label_map(chest, tmp_path):
    labels = chest.labels.array.copy()
    labels[30, 20, 20] = api.label_from("LeftLung", "Vessel")
    chest.labels.with_array(labels).write(tmp_path / "labels.nrrd")
    printed = run("GetStructuresInLabelMap", "-i", tmp_path / "labels.nrrd")
    rows = [line.split("\t") for line in printed.splitlines() if "\t" in line]
    values = [api.label_from(region, type_) for region, type_ in rows]
    assert values == [v for v in np.unique(labels) if v]


@tools("ComputeCrossSectionalArea")
def test_compute_cross_sectional_area(chest, tmp_path):
    slice_ = chest.labels.array[..., 18:19]
    api.Volume(slice_, SPACING, ORIGIN).write(tmp_path / "slice.nrrd")
    run("ComputeCrossSectionalArea", "-i", tmp_path / "slice.nrrd", "-o",
        tmp_path / "areas.csv")
    with open(tmp_path / "areas.csv") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    areas = {api.label_from(row["Region"], row["Type"].strip()):
             float(row["Area (mm^2)"]) for row in rows}
    values, counts = np.unique(slice_[slice_ > 0], return_counts=True)
    assert areas == pytest.approx(
        dict(zip(values, counts * SPACING[0] * SPACING[1])))


@tools("MaskOutLabelMapStructures")
def test_mask_out_label_map_structures(chest, tmp_path):
    labels = chest.labels.array.copy()
    vessel, airway = (api.label_from("UndefinedRegion", name)
                      for name in ("Vessel", "Airway"))
    labels[::3][labels[::3] > 0] += vessel
    labels[1::3][labels[1::3] > 0] += airway
    chest.labels.with_array(labels).write(tmp_path / "labels.nrrd")
    run("MaskOutLabelMapStructures", "-i", tmp_path / "labels.nrrd", "-o",
        tmp_path / "out.nrrd", "-r", "LeftSuperiorLobe", "-t", "Airway",
        "--rt", "RightMiddleLobe,Vessel")
    regions, types = labels & 255, labels >> 8
    expected = np.where(
        (regions == api.label_from("LeftSuperiorLobe", "UndefinedType")) |
        (types == airway >> 8) |
        (labels == api.label_from("RightMiddleLobe", "Vessel")), 0, labels)
    result = api.Volume.read(tmp_path / "out.nrrd")
    np.testing.assert_array_equal(result.array, expected)
    assert result.origin == pytest.approx(ORIGIN)


@tools("ExtractFissureBoundaryFromLobeMap")
def test_extract_fissure_boundary_from_lobe_map(chest, tmp_path):
    run("ExtractFissureBoundaryFromLobeMap", "-i", chest.labels_file, "-o",
        tmp_path / "out.nrrd")
    labels = chest.labels.array
    result = api.Volume.read(tmp_path / "out.nrrd").array
    np.testing.assert_array_equal(result & 255, labels)
    # Voxels that touch other lobe of the same lung
    lobes = [api.label_from(name, "UndefinedType") for name in (
        "RightSuperiorLobe", "RightMiddleLobe", "RightInferiorLobe",
        "LeftSuperiorLobe", "LeftInferiorLobe")]
    near = {}
    for lobe in lobes:
        image = sitk.GetImageFromArray((labels == lobe).astype(np.uint8))
        near[lobe] = sitk.GetArrayFromImage(
            sitk.BinaryDilate(image, [1, 1, 1], sitk.sitkBox)) > 0
    rs, rm, ri, ls, li = lobes
    expected = np.zeros(labels.shape, bool)
    for a, b in ((rs, rm), (rs, ri), (rm, ri), (ls, li)):
        expected |= (labels == a) & near[b] | (labels == b) & near[a]
    np.testing.assert_array_equal(result >> 8 > 0, expected)
    # The left lung has only the oblique fissure
    names = {ChestConventions.GetChestTypeName(int(t)) for t in
             np.unique(result[labels == ls] >> 8)}
    assert names == {"UndefinedType", "ObliqueFissure"}
    names = {ChestConventions.GetChestTypeName(int(t)) for t in
             np.unique(result[labels == rm] >> 8)}
    assert "HorizontalFissure" in names


@tools("ReadVidaWriteCIP")
def test_read_vida_write_cip(chest, tmp_path):
    # In the images of Vida the slices are in the opposite order
    vida = np.zeros(chest.labels.shape, np.uint8)
    vida[5:9, 10:14, 0:6] = 7
    sitk.WriteImage(sitk.GetImageFromArray(vida.transpose()),
                    tmp_path / "vida.nrrd")
    run("ReadVidaWriteCIP", "-i", tmp_path / "vida.nrrd", "-r",
        chest.labels_file, "-o", tmp_path / "out.nrrd", "--region", 3,
        "--type", 2)
    result = api.Volume.read(tmp_path / "out.nrrd")
    np.testing.assert_array_equal(
        result.array, np.where(vida[..., ::-1] > 0,
                               api.label_from("LeftLung", "Airway"), 0))
    assert result.spacing == pytest.approx(SPACING)


@tools("LabelMapFromRegionAndTypePoints")
@pytest.mark.parametrize("option", ["--l", "--i"])
def test_label_map_from_region_and_type_points(chest, tmp_path, option):
    index = np.array([[10, 11, 12], [40, 20, 30]])
    points = index * SPACING + ORIGIN
    (tmp_path / "points.csv").write_text(
        "Region,Type,X point, Y point, Z point\n" + "".join(
            "%s,%s,%s,%s,%s\n" % (region, "OBLIQUEFISSURE", *point)
            for region, point in zip(("RIGHTLUNG", "LEFTLUNG"), points)))
    run("LabelMapFromRegionAndTypePoints", "--r", tmp_path / "points.csv",
        option, chest.labels_file if option == "--l" else chest.ct_file,
        "--o", tmp_path / "out.nrrd")
    expected = np.zeros(chest.labels.shape, np.uint16)
    expected[tuple(index.T)] = [api.label_from(region, "ObliqueFissure")
                                for region in ("RightLung", "LeftLung")]
    result = api.Volume.read(tmp_path / "out.nrrd")
    np.testing.assert_array_equal(result.array, expected)


@tools("TransferRegionAndTypeIndicesToFromPoints")
def test_transfer_region_and_type_indices_to_points(chest, tmp_path):
    index = np.array([[10, 11, 12], [40, 20, 30]])
    (tmp_path / "indices.csv").write_text(
        "Region,Type,X index, Y index, Z index\n" + "".join(
            "LeftLung,Vessel,%d,%d,%d\n" % tuple(row) for row in index))
    run("TransferRegionAndTypeIndicesToFromPoints", "--ict", chest.ct_file,
        "--ii", tmp_path / "indices.csv", "--op", tmp_path / "points.csv")
    with open(tmp_path / "points.csv") as f:
        rows = list(csv.reader(f))[1:]
    assert [[name.lower() for name in row[:2]] for row in rows] == [
        ["leftlung", "vessel"]] * 2
    np.testing.assert_allclose([[float(v) for v in row[2:5]] for row in rows],
                               index * SPACING + ORIGIN)


@tools("GenerateDistanceMapFromLabelMap")
@pytest.mark.parametrize("options, regions", [
    (["-r", "3"], ["LeftLung"]), (["-r", "2"], ["RightLung"]),
    (["-r", "1"], ["WholeLung"])])
def test_generate_distance_map_from_label_map(chest, tmp_path, options,
                                              regions):
    run("GenerateDistanceMapFromLabelMap", "-l", chest.labels_file, "-d",
        tmp_path / "out.nrrd", "-s", 1, *options)
    inside = api.extract_chest_label_map(chest.labels, regions).array > 0
    result = sitk.ReadImage(tmp_path / "out.nrrd")
    distance = sitk.GetArrayFromImage(result).transpose()
    # Zero in the structure, and distance to it in the other voxels
    np.testing.assert_array_equal(distance[inside], 0)
    assert distance[~inside].min() > 0
