"""The Python functions give the same results as the C++ tools.

The label maps and the crops must be identical. A resampled CT can differ by
1 HU, because the processors round differently, and the distances are compared
with the precision of the C++ filter, which works with single precision.
"""
import csv
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api
from cip_python.common import ChestConventions
from cip_python.utils.tool_runner import run_tool

DATA = Path(__file__).parents[2] / "Testing" / "Data" / "Input"
CT, LABEL_MAP = DATA / "ct-64.nrrd", DATA / "lm-64.nrrd"
MOVED_CT = DATA / "ct-64-transformed.nrrd"
MOVED_LABEL_MAP = DATA / "lm-64-transformed.nrrd"


def tool(name, *arguments):
    run_tool(name + " {*arguments}", arguments=[str(a) for a in arguments])


def assert_same(volume, file_name, tolerance=0.0):
    expected = api.Volume.read(file_name)
    assert volume.array.dtype == expected.array.dtype
    if tolerance:
        np.testing.assert_allclose(
            volume.array.astype(np.float64), expected.array.astype(np.float64),
            rtol=0, atol=tolerance)
    else:
        np.testing.assert_array_equal(volume.array, expected.array)
    assert volume.spacing == pytest.approx(expected.spacing, rel=1e-12)
    assert volume.origin == pytest.approx(expected.origin, abs=1e-9)
    assert volume.direction == pytest.approx(expected.direction, abs=1e-12)


def selection_options(selection, flags):
    options = []
    for name, values in selection.items():
        if name == "pairs":
            for flag, part in zip(flags[name], zip(*values)):
                options += [flag, ",".join(part)]
        else:
            options += [flags[name], ",".join(values)]
    return options


SELECTIONS = [
    {"regions": ["WholeLung"]},
    {"regions": ["LeftLung"], "types": ["Vessel"]},
    {"types": ["Vessel"]},
    {"regions": ["LeftSuperiorLobe", "RightLung"], "types": ["Airway"],
     "pairs": [("WholeLung", "Vessel"), ("LeftLung", "Airway")]},
]


@pytest.mark.requires_tools("ExtractChestLabelMap")
@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("name", ["lm-64", "simple_lm",
                                  "crop_ct_partialLungLabelMap"])
def test_extract_chest_label_map(name, selection, tmp_path):
    label_map = DATA / (name + ".nrrd")
    tool("ExtractChestLabelMap", "-i", label_map, "-o", tmp_path / "o.nrrd",
         *selection_options(selection, {"regions": "-r", "types": "-t",
                                        "pairs": ("-b", "-w")}))
    assert_same(api.extract_chest_label_map(label_map, **selection),
                tmp_path / "o.nrrd")


@pytest.mark.requires_tools("CropLung")
@pytest.mark.parametrize("selection, padding, mask_value", [
    ({"regions": ["RightLung"]}, (2, 2, 2), None),
    ({"regions": ["LeftLung"]}, (0, 3, 50), -1000),
    ({"regions": ["WholeLung"]}, (0, 0, 0), 0),
    ({"types": ["Vessel"]}, (1, 0, 0), 5),
    ({"pairs": [("LeftLung", "Vessel")]}, (0, 0, 0), 0),
])
def test_crop_lung(selection, padding, mask_value, tmp_path):
    tool("CropLung", "--ict", CT, "--ilm", LABEL_MAP,
         "--oct", tmp_path / "ct.nrrd", "--olm", tmp_path / "lm.nrrd",
         "--padding", ",".join(map(str, padding)),
         "-m", int(mask_value is not None), "-v", mask_value or 0,
         *selection_options(selection, {"regions": "--cipr", "types": "--cipt",
                                        "pairs": ("--rpair", "--tpair")}))
    cropped = api.crop_lung(CT, LABEL_MAP, **selection, padding=padding,
                            mask_value=mask_value)
    assert_same(cropped.ct, tmp_path / "ct.nrrd")
    assert_same(cropped.label_map, tmp_path / "lm.nrrd")


@pytest.mark.requires_tools("CropLung")
@pytest.mark.parametrize("flag, output", [("--oct", "ct"),
                                          ("--olm", "label_map")])
def test_crop_lung_with_a_single_output(flag, output, tmp_path):
    tool("CropLung", "--ict", CT, "--ilm", LABEL_MAP, "--cipr", "LeftLung",
         flag, tmp_path / "o.nrrd")
    cropped = api.crop_lung(CT, LABEL_MAP, ["LeftLung"])
    assert_same(getattr(cropped, output), tmp_path / "o.nrrd")


@pytest.mark.requires_tools("RemapLabelMap")
def test_remap_label_map(tmp_path):
    label_map = DATA / "simple_lm.nrrd"
    changes = {515: 15, 2: 2, 771: 3}
    tool("RemapLabelMap", "--ilm", label_map, "--olm", tmp_path / "o.nrrd",
         "--il", ",".join(map(str, changes)),
         "--ol", ",".join(map(str, changes.values())))
    assert_same(api.remap_label_map(label_map, changes), tmp_path / "o.nrrd")


REGIONS = [ChestConventions.GetChestRegionName(r)
           for r in (0, 1, 2, 3, 9, 10, 12)]
TYPES = [ChestConventions.GetChestTypeName(t) for t in (0, 2, 3, 4, 5)]
MERGE_FLAGS = {"override_types": "--otypes", "override_regions": "--oregions",
               "override_pairs": "--opairs", "merge_types": "--mtypes",
               "merge_regions": "--mregions", "merge_pairs": "--mpairs"}


@pytest.mark.requires_tools("MergeChestLabelMaps")
@pytest.mark.parametrize("rules", [
    {"union": True},
    {"override_types": TYPES[1:3]},
    {"override_regions": REGIONS[2:5]},
    {"override_pairs": [(REGIONS[4], TYPES[1]), (REGIONS[0], TYPES[2])]},
    {"merge_types": TYPES[1:2]},
    {"merge_regions": REGIONS[4:6]},
    {"merge_pairs": [(REGIONS[4], TYPES[1]), (REGIONS[5], TYPES[0])]},
    {"override_types": TYPES[:3], "override_regions": REGIONS[:3],
     "override_pairs": [(REGIONS[4], TYPES[1])], "merge_types": TYPES[3:],
     "merge_regions": REGIONS[4:6], "merge_pairs": [(REGIONS[5], TYPES[1])]},
])
def test_merge_chest_label_maps(rules, tmp_path):
    random = np.random.default_rng(0)
    images = []
    for name in ("base", "overlay"):
        regions = random.choice([0, 1, 2, 3, 9, 10, 12], (20, 21, 22))
        types = random.choice([0, 2, 3, 4, 5], regions.shape)
        images.append(api.Volume((types * 256 + regions).astype(np.uint16)))
        images[-1].write(tmp_path / (name + ".nrrd"))
    options = []
    for name, values in rules.items():
        if name == "union":
            options.append("-u")
        else:
            options += [MERGE_FLAGS[name], ",".join(np.ravel(values))]
    tool("MergeChestLabelMaps", "-b", tmp_path / "base.nrrd",
         "--overlay", tmp_path / "overlay.nrrd", "-o", tmp_path / "o.nrrd",
         *options)
    assert_same(api.merge_chest_label_maps(*images, **rules),
                tmp_path / "o.nrrd")


def touching_lungs(seed, first_slice):
    """Two ellipses that are joined in some slices, with noise."""
    random = np.random.default_rng(seed)
    x, y = np.mgrid[:64, :50]
    labels = np.zeros((64, 50, 12), np.uint16)
    for z in range(labels.shape[2]):
        width = 13 + 5 * np.sin(z / 3 + seed)
        for center in (19, 45):
            labels[..., z] |= (((x - center) / width) ** 2 +
                               ((y - 25) / 17) ** 2 < 1)
        if z == first_slice or (z > first_slice and random.random() < 0.6):
            row = random.integers(12, 34)
            labels[16:48, row:row + random.integers(1, 8), z] = 1
    noise = random.integers(-60, 61, labels.shape)
    ct = np.where(labels > 0, -850, 30) + noise
    return api.Volume(ct.astype(np.int16)), api.Volume(labels)


@pytest.mark.requires_tools("SplitLeftLungRightLung")
@pytest.mark.parametrize("seed, first_slice, options", [
    (0, 1, {}),
    (1, 2, {"split_radius": 2, "exponential_coefficient": 50,
            "exponential_time_constant": -300}),
    # The C++ tool failed when the lungs were joined in the first slice
    (2, 0, {}),
])
def test_split_left_lung_right_lung(seed, first_slice, options, tmp_path):
    ct, label_map = touching_lungs(seed, first_slice)
    ct.write(tmp_path / "ct.nrrd")
    label_map.write(tmp_path / "lm.nrrd")
    flags = {"split_radius": "-r", "exponential_coefficient": "-c",
             "exponential_time_constant": "-t"}
    tool("SplitLeftLungRightLung", "--ct", tmp_path / "ct.nrrd",
         "--lm", tmp_path / "lm.nrrd", "-o", tmp_path / "o.nrrd",
         *[a for name, value in options.items() for a in (flags[name], value)])
    result = api.split_left_lung_right_lung(ct, label_map, **options)
    assert (result.array != label_map.array).any()
    assert_same(result, tmp_path / "o.nrrd")


def distance_maps(method, flags, options, positive, tmp_path):
    label_map = DATA / "wholeLung-64.nrrd"
    tool("ComputeDistanceMap", "-l", label_map, "-d", tmp_path / "o.nrrd",
         "-m", method, *["-p"] * positive, *flags)
    return api.compute_distance_map(label_map, method,
                                    interior_is_positive=positive, **options)


@pytest.mark.requires_tools("ComputeDistanceMap")
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("flags, options, tolerance", [
    # In mm and in mm^2
    ([], {}, 1e-4),
    (["--squaredDistance"], {"squared_distance": True}, 1e-2),
    (["-s", 2], {"downsample_factor": 2}, 1e-4),
])
def test_compute_distance_map(flags, options, tolerance, positive, tmp_path):
    assert_same(distance_maps("Maurer", flags, options, positive, tmp_path),
                tmp_path / "o.nrrd", tolerance)


@pytest.mark.requires_tools("ComputeDistanceMap")
@pytest.mark.parametrize("positive", [False, True])
def test_compute_approximate_distance_map(positive, tmp_path):
    result = distance_maps("Danielsson", [], {}, positive, tmp_path)
    difference = np.abs(result.array -
                        api.Volume.read(tmp_path / "o.nrrd").array)
    # This method doesn't always find the nearest voxel of the border, and the
    # one that it finds in case of doubt depends on the processor
    assert np.mean(difference > 1e-4) < 0.01
    assert difference.max() < min(result.spacing)


@pytest.mark.requires_tools("ComputeDistanceMap")
@pytest.mark.parametrize("method", ["Maurer", "Danielsson"])
@pytest.mark.parametrize("positive", [False, True])
def test_signs_of_the_distance_map_tool(method, positive, tmp_path):
    distance_maps(method, [], {}, positive, tmp_path)
    distances = api.Volume.read(tmp_path / "o.nrrd").array
    inside = api.Volume.read(DATA / "wholeLung-64.nrrd").array != 0
    if not positive:
        distances = -distances
    assert (distances[inside] >= 0).all()
    assert (distances[~inside] < 0).all()


@pytest.fixture
def transforms(tmp_path):
    affine = sitk.AffineTransform(3)
    affine.Rotate(0, 2, 0.3)
    affine.Scale((1.1, 0.9, 1.05))
    affine.SetTranslation((7, -3, 11))
    sitk.WriteTransform(affine, str(tmp_path / "affine.tfm"))
    return [DATA / "TranslationRotation.tfm", tmp_path / "affine.tfm"]


@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize("invert_first", [False, True])
class TestResampling:
    @pytest.mark.requires_tools("ResampleCT")
    def test_resample_ct(self, transforms, number, invert_first, tmp_path):
        transforms = transforms[:number]
        tool("ResampleCT", "--ict", CT, "--destct", MOVED_CT,
             "--oct", tmp_path / "o.nrrd",
             "--itx", ",".join(map(str, transforms)),
             *["--invertTransformation"] * invert_first)
        assert_same(api.resample_ct(CT, MOVED_CT, transforms, invert_first),
                    tmp_path / "o.nrrd", tolerance=1)

    @pytest.mark.requires_tools("ResampleLabelMap")
    def test_resample_label_map(self, transforms, number, invert_first,
                                tmp_path):
        transforms = transforms[:number]
        tool("ResampleLabelMap", "-l", LABEL_MAP, "-d", MOVED_LABEL_MAP,
             "-r", tmp_path / "o.nrrd",
             "-t", ",".join(map(str, transforms)), *["-f"] * invert_first)
        assert_same(api.resample_label_map(LABEL_MAP, MOVED_LABEL_MAP,
                                           transforms, invert_first),
                    tmp_path / "o.nrrd")


@pytest.mark.requires_tools("ComputeIntensityStatistics")
@pytest.mark.parametrize("ct, label_map", [
    ("ct-64", "lm-64"), ("simple_ct", "simple_lm"),
    ("crop_ct", "crop_ct_partialLungLabelMap")])
def test_compute_intensity_statistics(ct, label_map, tmp_path):
    ct, label_map = (DATA / (n + ".nrrd") for n in (ct, label_map))
    tool("ComputeIntensityStatistics", "-c", ct, "-l", label_map,
         "-o", tmp_path / "o.csv")
    with open(tmp_path / "o.csv") as f:
        expected = list(csv.DictReader(f))
    rows = api.compute_intensity_statistics(ct, label_map)
    assert [(row.region, row.type) for row in rows] == \
        [(row["Region"], row["Type"]) for row in expected]
    for row, other in zip(rows, expected):
        for name in ("Mean", "STD", "Min", "Max", "Median"):
            # The tool writes six digits
            assert getattr(row, name.lower()) == \
                pytest.approx(float(other[name]), rel=1e-5, abs=1e-6), name
