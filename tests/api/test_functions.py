"""Results of the functions that don't need the C++ tools, on small images."""
import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api
from cip_python.api.crop_lung import main

LEFT, RIGHT, WHOLE = 3, 2, 1
LEFT_SUPERIOR = api.parse_region("LeftSuperiorLobe")
VESSEL = 3 * 256


@pytest.fixture
def label_map():
    array = np.zeros((10, 8, 6), np.uint16)
    array[1:4, 2:6, 1:5] = RIGHT
    array[6:9, 3:5, 2:4] = LEFT_SUPERIOR
    array[7, 3, 2] = LEFT_SUPERIOR + VESSEL
    return api.Volume(array, (0.5, 0.75, 2), (10, -20, 30),
                      (1, 0, 0, 0, -1, 0, 0, 0, -1))


@pytest.fixture
def ct(label_map):
    return label_map.with_array(
        np.arange(label_map.array.size, dtype=np.int16).reshape(
            label_map.shape) - 200)


def test_crop_includes_the_parts_of_a_region(ct, label_map):
    # The label map has a lobe and no voxel with the label of the left lung
    cropped = api.crop_lung(ct, label_map, ["LeftLung"], mask_value=None)
    np.testing.assert_array_equal(cropped.ct.array, ct.array[6:9, 3:5, 2:4])
    np.testing.assert_array_equal(cropped.label_map.array,
                                  label_map.array[6:9, 3:5, 2:4])
    corner = label_map.to_sitk().TransformIndexToPhysicalPoint((6, 3, 2))
    assert cropped.ct.origin == pytest.approx(corner)
    assert cropped.ct.spacing == ct.spacing
    assert cropped.ct.direction == ct.direction


def test_crop_padding_stays_in_the_image(ct, label_map):
    cropped = api.crop_lung(ct, label_map, ["LeftLung"], padding=(1, 4, 100))
    assert cropped.ct.shape == (5, 8, 6)


def test_crop_masks_the_voxels_without_label(ct, label_map):
    cropped = api.crop_lung(ct, label_map, [WHOLE], mask_value=-1000)
    background = cropped.label_map.array == 0
    assert background.any()
    assert (cropped.ct.array[background] == -1000).all()
    assert (cropped.ct.array[~background] != -1000).all()


def test_crop_by_type_and_pair(ct, label_map):
    for selection in ({"types": ["Vessel"]},
                      {"pairs": [("WholeLung", "Vessel")]}):
        assert api.crop_lung(ct, label_map, **selection).ct.shape == (1, 1, 1)
    with pytest.raises(ValueError, match="does not have any"):
        api.crop_lung(ct, label_map, pairs=[("RightLung", "Vessel")])


@pytest.mark.parametrize("arguments, message", [
    ({}, "at least one"),
    ({"regions": "LeftLung"}, "as a list"),
    ({"regions": ["LeftLung"], "padding": (1, 1)}, "padding"),
    ({"regions": ["LeftLung"], "padding": (1, 1, -1)}, "padding"),
    ({"regions": ["LeftLung"], "mask_value": 40000}, "mask value"),
])
def test_crop_errors(ct, label_map, arguments, message):
    with pytest.raises(ValueError, match=message):
        api.crop_lung(ct, label_map, **arguments)


def test_crop_from_the_command_line(ct, label_map, tmp_path):
    names = {k: str(tmp_path / (k + ".nrrd")) for k in
             ("ict", "ilm", "oct", "olm")}
    ct.write(names["ict"])
    label_map.write(names["ilm"])
    main(["--cipr", "LeftLung", "--padding", "1,1,0", "-v", "-5"] +
         [text for k, v in names.items() for text in ("--" + k, v)])
    expected = api.crop_lung(ct, label_map, ["LeftLung"], padding=(1, 1, 0),
                             mask_value=-5)
    np.testing.assert_array_equal(api.Volume.read(names["oct"]).array,
                                  expected.ct.array)
    np.testing.assert_array_equal(api.Volume.read(names["olm"]).array,
                                  expected.label_map.array)


def test_extract_label_map(label_map):
    lung = api.extract_chest_label_map(label_map, ["LeftLung"]).array
    assert set(np.unique(lung)) == {0, LEFT}
    np.testing.assert_array_equal(lung > 0, (label_map.array & 255) ==
                                  LEFT_SUPERIOR)


def test_remap_label_map(label_map):
    remapped = api.remap_label_map(label_map, {RIGHT: LEFT_SUPERIOR,
                                               LEFT_SUPERIOR: RIGHT}).array
    np.testing.assert_array_equal(remapped == RIGHT,
                                  label_map.array == LEFT_SUPERIOR)
    np.testing.assert_array_equal(remapped == LEFT_SUPERIOR,
                                  label_map.array == RIGHT)


def test_inputs_are_not_modified(ct, label_map):
    before = ct.array.copy(), label_map.array.copy()
    api.crop_lung(ct, label_map, ["WholeLung"], mask_value=7)
    api.extract_chest_label_map(label_map, ["WholeLung"])
    api.merge_chest_label_maps(label_map, label_map, union=True)
    api.remap_label_map(label_map, {RIGHT: LEFT})
    api.compute_distance_map(label_map)
    api.compute_intensity_statistics(ct, label_map)
    np.testing.assert_array_equal(ct.array, before[0])
    np.testing.assert_array_equal(label_map.array, before[1])


@pytest.mark.parametrize("positive, sign", [(False, 1), (True, -1)])
def test_sign_of_the_distance_map(positive, sign):
    labels = np.zeros((9, 9, 9), np.uint16)
    labels[3:6, 3:6, 3:6] = 1
    distance = api.compute_distance_map(
        api.Volume(labels, (1, 1, 2)), interior_is_positive=positive).array
    assert np.sign(distance[4, 4, 4]) == -sign
    assert distance[0, 4, 4] == pytest.approx(sign * 3)
    assert distance[4, 4, 0] == pytest.approx(sign * 6)


@pytest.mark.parametrize("value", [0, 1])
def test_distance_map_needs_a_border(value):
    with pytest.raises(ValueError):
        api.compute_distance_map(
            api.Volume(np.full((3, 3, 3), value, np.uint16)))


def test_resample_with_a_translation(ct, label_map):
    # The transform goes from the result to the original image
    transform = sitk.TranslationTransform(3, (0.5, 0, 0))
    moved = api.resample_label_map(label_map, label_map, transform).array
    np.testing.assert_array_equal(moved[:-1], label_map.array[1:])
    assert (moved[-1] == 0).all()
    moved = api.resample_ct(ct, ct, [transform], invert_first=True).array
    np.testing.assert_array_equal(moved[1:], ct.array[:-1])
    with pytest.raises(ValueError, match="no transform"):
        api.resample_ct(ct, ct, invert_first=True)


def test_statistics(ct, label_map):
    rows = {(row.region, row.type): row for row in
            api.compute_intensity_statistics(ct, label_map)}
    row = rows["LeftSuperiorLobe", "Vessel"]
    value = ct.array[7, 3, 2]
    assert row.mean == row.min == row.max == row.median == value


def test_sizes_must_match(ct, label_map):
    small = api.Volume(label_map.array[1:])
    with pytest.raises(ValueError, match="different sizes"):
        api.crop_lung(ct, small, ["WholeLung"])
    with pytest.raises(ValueError, match="different sizes"):
        api.compute_intensity_statistics(ct, small)
    with pytest.raises(ValueError, match="different sizes"):
        api.merge_chest_label_maps(label_map, small, union=True)
