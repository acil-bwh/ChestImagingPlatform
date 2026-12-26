"""Order of the arrays, conversion of the images and region hierarchy."""
import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api
from cip_python.api.volume import load_ct, load_label_map
from cip_python.common import ChestConventions
from cip_python.input_output import ImageReaderWriter


@pytest.fixture
def volume():
    return api.Volume(np.arange(24, dtype=np.int16).reshape(2, 3, 4),
                      (0.5, 0.6, 2.5), (-10, 20, 30),
                      (1, 0, 0, 0, -1, 0, 0, 0, -1))


def test_arrays_are_indexed_as_x_y_z(volume, tmp_path):
    image = volume.to_sitk()
    assert image.GetSize() == (2, 3, 4)
    assert image.GetPixel(1, 2, 3) == volume.array[1, 2, 3]
    assert image.GetSpacing() == volume.spacing
    assert image.GetOrigin() == volume.origin
    assert image.GetDirection() == volume.direction

    volume.write(tmp_path / "volume.nrrd")
    same, _ = ImageReaderWriter().read_in_numpy(str(tmp_path / "volume.nrrd"))
    np.testing.assert_array_equal(same, volume.array)


def test_every_kind_of_image_is_accepted(volume, tmp_path):
    file_name = tmp_path / "volume.nrrd"
    volume.write(file_name)
    for image in (volume, volume.to_sitk(), file_name, str(file_name)):
        loaded = load_ct(image)
        np.testing.assert_array_equal(loaded.array, volume.array)
        assert loaded.array.dtype == np.int16
        assert loaded.spacing == pytest.approx(volume.spacing)
        assert loaded.origin == pytest.approx(volume.origin)
        assert loaded.direction == pytest.approx(volume.direction)


def test_values_are_never_changed_silently(volume):
    labels = load_label_map(volume.with_array(volume.array.astype(np.int64)))
    assert labels.array.dtype == np.uint16
    with pytest.raises(ValueError, match="out of the range"):
        load_label_map(volume.with_array(volume.array - 1))
    with pytest.raises(ValueError, match="whole numbers"):
        load_ct(volume.with_array(volume.array + 0.5))
    with pytest.raises(ValueError, match="out of the range"):
        load_ct(volume.with_array(np.full(volume.shape, np.nan)))
    with pytest.raises(TypeError):
        load_ct(volume.array)


def test_geometry_must_fit_the_array():
    with pytest.raises(ValueError, match="spacing"):
        api.Volume(np.zeros((2, 2, 2)), spacing=(1, 1))


def test_hierarchy_is_the_one_of_the_chest_conventions():
    check = ChestConventions.CheckSubordinateSuperiorChestRegionRelationship
    for region in range(ChestConventions.GetNumberOfEnumeratedChestRegions()):
        for superior in range(
                ChestConventions.GetNumberOfEnumeratedChestRegions()):
            assert api.region_is_within(region, superior) == \
                check(region, superior)


@pytest.mark.parametrize("region, superior, expected", [
    ("LeftLung", "LeftLung", True),
    ("LeftLung", "WholeLung", True),
    ("LeftSuperiorLobe", "LeftLung", True),
    ("LeftSuperiorLobe", "WholeLung", True),
    ("LeftSuperiorLobe", "RightLung", False),
    ("WholeLung", "LeftLung", False),
])
def test_region_is_within(region, superior, expected):
    assert api.region_is_within(region, superior) is expected
    assert api.regions_within(superior)[api.parse_region(region)] == expected


def test_labels():
    label = api.label_from("LeftLung", "Vessel")
    assert label == 3 * 256 + 3
    assert api.region_of(label) == api.parse_region("LeftLung")
    assert api.type_of(label) == api.parse_type("Vessel")
    assert api.parse_region(np.uint8(2)) == 2


@pytest.mark.parametrize("wrong", ["LeftUpperLobe", "", 256, -1, 1.5, None])
def test_unknown_names_are_errors(wrong):
    with pytest.raises(ValueError, match="is not a chest region"):
        api.parse_region(wrong)
    with pytest.raises(ValueError, match="is not a chest type"):
        api.parse_type(wrong)


def test_images_of_two_dimensions():
    image = sitk.Image(3, 2, sitk.sitkInt16)
    assert load_ct(image).shape == (3, 2)
