"""Tools that process images, or create pictures from them."""
import itertools

import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api
from cip_python.common import ChestConventions

from .conftest import ORIGIN, SPACING, run

tools = pytest.mark.requires_tools


@tools("CreateVolumeFromSlices")
def test_create_volume_from_slices(chest, tmp_path):
    ct = chest.ct.array[..., :5]
    for i in range(ct.shape[2]):
        sitk.WriteImage(sitk.GetImageFromArray(ct[..., i].T),
                        tmp_path / ("slice_%03d.nrrd" % (i + 1)))
    run("CreateVolumeFromSlices", "-p", tmp_path / "slice_%03d.nrrd",
        "--fslice", 1, "--lslice", 5, "--spacing", "2,2.5,3",
        "--origin", "-60,-50,20", "-o", tmp_path / "out.nrrd")
    result = api.Volume.read(tmp_path / "out.nrrd")
    np.testing.assert_array_equal(result.array, ct)
    assert result.spacing == pytest.approx(SPACING)
    assert result.origin == pytest.approx(ORIGIN)


@tools("FindPatchMatch")
def test_find_patch_match(chest, tmp_path):
    patch = chest.ct.array[12:20, 9:16, 7:8]
    api.Volume(patch, SPACING, ORIGIN).write(tmp_path / "patch.nrrd")
    printed = run("FindPatchMatch", "--ict", chest.ct_file, "--patch",
                  tmp_path / "patch.nrrd")
    assert "[12, 9, 7]" in printed.splitlines()


@tools("ComputeStrainFromDeformationField")
@pytest.mark.parametrize("strain", ["Lagrangian", "Almansi", "Infinitesimal"])
def test_compute_strain_from_deformation_field(tmp_path, strain):
    # Each axis is stretched by a different and constant amount
    slopes = np.array([0.1, -0.05, 0.2])
    grid = np.stack(np.meshgrid(*(np.arange(n) * s for n, s in
                                  zip((12, 13, 14), SPACING)), indexing="ij"),
                    axis=-1)
    field = sitk.GetImageFromArray((grid * slopes).transpose(2, 1, 0, 3),
                                   isVector=True)
    field.SetSpacing(SPACING)
    sitk.WriteImage(sitk.Cast(field, sitk.sitkVectorFloat32),
                    tmp_path / "field.nrrd")
    outputs = [tmp_path / ("strain%d.nrrd" % i) for i in (1, 2, 3)]
    run("ComputeStrainFromDeformationField", "-i", tmp_path / "field.nrrd",
        "-t", strain, *itertools.chain(*(
            ("--outputL%d" % (i + 1), f) for i, f in enumerate(outputs))))
    expected = {"Lagrangian": slopes + slopes ** 2 / 2,
                "Almansi": slopes - slopes ** 2 / 2,
                "Infinitesimal": slopes}[strain]
    for output, value in zip(outputs, sorted(expected)):
        array = sitk.GetArrayFromImage(sitk.ReadImage(output))
        np.testing.assert_allclose(array[3:-3, 3:-3, 3:-3], value, atol=1e-5)


@tools("GraphCutsOptimization")
@pytest.mark.parametrize("method", ["Swap", "Expansion"])
def test_graph_cuts_optimization(tmp_path, method):
    random = np.random.default_rng(1)
    source, sink = random.integers(0, 30, (2, 7))
    weights = np.triu(random.integers(0, 12, (7, 7)) *
                      (random.random((7, 7)) < 0.5), 1)
    np.savetxt(tmp_path / "source.txt", source, "%d")
    np.savetxt(tmp_path / "sink.txt", sink, "%d")
    np.savetxt(tmp_path / "weights.txt", weights, "%d")
    run("GraphCutsOptimization", "--source", tmp_path / "source.txt",
        "--sink", tmp_path / "sink.txt", "--adj", tmp_path / "weights.txt",
        "--m", method, "--out", tmp_path / "out.txt")

    def energy(labels):
        labels = np.asarray(labels)
        return np.where(labels == 1, sink, source).sum() + \
            (weights * (labels[:, None] != labels)).sum()

    result = np.loadtxt(tmp_path / "out.txt", dtype=int)
    assert energy(result) == min(
        map(energy, itertools.product((0, 1), repeat=7)))


@tools("GenerateLesionSegmentation")
def test_generate_lesion_segmentation(tmp_path):
    size = 60
    distance = np.sqrt(((np.indices((size,) * 3) - size / 2) ** 2).sum(0))
    ct = np.where(distance < 9, 40, -850).astype(np.int16)
    ct += np.random.default_rng(0).normal(0, 10, ct.shape).astype(np.int16)
    ct = api.Volume(ct, (1, 1, 1), (-30, -30, -30))
    ct.write(tmp_path / "ct.nrrd")
    run("GenerateLesionSegmentation", "-i", tmp_path / "ct.nrrd", "-o",
        tmp_path / "out.nrrd", "--seeds", "1,-1,0.5", "--maximumRadius", 20,
        "-f")
    result = api.Volume.read(tmp_path / "out.nrrd")
    assert result.shape == ct.shape
    segmented, lesion = result.array > -0.5, distance < 9
    dice = 2 * (segmented & lesion).sum() / (segmented.sum() + lesion.sum())
    assert dice > 0.9


def read_picture(path):
    """Pixels of a picture, indexed as [column, row]."""
    array = sitk.GetArrayFromImage(sitk.ReadImage(path))
    return array.swapaxes(0, 1)


@tools("GenerateOverlayImages")
@pytest.mark.parametrize("plane, axis", [("-x", 0), ("-y", 1), ("-z", 2)])
def test_generate_overlay_images(chest, tmp_path, plane, axis):
    pictures = [tmp_path / ("%d.png" % i) for i in range(3)]
    run("GenerateOverlayImages", "-c", chest.ct_file, "-l", chest.labels_file,
        "-o", ",".join(map(str, pictures)), plane, "--opacity", 0,
        "--window", 1000, "--level", -500)
    present = np.flatnonzero(chest.labels.array.any(
        axis=tuple(a for a in range(3) if a != axis)))
    first, last = present[[0, -1]]
    for i, picture in enumerate(pictures):
        slice_ = chest.ct.array.take(first + (i + 1) * (last - first) // 4,
                                     axis)
        if axis != 2:
            slice_ = slice_[:, ::-1]
        expected = (slice_ / 1000 * 255 + 255).clip(0, 255)
        array = read_picture(picture)
        for channel in range(3):
            np.testing.assert_allclose(array[..., channel], expected, atol=1)


@tools("GenerateOverlayImages")
def test_generate_overlay_images_of_all_slices(chest, tmp_path):
    run("GenerateOverlayImages", "-c", chest.ct_file, "-l", chest.labels_file,
        "--prefix", tmp_path / "slice", "-z", "--all", "--opacity", 1,
        "--window", 1000, "--level", -500)
    labels = chest.labels.array
    present = np.flatnonzero(labels.any(axis=(0, 1)))
    pictures = sorted(tmp_path.glob("slice*.png"))
    assert len(pictures) == present.size
    slice_ = labels[..., present[5]]
    array = read_picture(pictures[5])
    for value in np.unique(slice_[slice_ > 0]):
        color = ChestConventions.GetChestRegionColor(int(value))
        np.testing.assert_allclose(array[slice_ == value],
                                   np.tile(color, ((slice_ == value).sum(), 1))
                                   * 255, atol=1)


@tools("QualityControl")
def test_quality_control_lobes(chest, tmp_path):
    names = {option: [tmp_path / ("%s%d.png" % (option, i)) for i in (0, 1)]
             for option in ("leftlobe", "rightlobe", "leftct", "rightct")}
    arguments = []
    for option, files in names.items():
        arguments += ["--" + option, ",".join(map(str, files))]
    run("QualityControl", "--ict", chest.ct_file, "--ilm", chest.labels_file,
        *arguments)
    for option, files in names.items():
        for file in files:
            array = read_picture(file).astype(int)
            has_color = np.ptp(array, axis=-1).max() > 0
            assert has_color == option.endswith("lobe")
            assert array.std() > 0


@tools("QualityControl")
def test_quality_control_projections(chest, tmp_path):
    lungs = [api.label_from(name, "UndefinedType")
             for name in ("RightLung", "LeftLung")]
    labels = np.select([chest.labels.array == 0, chest.labels.array < 7],
                       [0, lungs[0]], lungs[1]).astype(np.uint16)
    labels[28:32, 18:22][labels[28:32, 18:22] == 0] = api.label_from(
        "UndefinedRegion", "Airway")
    chest.labels.with_array(labels).write(tmp_path / "labels.nrrd")
    run("QualityControl", "--ilm", tmp_path / "labels.nrrd", "--lung",
        tmp_path / "lung.png", "--airway", tmp_path / "airway.png")
    # As seen from the front of the patient
    right, left, airways = ((labels == value).any(axis=1)[::-1, ::-1]
                            for value in np.unique(labels)[1:])
    picture = read_picture(tmp_path / "lung.png")
    np.testing.assert_array_equal(picture > 0, left | right)
    assert set(np.unique(picture[left & ~right])) == {36}
    assert set(np.unique(picture[right & ~left])) == {216}
    np.testing.assert_array_equal(
        read_picture(tmp_path / "airway.png") > 0, airways)
