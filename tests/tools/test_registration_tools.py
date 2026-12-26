"""Tools that register images, or measure how well they are registered."""
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest
import SimpleITK as sitk

from cip_python import api

from .conftest import run

tools = pytest.mark.requires_tools
SPACING = (2.0, 1.0, 4.0)


def random_shapes(dimension):
    """Two overlapping boxes, with label 1, in images of the same size."""
    shape = (20, 24, 16)[:dimension]
    fixed, moving = np.zeros((2,) + shape, np.uint16)
    fixed[(slice(4, 12),) * dimension] = 1
    moving[(slice(6, 13),) * dimension] = 1
    moving[0] = 5
    return fixed, moving


def write(array, path):
    image = sitk.GetImageFromArray(array.T)
    image.SetSpacing(SPACING[:array.ndim])
    sitk.WriteImage(image, path)
    return path


def write_translation(path, voxels):
    transform = sitk.AffineTransform(len(voxels))
    transform.SetTranslation([float(n * s) for n, s in zip(voxels, SPACING)])
    sitk.WriteTransform(transform, path)
    return path


def dice(first, second):
    return 2 * (first & second).sum() / (first.sum() + second.sum())


@pytest.mark.parametrize("tool, dimension", [
    pytest.param("GetTransformationKappa", 2,
                 marks=tools("GetTransformationKappa")),
    pytest.param("GetTransformationKappa", 3,
                 marks=tools("GetTransformationKappa")),
    pytest.param("GetTransformationKappa2D", 2,
                 marks=tools("GetTransformationKappa2D"))])
@pytest.mark.parametrize("shift, inverse", [(0, False), (2, False), (-2, True)])
def test_get_transformation_kappa(tmp_path, tool, dimension, shift, inverse):
    fixed, moving = random_shapes(dimension)
    arguments = [write(fixed, tmp_path / "fixed.nrrd"),
                 write(moving, tmp_path / "moving.nrrd"),
                 tmp_path / "out.xml", "a", "b"]
    names = ["--fct", "--mct", "-x", "-u", "-s"]
    transform_flag = "-t"
    if tool.endswith("2D"):
        names[:3] = ["-g", "-a", "-e"]
        transform_flag = "-q"
    else:
        arguments.append(dimension)
        names.append("--dimension")
    if shift:
        arguments.append(write_translation(tmp_path / "shift.tfm",
                                           (shift,) * dimension))
        names.append(transform_flag)
        if inverse:
            arguments.append(0)
            names.append("--invertTransformations")
    run(tool, *(value for pair in zip(names, arguments) for value in pair))

    result = ElementTree.parse(tmp_path / "out.xml")
    assert result.findtext("SimilarityMeasure") == "Kappa"
    assert result.findtext("fixedID") == "a"
    assert result.findtext("movingID") == "b"
    if shift:
        moving = np.roll(moving, (-2,) * dimension, range(dimension))
        assert result.find("transformation").get("isInverse") == str(inverse)
    assert float(result.findtext("SimilarityValue")) == pytest.approx(
        dice(fixed == 1, moving == 1), rel=1e-5)


@tools("GetTransformationSimilarityMetric")
@pytest.mark.parametrize("metric", ["nc", "msqr", "NMI", "MI", "gd"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_get_transformation_similarity_metric(tmp_path, metric, dimension):
    if metric == "gd" and dimension == 2:
        pytest.skip("ITK computes this metric only in 3D")
    random = np.random.default_rng(3)
    shape = (20, 24, 16)[:dimension]
    # The kernels of the mutual information have a width of 13.5
    fixed = random.integers(-100, 100, shape).astype(np.int16)
    moving = np.roll(fixed, 1, 0)
    write(moving, tmp_path / "moving.nrrd")
    fixed += random.integers(-10, 10, shape).astype(np.int16)
    write(fixed, tmp_path / "fixed.nrrd")
    # ITK takes as many samples as voxels in the image, so that some of the
    # voxels in the mask count more unless it has exactly half of the image
    mask = np.zeros(shape, np.uint8)
    mask[5:15] = 1
    write(mask, tmp_path / "mask.nrrd")

    def similarity(shift):
        run("GetTransformationSimilarityMetric", "--dim", dimension,
            "--fct", tmp_path / "fixed.nrrd",
            "--mct", tmp_path / "moving.nrrd",
            "--flm", tmp_path / "mask.nrrd",
            "--itx", write_translation(
                tmp_path / "shift.tfm", (shift,) + (0,) * (dimension - 1)),
            "--SimilarityMetric", metric, "--oxml", tmp_path / "out.xml")
        result = ElementTree.parse(tmp_path / "out.xml")
        return float(result.findtext("SimilarityValue"))

    registered, not_registered = similarity(1), similarity(0)
    if metric in ("nc", "msqr"):
        inside = mask > 0
        for value, image in ((registered, np.roll(moving, -1, 0)),
                             (not_registered, moving)):
            first, second = (a[inside].astype(float) for a in (fixed, image))
            if metric == "msqr":
                expected = np.square(first - second).mean()
            else:
                expected = -(first * second).sum() / np.sqrt(
                    np.square(first).sum() * np.square(second).sum())
            assert value == pytest.approx(expected, rel=1e-4)
    if metric in ("nc", "msqr"):
        assert registered < not_registered
    else:
        assert registered > not_registered


@tools("GetTransformationSimilarityMetric")
def test_similarity_metric_reports_missing_images(tmp_path):
    run("GetTransformationSimilarityMetric", "--fct", tmp_path / "no.nrrd",
        "--mct", tmp_path / "no.nrrd", "--oxml", tmp_path / "out.xml",
        code=4)
    assert not (tmp_path / "out.xml").exists()


@tools("GenerateAtlasConvexHull")
def test_generate_atlas_convex_hull(tmp_path):
    x, y, z = np.ogrid[:50, :40, :6]
    left = (np.hypot(x - 35, y - 20) < 9) & (z > 0)
    right = (np.hypot(x - 14, y - 20) < 9) & (z > 0)
    for name, lung in (("left", left), ("right", right)):
        atlas = np.where(lung, 900, 100).astype(np.uint16)
        api.Volume(atlas, SPACING, (-50, -30, 10)).write(
            tmp_path / (name + ".nrrd"))
    run("GenerateAtlasConvexHull", "-l", tmp_path / "left.nrrd", "-r",
        tmp_path / "right.nrrd", "-o", tmp_path / "hull.nrrd", "-n", 0)
    hull = api.Volume.read(tmp_path / "hull.nrrd")
    assert hull.spacing == SPACING
    assert hull.origin == pytest.approx((-50, -30, 10))
    # Without rotations, it fills between the lungs along each axis
    expected = left | right
    middle = expected.any(axis=0) & (z[0] > 0)
    first = expected.argmax(axis=0)
    last = 49 - expected[::-1].argmax(axis=0)
    expected = middle & (x >= first) & (x <= last)
    np.testing.assert_array_equal(hull.array > 0, expected)

    run("GenerateAtlasConvexHull", "-l", tmp_path / "left.nrrd", "-r",
        tmp_path / "right.nrrd", "-o", tmp_path / "hull.nrrd")
    rotated = api.Volume.read(tmp_path / "hull.nrrd").array > 0
    assert dice(rotated, expected) > 0.8
    assert not rotated[..., 0].any()


@tools("RegisterLungAtlas")
def test_register_lung_atlas(tmp_path):
    vtk = pytest.importorskip("vtk")
    # The ribs are an ellipsoid shell, and the mesh is the same shell moved
    center, radii = np.array([5.0, -3.0, 8.0]), np.array([30.0, 22.0, 26.0])
    shift = np.array([12.0, -7.0, 9.0])
    shape, origin = (40, 60, 21), np.array([-35.0, -33.0, -34.0])
    points = np.moveaxis(np.indices(shape), 0, -1) * SPACING + origin
    distance = np.sqrt((((points - center) / radii) ** 2).sum(-1))
    ct = np.where(np.abs(distance - 1) < 0.07, 900, -100).astype(np.int16)
    api.Volume(ct, SPACING, origin).write(tmp_path / "ct.nrrd")
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(1)
    sphere.SetThetaResolution(30)
    sphere.SetPhiResolution(30)
    transform = vtk.vtkTransform()
    transform.Translate(*(center - shift))
    transform.Scale(*radii)
    mover = vtk.vtkTransformPolyDataFilter()
    mover.SetInputConnection(sphere.GetOutputPort())
    mover.SetTransform(transform)
    for writer, name in ((vtk.vtkPolyDataWriter(), "mesh.vtk"),
                         (vtk.vtkXMLPolyDataWriter(), "mesh.vtp")):
        writer.SetInputConnection(mover.GetOutputPort())
        writer.SetFileName(str(tmp_path / name))
        if name.endswith("vtp"):  # VTK 9.1 can't always read appended data
            writer.SetDataModeToBinary()
        writer.Write()
        run("RegisterLungAtlas", "-c", tmp_path / "ct.nrrd", "-m",
            tmp_path / name, "-o", tmp_path / "out.tfm", "-i", 50)
        result = sitk.ReadTransform(tmp_path / "out.tfm")
        moved = result.TransformPoint((center - shift).tolist())
        np.testing.assert_allclose(moved, center, atol=1.5)
