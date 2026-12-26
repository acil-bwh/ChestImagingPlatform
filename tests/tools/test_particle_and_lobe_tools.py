"""Tools that work with particles and with the surfaces between the lobes."""
import re

import numpy as np
import pytest
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from cip_python import api
from cip_python.common import ChestConventions

from .conftest import ORIGIN, SPACING, fissure_height, run

tools = pytest.mark.requires_tools
CENTER = {"right": -28.0, "left": 28.0}
WIDTH, DEPTH = 44.0, 80.0


def write_particles(path, points, **arrays):
    points = np.asarray(points, float)
    data, vtk_points = vtk.vtkPolyData(), vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points.astype(np.float32), deep=True))
    data.SetPoints(vtk_points)
    for name, values in arrays.items():
        array = numpy_to_vtk(np.asarray(values, np.float32), deep=True)
        array.SetName(name)
        data.GetPointData().AddArray(array)
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetFileVersion(42)
    writer.SetInputData(data)
    writer.Write()
    return path


def read_particles(path):
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    data = reader.GetOutput()
    arrays = data.GetPointData()
    points = np.empty((0, 3)) if data.GetNumberOfPoints() == 0 else \
        vtk_to_numpy(data.GetPoints().GetData())
    return points, {
        arrays.GetArrayName(i): vtk_to_numpy(arrays.GetArray(i))
        for i in range(arrays.GetNumberOfArrays())}, data.GetFieldData()


def fissure_points(side, fissure, n=9, margin=0.8):
    """Points in one of the fissures of the phantom, and their normals."""
    x, y = np.meshgrid(
        CENTER[side] + np.linspace(-.5, .5, n) * WIDTH * margin,
        np.linspace(-.5, .5, n) * DEPTH * margin, indexing="ij")
    x, y = x.ravel(), y.ravel()
    oblique, horizontal = fissure_height(x, y)
    if fissure == "horizontal":
        # Only where it is over the oblique fissure
        over = horizontal - oblique > 4
        x, y, z = x[over], y[over], horizontal[over]
        normal = np.array([0, 0.1, 1])
    else:
        z, normal = oblique, np.array([-0.03, 0.5, 1])
    normal = normal / np.linalg.norm(normal)
    return np.stack([x, y, z], axis=1), np.tile(normal, (x.size, 1))


def write_shape_model(path, side, offset=0.0):
    """Shape model with the fissures of the phantom `offset` mm higher.

    Its only mode moves all the surfaces up and down.
    """
    x, y = np.meshgrid(CENTER[side] + np.linspace(-.5, .5, 5) * WIDTH,
                       np.linspace(-.5, .5, 5) * DEPTH, indexing="ij")
    x, y = x.ravel(), y.ravel()
    heights = [74 - 0.5 * y + 0.03 * x + offset]
    if side == "right":
        heights.append(88.5 - 0.1 * y + offset)
    z = np.concatenate(heights)
    rows = [ORIGIN, SPACING, [1], [z.size], z, [100, 0],
            np.full(z.size, 1 / np.sqrt(z.size))]
    rows += [(a, b, 0) for _ in heights for a, b in zip(x, y)]
    path.write_text("".join(
        ",".join("%.9g" % value for value in row) + "\n" for row in rows))
    return path


@tools("MergeParticleDataSets")
def test_merge_particle_data_sets(tmp_path):
    points = np.random.default_rng(0).uniform(0, 50, (12, 3))
    files = [write_particles(tmp_path / ("%d.vtk" % i), points[part],
                             scale=np.arange(12)[part], hevec0=points[part])
             for i, part in enumerate((slice(0, 7), slice(4, 10),
                                       slice(8, 12)))]
    run("MergeParticleDataSets", *(a for f in files for a in ("-i", f)),
        "--out", tmp_path / "merged.vtk")
    merged, arrays, _ = read_particles(tmp_path / "merged.vtk")
    np.testing.assert_allclose(merged, points, rtol=1e-5)
    np.testing.assert_array_equal(arrays["scale"], np.arange(12))
    np.testing.assert_allclose(arrays["hevec0"], points, rtol=1e-5)


@tools("ReadNRRDsWriteVTK")
@pytest.mark.parametrize("binary", [False, True])
def test_read_nrrds_write_vtk(tmp_path, binary):
    random = np.random.default_rng(0)
    values = {"NA": 4, "val": 1, "hevec0": 3, "hess": 7, "tensor": 9}
    arguments = []
    for name, components in values.items():
        values[name] = random.uniform(-50, 50, (11, components))
        sitk.WriteImage(sitk.GetImageFromArray(values[name]),
                        tmp_path / (name + ".nrrd"))
        arguments += ["-i", tmp_path / (name + ".nrrd"), "-a", name]
    run("ReadNRRDsWriteVTK", *arguments, "-o", tmp_path / "out.vtk",
        "--irad", 1.2, "--srad", 0.7, "--liveth", -10, "--seedth", -20,
        "--spacing", "1,2,3", "--cipr", "LeftLung", "--cipt", "Vessel",
        *(["-b"] if binary else []))
    points, arrays, fields = read_particles(tmp_path / "out.vtk")
    points_and_scale = values.pop("NA")
    values["scale"] = points_and_scale[:, 3:]
    # The symmetric Hessian comes after a mask, and it gets all its values
    values["hess"] = values["hess"][:, [1, 2, 3, 2, 4, 5, 3, 5, 6]]
    np.testing.assert_allclose(points, points_and_scale[:, :3], rtol=1e-4)
    for name, expected in values.items():
        np.testing.assert_allclose(
            arrays[name].reshape(11, -1), expected, rtol=1e-4)
    assert set(arrays["ChestRegionChestType"]) == {
        api.label_from("LeftLung", "Vessel")}
    for name, expected in (("irad", 1.2), ("srad", 0.7), ("liveth", -10),
                           ("seedth", -20), ("spacing", [1, 2, 3])):
        field = vtk_to_numpy(fields.GetArray(name)).ravel()
        np.testing.assert_allclose(field, expected, rtol=1e-6)


def particles_in_and_out(side):
    """Particles in the fissures, off them and with another direction."""
    fissures = ["oblique"] + ["horizontal"] * (side == "right")
    points, normals, names = [], [], []
    for fissure in fissures:
        where, normal = fissure_points(side, fissure, 5)
        across = np.cross(normal, [1, 0, 0])
        points += [where, where, where]
        normals += [normal, across, across]
        names += [fissure] * len(where) + ["none"] * 2 * len(where)
    return np.concatenate(points), np.concatenate(normals), np.array(names)


@tools("ClassifyFissureParticles")
@pytest.mark.parametrize("source", ["shape model", "label map"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_classify_fissure_particles(chest, tmp_path, side, source):
    points, normals, names = particles_in_and_out(side)
    outputs = {"oblique": tmp_path / "oblique.vtk"}
    if side == "right":
        outputs["horizontal"] = tmp_path / "horizontal.vtk"
    if source == "shape model":
        model = write_shape_model(tmp_path / "model.csv", side)
        arguments = ["--irsm" if side == "right" else "--ilsm", model]
    else:
        arguments = ["--lm", chest.labels_file]
        # There are no labels there
        points = np.append(points, [[500, 500, 500]], axis=0)
        normals = np.append(normals, [[0, 0, 1]], axis=0)
        names = np.append(names, "none")
    write_particles(tmp_path / "in.vtk", points, hevec2=normals,
                    scale=np.arange(len(points)))
    for name, output in outputs.items():
        arguments += ["--o" + side[0] + name[0], output]
    run("ClassifyFissureParticles", "--ifp", tmp_path / "in.vtk", *arguments)
    for name, output in outputs.items():
        _, arrays, _ = read_particles(output)
        expected = np.flatnonzero(names == name)
        found = arrays["scale"].astype(int)
        assert (names[found] != "none").all()
        # The surfaces from labels follow the steps between the slices, so
        # that some of their normals are quite different
        if source == "shape model":
            np.testing.assert_array_equal(np.sort(found), expected)
        else:
            assert np.isin(expected, found).mean() > 0.4


@tools("GenerateLobeSurfaceModels", "FitLobeSurfaceModelsToParticleData")
def test_generate_and_fit_lobe_surface_models(chest, tmp_path):
    # The training cases are the phantom, moved up and down
    resources = tmp_path / "resources"
    resources.mkdir()
    for i, offset in enumerate((-6, -1, 2, 5)):
        rows = ["Region,Type,X point,Y point,Z point"]
        for side, fissure in (("left", "oblique"), ("right", "oblique"),
                              ("right", "horizontal")):
            for x, y, z in fissure_points(side, fissure, 5)[0]:
                rows.append("%sLUNG,%sFISSURE,%g,%g,%g" % (
                    side.upper(), fissure.upper(), x, y, z + offset))
        (resources / ("%d_regionAndTypePoints.csv" % i)).write_text(
            "\n".join(rows) + "\n")
        sitk.WriteTransform(sitk.AffineTransform(3), resources / (
            "%d_TO_10002K_INSP_STD_BWH_COPD_transform.tfm" % i))
    models = {side: tmp_path / (side + ".csv") for side in CENTER}
    run("GenerateLobeSurfaceModels", "--ilm", chest.labels_file, "--irlm",
        chest.labels_file, "--dir", str(resources) + "/", "--orsm",
        models["right"], "--olsm", models["left"], "--ot",
        tmp_path / "out.tfm", "-n", 20, "-d", 1)
    transform = sitk.ReadTransform(tmp_path / "out.tfm")
    np.testing.assert_allclose(transform.TransformPoint((3.0, 4.0, 70.0)),
                               (3, 4, 70), atol=0.5)
    arguments = []
    for side, model in models.items():
        points, normals = fissure_points(side, "oblique")
        points[:, 2] += 4
        write_particles(tmp_path / (side + ".vtk"), points, hevec2=normals)
        arguments += ["--i%sfp" % side[0], tmp_path / (side + ".vtk"),
                      "--i%ssm" % side[0], model,
                      "--o%ssm" % side[0], tmp_path / (side + "_fit.csv")]
    run("FitLobeSurfaceModelsToParticleData", *arguments, "--reg", 0.01,
        "-n", 60)
    for side, model in models.items():
        x, y, heights = read_shape_model(model)
        n = x.size if side == "left" else x.size // 2
        expected = fissure_height(x[:n], y[:n])[0]
        # The training cases have an average offset of zero
        np.testing.assert_allclose(heights[:n], expected, atol=1)
        x, y, heights = read_shape_model(tmp_path / (side + "_fit.csv"))
        np.testing.assert_allclose(heights[:n], expected + 4, atol=1.5)


def read_shape_model(path):
    """Position and height of the points of the surface of a shape model."""
    rows = [np.array([float(v) for v in line.split(",") if v.strip()])
            for line in path.read_text().splitlines()]
    modes, count = int(rows[2][0]), int(rows[3][0])
    heights = rows[4].copy()
    for i in range(modes):
        value, weight = rows[5 + i]
        heights += weight * np.sqrt(value) * rows[5 + modes + i]
    x, y = np.array(rows[5 + 2 * modes:][:count])[:, :2].T
    return x, y, heights


@tools("EvaluateLungLobeSegmentationResults")
def test_evaluate_lung_lobe_segmentation_results(chest, tmp_path):
    offset = 3.0
    changed = chest.labels.array.copy()
    changed[..., :-1] = np.where(
        (changed[..., :-1] > 0) & (changed[..., 1:] > 0),
        changed[..., 1:], changed[..., :-1])
    chest.labels.with_array(changed).write(tmp_path / "auto.nrrd")
    rows, arguments = ["Region,Type,X point,Y point,Z point"], []
    for side, fissure in (("left", "oblique"), ("right", "oblique"),
                          ("right", "horizontal")):
        points = fissure_points(side, fissure, 7)[0]
        rows += ["%sLung,%sFissure,%g,%g,%g" % (
            side.title(), fissure.title(), *point) for point in points]
        name = side[0] + fissure[0]
        arguments += ["--%sGT" % name, write_particles(
            tmp_path / (name + "_true.vtk"), points)]
        arguments += ["--" + name, write_particles(
            tmp_path / (name + ".vtk"), points - [0, 0, offset])]
    (tmp_path / "points.csv").write_text("\n".join(rows) + "\n")
    printed = run("EvaluateLungLobeSegmentationResults", "--gtLabelMap",
                  chest.labels_file, "--autoLabelMap", tmp_path / "auto.nrrd",
                  "-i", tmp_path / "points.csv", *arguments)
    scores = dict(re.findall(r"(\w+) Dice:\s+(\S+)", printed))
    for short, name in (("RUL", "RightSuperiorLobe"), ("LLL", "LeftInferiorLobe"),
                        ("RML", "RightMiddleLobe"), ("LUL", "LeftSuperiorLobe"),
                        ("RLL", "RightInferiorLobe")):
        value = ChestConventions.GetChestRegionValueFromName(name)
        first, second = chest.labels.array == value, changed == value
        expected = 2 * (first & second).sum() / (first.sum() + second.sum())
        assert float(scores[short]) == pytest.approx(expected, rel=1e-4)
    # The distances are perpendicular to the surfaces
    for name, slope in (("LO", (0.03, 0.5)), ("RO", (0.03, 0.5)),
                        ("RH", (0, 0.1))):
        expected = offset / np.sqrt(1 + np.square(slope).sum())
        for kind in ("Full Surface", "Points"):
            text = printed.split("%s %s Distances:" % (name, kind))[1]
            mean, std, largest, rms = (
                float(v) for v in re.findall(r":\t(\S+)", text)[:4])
            if name != "RH":
                assert mean == pytest.approx(expected, rel=0.05), (name, kind)
                assert std < 0.3
            assert mean <= largest and mean <= rms * 1.0001


@pytest.fixture(scope="module")
def fissure_ct(chest, tmp_path_factory):
    """Chest with bright fissures, and particles of a vessel."""
    folder = tmp_path_factory.mktemp("fissures")
    x, y, z = np.meshgrid(*(o + s * np.arange(n) for o, s, n in zip(
        ORIGIN, SPACING, chest.ct.array.shape)), indexing="ij")
    oblique = fissure_height(x, y)[0]
    ct = np.where(chest.labels.array > 0, -900, 40) + \
        170 * np.exp(-(z - oblique) ** 2 / 8) * (chest.labels.array > 0)
    chest.ct.with_array(ct.astype(np.int16)).write(folder / "ct.nrrd")
    vessel = np.stack([np.full(40, 28.5), np.full(40, 0.5),
                       np.linspace(85, 115, 40)], axis=1)
    write_particles(folder / "vessel.vtk", vessel,
                    scale=np.full(40, 1.5), val=np.full(40, 100),
                    h0=np.full(40, -1), h1=np.full(40, -1),
                    h2=np.full(40, 0.1),
                    **{"hevec%d" % i: np.tile(np.eye(3)[2 - i], (40, 1))
                       for i in range(3)})
    return folder


@tools("ComputeFissureFeatureVectors")
def test_compute_fissure_feature_vectors(chest, fissure_ct, tmp_path):
    points, normals = fissure_points("left", "oblique", 7, 0.5)
    points = np.append(points, [[500, 500, 500]], axis=0)  # Out of the CT
    write_particles(tmp_path / "points.vtk", points)
    run("ComputeFissureFeatureVectors", "--ct", fissure_ct / "ct.nrrd",
        "--lm", chest.labels_file, "--vp", fissure_ct / "vessel.vtk",
        "--points", tmp_path / "points.vtk", "--lsm",
        write_shape_model(tmp_path / "model.csv", "left"),
        "--outt", tmp_path / "true.csv", "--outf", tmp_path / "false.csv")
    features = np.genfromtxt(tmp_path / "true.csv", delimiter=",", names=True)
    assert 40 <= features.size <= 49
    ct = api.Volume.read(fissure_ct / "ct.nrrd").array
    index = np.floor((points[:-1] - ORIGIN) / SPACING + 0.5).astype(int)
    # The points where the smallest eigenvalue is positive are left out
    assert np.isin(features["intensity"], ct[tuple(index.T)]).all()
    assert features["distanceToLobeSurface"].max() < 2
    assert np.median(features["angleWithLobeSurfaceNormal"]) < 10
    assert (features["eigenValue0"] < 0).all()
    assert np.median(features["pMeasure"]) > 0.7
    names = features.dtype.names
    others = np.genfromtxt(tmp_path / "false.csv", delimiter=",", names=True)
    assert others.dtype.names == names


@tools("EnhanceFissuresInImage")
@pytest.mark.parametrize("side", ["left", "right"])
def test_enhance_fissures_in_image(chest, fissure_ct, tmp_path, side):
    model = write_shape_model(tmp_path / "model.csv", side)
    run("EnhanceFissuresInImage", "--ct", fissure_ct / "ct.nrrd", "--lm",
        chest.labels_file, "--out", tmp_path / "out.nrrd",
        "--%ssm" % side[0], model)
    result = api.Volume.read(tmp_path / "out.nrrd")
    ct = api.Volume.read(fissure_ct / "ct.nrrd").array
    labels = chest.labels.array
    x, y, z = np.meshgrid(*(o + s * np.arange(n) for o, s, n in zip(
        ORIGIN, SPACING, labels.shape)), indexing="ij")
    this_lung = (labels > 0) & ((x < 0) == (side == "right"))
    assert result.spacing == pytest.approx(SPACING)
    assert (result.array[~this_lung] == -1000).all()
    assert (result.array <= np.maximum(ct, -1000)).all()
    distance = np.abs(z - fissure_height(x, y)[0])
    in_fissure = this_lung & (distance < 1) & (ct < -650)
    assert np.median(result.array[in_fissure]) > -850
    assert np.median(result.array[this_lung & (distance > 15)]) == -1000
