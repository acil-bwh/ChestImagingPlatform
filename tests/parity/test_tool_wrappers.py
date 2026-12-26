"""The functions that run C++ tools give them the right options."""
import inspect
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pytest

from cip_python import api
from cip_python.api import cpp_tools
from cip_python.utils.tool_runner import ToolError, find_tool, run_tool

DATA = Path(__file__).parents[2] / "Testing" / "Data" / "Input"
CT = DATA / "ct-64.nrrd"
SEED = (0.36, 188.01, -84.35)

# Function, tool and arguments without a default value
WRAPPERS = [
    (api.generate_partial_lung_label_map, "GeneratePartialLungLabelMap",
     {"ct": "ct"}),
    (api.segment_lung_airways, "SegmentLungAirways",
     {"ct": "ct", "seed": SEED}),
    (api.segment_lung_lobes, "SegmentLungLobes", {"label_map": "lm"}),
    (api.fit_lobe_surface_models_to_particle_data,
     "FitLobeSurfaceModelsToParticleData",
     {"left_model": "model", "left_output": "output"}),
    (api.compute_airway_wall_from_images, "ComputeAirwayWallFromImages",
     {"image": "ct"}),
    (api.compute_airway_wall_from_particles, "ComputeAirwayWallFromParticles",
     {"particles": "particles", "ct": "ct", "output": "output"}),
    (api.register_ct, "RegisterCT", {"fixed": "ct", "moving": "ct"}),
]
NAMES = [name for _, name, _ in WRAPPERS]


class Stop(Exception):
    pass


def parameters_of(name):
    """Default value of each option, read from the XML of the tool."""
    text = subprocess.run([find_tool(name), "--xml"], capture_output=True,
                          check=True, text=True).stdout
    options = {}
    for parameter in ElementTree.fromstring(text).iter():
        for tag, dashes in (("flag", "-"), ("longflag", "--")):
            flag = parameter.findtext(tag)
            if flag:
                options[dashes + flag.strip().lstrip("-")] = (
                    parameter.tag, parameter.findtext("default"))
    return options


def arguments_of(function, monkeypatch, **values):
    """Arguments that a function gives to its tool, without running it."""
    received = []

    def fake(command, arguments):
        received.extend(arguments)
        raise Stop

    monkeypatch.setattr(cpp_tools, "run_tool", fake)
    with pytest.raises(Stop):
        function(**values)
    return received


@pytest.mark.parametrize("function, name, required", [
    pytest.param(*wrapper, id=wrapper[1],
                 marks=pytest.mark.requires_tools(wrapper[1]))
    for wrapper in WRAPPERS])
def test_defaults_are_those_of_the_tool(function, name, required,
                                        monkeypatch):
    options = parameters_of(name)
    arguments = arguments_of(function, monkeypatch, **required)
    checked = 0
    while arguments:
        flag = arguments.pop(0)
        assert flag in options
        kind, default = options[flag]
        # A default value never activates a flag
        assert kind != "boolean"
        value = arguments.pop(0)
        if kind in ("integer", "float", "double"):
            assert float(value) == pytest.approx(float(default)), flag
            checked += 1
        elif kind == "string-enumeration":
            assert value == default, flag
            checked += 1
    assert checked or name == "RegisterCT"


@pytest.mark.parametrize("function, name, required", [
    pytest.param(*wrapper, id=wrapper[1],
                 marks=pytest.mark.requires_tools(wrapper[1]))
    for wrapper in WRAPPERS])
def test_every_option_exists_in_the_tool(function, name, required,
                                         monkeypatch):
    values = dict(required)
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name in required:
            continue
        if parameter.name.endswith("_points") and \
                parameter.name != "region_type_points":
            values[parameter.name] = [(1, 2, 3)]
        elif parameter.default is False:
            values[parameter.name] = True
        elif parameter.default is None:
            values[parameter.name] = "file"
        else:
            values[parameter.name] = parameter.default
    options = parameters_of(name)
    arguments = arguments_of(function, monkeypatch, **values)
    used = []
    while arguments:
        flag = arguments.pop(0)
        assert flag in options
        used.append(flag)
        if options[flag][0] != "boolean":
            arguments.pop(0)
    assert len(used) == len(set(used))


@pytest.mark.requires_tools("GeneratePartialLungLabelMap")
def test_partial_lung_label_map(tmp_path):
    values = [-1200, -1100, 100, 200]
    run_tool("GeneratePartialLungLabelMap --ict {ct} --olm {o} "
             "--lcv {v[0]} --lrv {v[1]} --ucv {v[2]} --urv {v[3]}",
             ct=CT, o=tmp_path / "o.nrrd", v=values)
    result = api.generate_partial_lung_label_map(
        api.Volume.read(CT), lower_clip_value=values[0],
        lower_replacement_value=values[1], upper_clip_value=values[2],
        upper_replacement_value=values[3])
    expected = api.Volume.read(tmp_path / "o.nrrd")
    np.testing.assert_array_equal(result.array, expected.array)
    assert result.origin == expected.origin
    assert result.array.any()


@pytest.mark.requires_tools("SegmentLungAirways")
def test_airways():
    result = api.segment_lung_airways(DATA / "crop_ct.nrrd", SEED)
    assert set(np.unique(result.array)) == {0, api.parse_type("Airway")}


@pytest.mark.requires_tools("FitLobeSurfaceModelsToParticleData",
                            "SegmentLungLobes")
def test_lobes_from_shape_models(tmp_path):
    options = {}
    for side in ("left", "right"):
        options[side + "_model"] = \
            DATA / ("Case000_%sLungLobesShapeModel.csv" % side)
        options[side + "_output"] = tmp_path / (side + ".csv")
        options[side + "_vessel_particles"] = DATA / "vessel_particles.vtk"
    api.fit_lobe_surface_models_to_particle_data(**options,
                                                 number_of_iterations=2)
    lungs = DATA / "crop_ct_partialLungLabelMap.nrrd"
    lobes = api.segment_lung_lobes(
        lungs, left_shape_model=options["left_output"],
        right_shape_model=options["right_output"]).array
    # Every voxel of the lungs is in a lobe of the same side
    lungs = api.Volume.read(lungs).array
    for side in ("LeftLung", "RightLung"):
        table = api.regions_within(side)
        np.testing.assert_array_equal(table[api.region_of(lobes)],
                                      table[api.region_of(lungs)])


@pytest.mark.requires_tools("ComputeAirwayWallFromImages")
def test_airway_wall_from_images():
    table = api.compute_airway_wall_from_images(DATA / "airway_slices.nrrd",
                                                method="ZC")
    depth = api.Volume.read(DATA / "airway_slices.nrrd").shape[2]
    assert len(table) == depth
    assert table.notna().any(axis=None)


@pytest.mark.requires_tools("ComputeAirwayWallFromParticles")
def test_airway_phenotypes_from_particles(tmp_path):
    api.compute_airway_wall_from_particles(
        DATA / "airway_particles.vtk", DATA / "airwaygauss.nrrd",
        tmp_path / "measured.vtk", number_of_rays=10, method="ZC",
        wall_threshold=250)
    assert "airwaymetrics-ZC-ellipse" in \
        (tmp_path / "measured.vtk").read_bytes().decode("latin1")


@pytest.mark.requires_tools("RegisterCT")
def test_registration():
    moving = DATA / "ct-64-transformed.nrrd"
    result = api.register_ct(CT, moving)
    aligned = api.resample_ct(moving, CT, result.transform)
    np.testing.assert_allclose(aligned.array, result.resampled_ct.array,
                               atol=1)
    inner = (slice(10, -10),) * 3
    fixed = api.Volume.read(CT).array[inner].astype(float)
    before = api.resample_ct(moving, CT).array[inner]
    assert np.abs(aligned.array[inner] - fixed).mean() < \
        0.1 * np.abs(before - fixed).mean()


@pytest.mark.requires_tools("SegmentLungAirways")
def test_a_tool_that_fails_is_an_error(tmp_path):
    with pytest.raises(ToolError):
        api.segment_lung_airways(tmp_path / "missing.nrrd", SEED)
