"""Checks for all the command line tools."""
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

from cip_python.utils.tool_runner import find_tool

from .conftest import run

FOLDER = Path(__file__).parents[2] / "CommandLineTools"
NAMES = sorted(path.stem for path in FOLDER.glob("*/*.xml")
               if path.stem == path.parent.name)


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.requires_tools(name))
    for name in NAMES])
def test_options(name):
    """The tool starts, and its options match the ones in the source."""
    description = subprocess.run([find_tool(name), "--xml"], check=True,
                                 capture_output=True, text=True).stdout
    names = [element.text.strip()
             for element in ElementTree.fromstring(description).iter("name")]
    source = ElementTree.parse(FOLDER / name / (name + ".xml"))
    assert names == [element.text.strip() for element in source.iter("name")]
    # It stops here when two options have the same flag
    subprocess.run([find_tool(name), "--help"], check=True,
                   capture_output=True)


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.requires_tools(name)) for name in (
        "GenerateStatisticsForAirwayGenerationLabeling",
        "RemoveChestTypeFromLabelMapUsingParticles")])
def test_tools_not_implemented(name):
    """These tools have no code yet, and they have to say so."""
    options = ["-t", 1] if name.startswith("Remove") else []
    run(name, *options, code=2)
