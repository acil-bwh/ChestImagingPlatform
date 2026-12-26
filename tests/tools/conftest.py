"""Synthetic chest used to test the command line tools."""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from cip_python import api
from cip_python.utils.tool_runner import find_tool

SPACING = (2.0, 2.5, 3.0)
ORIGIN = (-60.0, -50.0, 20.0)


def run(name, *arguments, code=0):
    """Run a tool, check its exit code and get what it prints."""
    result = subprocess.run([find_tool(name), *map(str, arguments)],
                            capture_output=True, text=True, timeout=300)
    output = result.stdout + result.stderr
    assert result.returncode == code, output[-3000:]
    if code == 0:  # Some tools print these errors and go on
        assert "xception caught" not in output, output[-3000:]
    return result.stdout


def fissure_height(x, y):
    """Height in mm of the oblique and horizontal fissures."""
    oblique = 74 - 0.5 * y + 0.03 * x
    return oblique, np.maximum(oblique, 88 - 0.1 * y) + 0.5


def create_labels(size=(60, 40, 40)):
    x, y, z = (origin + step * np.arange(n) for origin, step, n in
               zip(ORIGIN, SPACING, size))
    x, y, z = np.ix_(x, y, z)
    oblique, horizontal = fissure_height(x, y)
    labels = np.zeros(size, np.uint16)
    # The patient's right is on the side of the lowest x
    for center, names in ((-28, ("RightInferiorLobe", "RightMiddleLobe",
                                 "RightSuperiorLobe")),
                          (28, ("LeftInferiorLobe", "LeftSuperiorLobe",
                                "LeftSuperiorLobe"))):
        lung = ((x - center) / 22) ** 2 + (y / 40) ** 2 + \
            ((z - 78) / 50) ** 2 < 1
        for name, inside in zip(names, (
                z < oblique, (z >= oblique) & (z < horizontal),
                z >= horizontal)):
            labels[lung & inside] = api.label_from(name, "UndefinedType")
    return api.Volume(labels, SPACING, ORIGIN)


@pytest.fixture(scope="session")
def chest(tmp_path_factory):
    """Label map with lobes and its CT, as `Volume` and as files."""
    folder = tmp_path_factory.mktemp("chest")
    labels = create_labels()
    noise = np.random.default_rng(0).normal(0, 20, labels.shape)
    ct = np.where(labels.array > 0, -860, 40) + noise
    ct = labels.with_array(ct.round().astype(np.int16))
    result = SimpleNamespace(labels=labels, ct=ct, folder=folder,
                             labels_file=folder / "labels.nrrd",
                             ct_file=folder / "ct.nrrd")
    labels.write(result.labels_file)
    ct.write(result.ct_file)
    return result
