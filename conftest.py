import os

import pytest

from cip_python.utils.tool_runner import (
    TOOL_FOLDER_VARIABLES, ToolError, find_tool)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_tools(*names): skip the test when these command "
        "line tools are not installed")

    # The Nipype interfaces look for the tools only in PATH
    folders = [os.path.expanduser(os.environ[variable])
               for variable in TOOL_FOLDER_VARIABLES
               if os.environ.get(variable)]
    os.environ["PATH"] = os.pathsep.join(
        folders + [os.environ.get("PATH", os.defpath)])


def pytest_runtest_setup(item):
    for marker in item.iter_markers("requires_tools"):
        for name in marker.args:
            try:
                find_tool(name)
            except ToolError as error:
                pytest.skip(str(error))
