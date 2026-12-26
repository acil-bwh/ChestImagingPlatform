import pytest

from cip_python.utils.tool_runner import ToolError, find_tool


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_tools(*names): skip the test when these command "
        "line tools are not installed")


def pytest_runtest_setup(item):
    for marker in item.iter_markers("requires_tools"):
        for name in marker.args:
            try:
                find_tool(name)
            except ToolError as error:
                pytest.skip(str(error))
