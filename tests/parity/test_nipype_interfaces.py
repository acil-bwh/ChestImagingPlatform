"""The nipype interfaces are up to date with the XML of the tools."""
import subprocess
import xml.etree.ElementTree as ElementTree

import pytest

from cip_python.utils.tool_runner import ToolError, find_tool

pytest.importorskip("nipype")


def test_the_interfaces_have_the_options_of_the_tools():
    from nipype.interfaces.base import SEMLikeCommandLine

    from cip_python.nipype.interfaces.cip import cip

    interfaces = [value for value in vars(cip).values()
                  if isinstance(value, type) and
                  issubclass(value, SEMLikeCommandLine) and
                  value is not SEMLikeCommandLine]
    checked = 0
    for interface in interfaces:
        try:
            tool = find_tool(interface.__name__)
        except ToolError:
            continue
        text = subprocess.run([tool, "--xml"], capture_output=True,
                              check=True, text=True).stdout
        flags = set()
        for parameter in ElementTree.fromstring(text).iter():
            for tag, dashes in (("longflag", "--"), ("flag", "-")):
                flag = parameter.findtext(tag)
                if flag:
                    flags.add(dashes + flag.strip(" -"))
                    break
        arguments = {trait.argstr.split()[0] for trait in
                     interface.input_spec().traits(
                         argstr=lambda value: value is not None).values()}
        assert flags <= arguments, interface.__name__
        checked += 1
    if not checked:
        pytest.skip("The C++ tools are not installed")
