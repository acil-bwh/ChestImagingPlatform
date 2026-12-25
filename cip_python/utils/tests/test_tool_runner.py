import os
import stat
import sys

import pytest

from cip_python.utils.tool_runner import ToolError, build_command, find_tool, \
    run_tool


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """Create two small tools in a folder that only CIP_PATH points to"""
    if os.name == "nt":
        pytest.skip("The tools of this test are scripts")
    folder = tmp_path / "tool folder"
    folder.mkdir()
    sources = {
        "write_args": "import sys; print('\\n'.join(sys.argv[1:]))",
        "save": "import sys; open(sys.argv[1], 'w').write(sys.stdin.read())",
        "fail": "import sys; sys.exit(3)",
    }
    for name, source in sources.items():
        path = folder / name
        path.write_text('#!/bin/sh\nexec "%s" -c "%s" "$@"\n' %
                        (sys.executable, source.replace("\\", "\\\\")))
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CIP_PATH", str(folder))
    return folder


def test_build_command():
    commands = build_command(
        "unu resample -i {im} -k dgauss:{sigma:f},3 {*options} | "
        "unu join -i {*files} -o '{im}.out'", im="a b.nrrd", sigma=1,
        options="-t float -c 'x y'", files=["1 2", 3])
    assert commands == [
        ["unu", "resample", "-i", "a b.nrrd", "-k", "dgauss:1.000000,3", "-t",
         "float", "-c", "x y"],
        ["unu", "join", "-i", "1 2", "3", "-o", "a b.nrrd.out"]]


def test_find_tool(tools):
    assert find_tool("save") == str(tools / "save")
    with pytest.raises(ToolError, match="CIP_PATH"):
        find_tool("a_tool_that_does_not_exist")


def test_run_tool(tools, tmp_path):
    out = tmp_path / "out file; $HOME.txt"
    run_tool("write_args {a} {*b} | save {out}", a="$HOME | x", b=[1, 2.5],
             out=out)
    assert out.read_text() == "$HOME | x\n1\n2.5\n"


def test_run_tool_reports_failures(tools, tmp_path):
    with pytest.raises(ToolError, match="'fail' finished with the exit code 3"):
        run_tool("fail")
    # The failure of any tool in a pipe is reported
    with pytest.raises(ToolError, match="'fail'"):
        run_tool("fail | save {out}", out=tmp_path / "out")
