"""Run the command line tools of CIP, Teem, ITKTools and ANTs.

    run_tool("unu 2op gt {lm} 0.5 | unu convert -t short -o {out}",
             lm="partial lung.nrrd", out="mask.nrrd")

The command is split into arguments before the values are inserted, and it is
not executed by a shell. File names can therefore contain spaces and other
special characters, and must not be quoted.
"""
import os
import re
import shlex
import shutil
import subprocess

# Environment variables with folders that can contain the tools. They are
# searched before the folders in PATH.
TOOL_FOLDER_VARIABLES = ("CIP_PATH", "TEEM_PATH", "ITKTOOLS_PATH", "ANTS_PATH")


class ToolError(RuntimeError):
    """A command line tool was not found or it failed."""


def find_tool(name):
    """Get the full path of a command line tool.

    Parameters
    ----------
    name : str
        Name of the tool, such as "CropLung" or "unu"

    Returns
    -------
    path : str
        Full path of the tool
    """
    folders = [os.path.expanduser(os.environ[variable])
               for variable in TOOL_FOLDER_VARIABLES
               if os.environ.get(variable)]
    folders.append(os.environ.get("PATH", os.defpath))
    path = shutil.which(name, path=os.pathsep.join(folders))
    if path is None:
        raise ToolError(
            "The tool '%s' was not found. Add its folder to PATH or to one of "
            "these environment variables: %s" %
            (name, ", ".join(TOOL_FOLDER_VARIABLES)))
    return path


def build_command(command, **values):
    """Split a command into its arguments and insert the values.

    Parameters
    ----------
    command : str
        Command with the values between braces. `{name}` is replaced by one
        value and accepts the format specifications of `str.format`, such as
        `{sigma:f}`. `{*name}` is replaced by several arguments, given either
        as a list or as a string of options that is split like in a shell.

    values : optional
        Values to insert in the command

    Returns
    -------
    commands : list of lists of str
        Arguments of each one of the commands that are joined with pipes
    """
    commands = [[]]
    for token in shlex.split(command):
        several = re.fullmatch(r"\{\*(\w+)\}", token)
        if token == "|":
            commands.append([])
        elif several:
            value = values[several.group(1)]
            if isinstance(value, str):
                value = shlex.split(value)
            commands[-1].extend(str(v) for v in value)
        else:
            commands[-1].append(token.format(**values))
    return commands


def run_tool(command, echo=False, cwd=None, **values):
    """Run a command, or several commands joined with pipes.

    Parameters
    ----------
    command : str
        Command to run. See `build_command`.

    echo : bool, optional
        Print the command before running it

    cwd : str, optional
        Folder in which to run the command

    values : optional
        Values to insert in the command

    Raises
    ------
    ToolError
        If a tool is not found or if it finishes with an error
    """
    commands = build_command(command, **values)
    if echo:
        print(" | ".join(shlex.join(args) for args in commands), flush=True)

    # Look for all the tools before starting any of them
    paths = [find_tool(args[0]) for args in commands]

    processes = []
    previous_output = subprocess.DEVNULL
    try:
        for i, args in enumerate(commands):
            is_last = i == len(commands) - 1
            process = subprocess.Popen(
                [paths[i]] + args[1:], stdin=previous_output, cwd=cwd,
                stdout=None if is_last else subprocess.PIPE)
            if processes:
                # The first tool has to notice if the second one stops
                processes[-1].stdout.close()
            processes.append(process)
            previous_output = process.stdout
    finally:
        return_codes = [process.wait() for process in processes]

    # When a tool stops too early, the tools before it can fail as well. The
    # last failure is the one that explains the problem.
    for args, code in reversed(list(zip(commands, return_codes))):
        if code != 0:
            raise ToolError("The tool '%s' finished with the exit code %d. "
                            "Command: %s" % (args[0], code, shlex.join(args)))
