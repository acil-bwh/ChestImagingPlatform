"""
Print the packages that pyproject.toml lists, one per line:

    python list_requirements.py pyproject.toml ml,viz

TensorFlow is replaced by its version without GPU support where there is one, because the image has no CUDA libraries.
"""
import re
import sys
import tomllib


def without_gpu(requirement):
    """ Get the requirements to install instead of the given one """
    match = re.fullmatch(r"tensorflow\s*([<>=!~].*)?", requirement)
    if not match:
        return [requirement]
    version = match.group(1) or ""
    return [f"tensorflow-cpu{version}; platform_machine == 'x86_64'",
            f"tensorflow{version}; platform_machine != 'x86_64'"]


def list_requirements(pyproject, extras):
    """ Get the dependencies of the project and of the given extras """
    with open(pyproject, "rb") as f:
        project = tomllib.load(f)["project"]
    requirements = list(project["dependencies"])
    for extra in extras:
        if extra not in project["optional-dependencies"]:
            sys.exit("pyproject.toml has no extra '%s'. It has: %s" %
                     (extra, ", ".join(project["optional-dependencies"])))
        requirements += project["optional-dependencies"][extra]
    return sorted({r for requirement in requirements for r in without_gpu(requirement)})


if __name__ == "__main__":
    print("\n".join(list_requirements(sys.argv[1], [e.strip() for e in sys.argv[2].split(",") if e.strip()])))
