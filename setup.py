"""
Build steps that pyproject.toml can't describe:
  * The Resources folder, which the C++ build uses too, is installed as cip_python/resources
  * The wrapper of GraphCutsOptimization (cip_python.utils.pygco) is compiled only if CIP_BUILD_PYGCO=1
"""
import os

from setuptools import Extension, find_packages, setup

RESOURCES = "Resources"


def resource_packages():
    """ Map every folder with resource files to the package where it will be installed """
    packages = {}
    for folder, subfolders, files in os.walk(RESOURCES):
        subfolders.sort()
        if files:
            package = folder.replace(RESOURCES, "cip_python/resources", 1).replace(os.sep, "/").replace("/", ".")
            packages[package] = folder
    return packages


options = {}
if os.environ.get("CIP_BUILD_PYGCO", "0") not in ("", "0"):
    # Function, because NumPy and Cython are installed after this script runs for the first time
    def pygco_extension():
        import numpy

        gco_folder = "Utilities/GraphCutsOptimization"
        return Extension(
            "cip_python.utils.pygco",
            ["cip_python/utils/gco_python/gco_python.pyx"] + [
                f"{gco_folder}/{name}.cpp" for name in ("GCoptimization", "graph", "LinkedBlockList", "maxflow")],
            include_dirs=[gco_folder, numpy.get_include()],
            language="c++",
        )

    options["setup_requires"] = ["Cython>=3", "numpy>=2"]
    try:
        options["ext_modules"] = [pygco_extension()]
    except ImportError:
        pass

resources = resource_packages()
setup(
    packages=find_packages(include=["cip_python", "cip_python.*"], exclude=["*.tests", "*.tests.*"]) + list(resources),
    package_dir=resources,
    package_data={package: ["*"] for package in resources},
    **options,
)
