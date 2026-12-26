ChestImagingPlatform
====================

The Chest Imaging Platform (CIP) is an open-source package for image-based analysis and phenotyping of chest CT. The toolbox is developed and maintained by the Applied Chest Imaging Laboratory [ACIL](https://acil.med.harvard.edu) at Brigham and Women's Hospital, Harvard Medical School.

CIP is written in both C++ and python and provides both core classes as well as com- mand line tools that form the basis of the computational components. The library design is such that allows for extensibility so other groups and developers can contribute to the project

References
===============

1.	San José Estépar R, Ross JC, Harmouche R, Onieva J, Diaz AA, Washko GR. Chest Imaging Platform: An Open-Source Library and Workstation for Quantitative Chest Imaging. American Thoracic Society International Conference Abstracts American Thoracic Society; 2015. pp. A4975–A4975.doi:10.1164/ajrccm-conference.2015.191.1_MeetingAbstracts.A4975.

2.	Onieva J, Ross J, Harmouche R, Yarmarkovich A, Lee J, Diaz A, Washko GR, San José Estépar R. Chest Imaging Platform: an open-source library and workstation for quantitative chest imaging. Int J Comput Assist Radiol Surg 2016;11 Suppl 1:S40–S41.


Building Instructions
============
### Linux (Ubuntu 24.04), with installed packages

    sudo apt-get install cmake git ninja-build g++ python3 libinsighttoolkit5-dev libfftw3-dev libvtk9-dev libxml2-dev qtbase5-dev
    cmake --preset linux-release
    cmake --build --preset linux-release
    ctest --preset linux-release -LE python

The tools are written to `build/linux-release/bin`. Teem and SlicerExecutionModel are downloaded and built
during the first configuration. To use your own builds, set `Teem_DIR` and `SlicerExecutionModel_DIR`.

All generated files are written to the build folder.

### macOS (Apple Silicon), with conda-forge packages

Install the Xcode command line tools (`xcode-select --install`) and [Miniforge](https://conda-forge.org/download/). Then:

    conda env create -f environment-build.yml
    conda activate cip-build
    cmake --preset macos-release
    cmake --build --preset macos-release
    ctest --preset macos-release -LE python

The tools are written to `build/macos-release/bin`. They use the libraries of the `cip-build` environment, so keep
it installed. On Linux, the `conda-release` preset does the same with these packages.

### Superbuild

If you can't use installed packages, the superbuild downloads and builds ITK and VTK before CIP. It takes much longer
and needs about 10 GB of disk. On Ubuntu it needs these packages:

    sudo apt-get install cmake git ninja-build g++ python3 libxml2-dev zlib1g-dev libgl-dev libx11-dev libxcursor-dev

Then, on Linux or macOS:

    cmake -S . -B build/super -G Ninja -DCIP_SUPERBUILD=ON
    cmake --build build/super

The tools are written to `build/super/CIP-build/bin`. Set `ITK_DIR` or `VTK_DIR` to use your own build of either one.

### Python package

`cip_python` needs Python 3.12 or later and doesn't need the C++ build. In a virtual environment:

    python3 -m venv .venv-dev
    source .venv-dev/bin/activate
    pip install -e '.[dev,dicom,ml,viz]'

Without extras, only the packages that most modules use are installed. These extras add the rest:

| Extra | For |
| --- | --- |
| `dicom` | Reading, sorting, converting and anonymizing DICOM files |
| `ml` | Classifiers, clustering, superpixels and skeletons |
| `viz` | Quality control images and plots |
| `itk` | Strain maps and ITK image conversion |
| `nipype` | nipype interfaces and workflows |
| `dcnn` | Deep learning tools. TensorFlow has no packages for Macs with Intel processors |
| `dev` | Tests, lint and package build |

`segmentation/segment_chest_with_atlas.py` also needs the GraphCutsOptimization wrapper, which is compiled only on
request. Its license allows research use only:

    CIP_BUILD_PYGCO=1 pip install -e .

The modules that run command line tools look for them in the folders in these environment variables, and then in
`PATH`. They stop with an error if a tool is missing or fails.

| Variable | Tools | Example |
| --- | --- | --- |
| `CIP_PATH` | CIP | `build/linux-release/bin` |
| `TEEM_PATH` | Teem: `unu`, `puller`, `gprobe` | `build/linux-release/_deps/Teem-build/bin` |
| `ITKTOOLS_PATH` | ITKTools | |
| `ANTS_PATH` | ANTs | |

### Python interface

`cip_python.api` has typed functions for the most common steps. They accept file names, SimpleITK images or `Volume`
objects, whose arrays are indexed as `array[x, y, z]`:

    from cip_python import api

    label_map = api.generate_partial_lung_label_map("ct.nrrd")
    cropped = api.crop_lung("ct.nrrd", label_map, ["LeftLung"], padding=(5, 5, 5))
    cropped.ct.write("left_lung.nrrd")
    table = api.compute_parenchyma_phenotypes("ct.nrrd", label_map, "case1", ["WholeLung"], names=["LAA950"])

| Functions | Need the C++ tools |
| --- | --- |
| `crop_lung`, `extract_chest_label_map`, `merge_chest_label_maps`, `remap_label_map`, `split_left_lung_right_lung` | No |
| `resample_ct`, `resample_label_map`, `compute_distance_map`, `compute_intensity_statistics` | No |
| `compute_..._phenotypes`: `parenchyma`, `body_composition`, `biomechanical`, `fractal_dimension`, `fissure`, `vasculature`, `airway`, `total_segmentator` | No |
| `generate_partial_lung_label_map`, `segment_lung_airways`, `segment_lung_lobes`, `fit_lobe_surface_models_to_particle_data`, `compute_airway_wall_from_images`, `compute_airway_wall_from_particles`, `register_ct` | Yes |

The regions include their parts: `LeftLung` selects the left lobes too, as in the C++ tools. The tests in `tests/parity`
compare these functions with the tools. `python -m cip_python.api.crop_lung` has the same options as `CropLung`.

To check the code and run the tests:

    ruff check cip_python Scripts tests benchmarks
    pytest

The tests that need a tool or an extra that is not installed are skipped. To measure the time and the memory of the
slowest steps, see `benchmarks/README.md`.

Information for Users
==========================

We are happy to receive questions, comments, bug reports, etc. Please post any questions to _chestimagingplatform-users@googlegroups.com_

Information for Developers
==========================

Commit Codes
------------
The following codes should prepend comments to commits

* ENH: Source code enhancment
* DEB: A bug fix
* COMP: A change needed to get the source to compile/link
* STYLE: Style change
* ADD: Addition of a new file or directory to the repository

Coding Conventions
------------------

For C++ code, we follow [ITK Coding Style Guide] [1]. For python code, we follow the [PEP 8 - Style Guide for Python Code] [2]. Highlights and additional ChestImagingPlatform-specifc guidelines for C++ code are as follows

* Avoid white space immediately inside brackets, braces and parentheses
* Avoid white space immediately before a comma, semicolon, or colon
* Don't use spaces around the = sign when used to indicate a keyword argument or a default parameter value
* Use '//' for each line of a comment block, followed by a space, followed by a capitalized letter if beginning a sentence or phrase. This pertains to comments not meant to appear in the documentation.
* Follow Doxygen style comments as per recommendations in the [ITK Coding Style Guide] [1] where appropriate
* Use one space immediately before and after: +, -, <<, >>, &&, ||, +=, *=, -=, \=, ==, <, >, =
* No white space should be used for operators * and /

[1]: http://www.vtk.org/Wiki/ITK/Coding_Style_Guide  "ITK Coding Style Guide"
[2]: http://www.python.org/dev/peps/pep-0008/        "PEP 8"

Acknowledgments
=================
CIP is funded by the National Heart, Lung, And Blood Institute of the National Institutes of Health under Award Number R01HL116931. The content is solely the responsibility of the authors and does not necessarily represent the official views of the National Institutes of Health.
