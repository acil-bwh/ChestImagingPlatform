# Installation

CIP has two parts that you can install separately:

- The **C++ tools**, which you build from the source code. They are needed to segment lungs, airways and lobes, and to extract particles.
- The **Python package**, which works without the C++ tools for images that are already segmented. It runs the tools when it needs them.

Linux and macOS with Apple Silicon are supported. All the generated files are written to the `build` folder.

```bash
git clone https://github.com/acil-bwh/ChestImagingPlatform.git
cd ChestImagingPlatform
```

## C++ tools

CIP uses the ITK and VTK versions of the stable release of 3D Slicer: ITK 5.4.6 and VTK 9.6.2, those of Slicer 5.12.4. The easiest way to have them is with the packages of conda-forge, on Linux and on Macs with Apple Silicon.

1. Install [Miniforge](https://conda-forge.org/download/). On a Mac, install also the Xcode command line tools, with `xcode-select --install`.
2. Create the environment with the compiler and the libraries:

    ```bash
    conda env create -f environment-build.yml
    conda activate cip-build
    ```

3. Build and test, on Linux:

    ```bash
    cmake --preset conda-release
    cmake --build --preset conda-release
    ctest --preset conda-release -LE python
    ```

    On a Mac, write `macos-release` instead of `conda-release` in the three commands.

The tools are written to `build/conda-release/bin` or `build/macos-release/bin`. They use the libraries of the `cip-build` environment, so keep it installed. Teem and SlicerExecutionModel are downloaded and built during the first configuration.

If you created the environment with an earlier version of CIP, update it with `conda env update -n cip-build -f environment-build.yml --prune`. If CMake then says that the ITK or VTK version of the build folder has changed, delete that folder and configure again.

The build takes between 10 and 20 minutes with 4 cores.

### With the packages of Ubuntu

On Ubuntu 24.04 and 26.04 you can also build without conda. The packages of Ubuntu have other versions, for example ITK 5.3 and VTK 9.1 in Ubuntu 24.04. CIP is tested with them, but they are not those of 3D Slicer, and CMake shows a message about it.

```bash
sudo apt-get install cmake git ninja-build g++ python3 libinsighttoolkit5-dev libfftw3-dev libvtk9-dev libxml2-dev qtbase5-dev
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release -LE python
```

The tools are written to `build/linux-release/bin`. In the commands of the other pages, change `conda-release` to `linux-release`.

## Superbuild

If you can't use installed packages, the superbuild downloads and builds the same ITK and VTK versions before CIP. With 4 cores it takes about 35 minutes, and ITK and VTK are 23 of them. Have at least 10 GB of free disk. On Ubuntu it needs these packages:

```bash
sudo apt-get install cmake git ninja-build g++ python3 libxml2-dev zlib1g-dev libgl-dev libx11-dev libxcursor-dev
```

Then, on Linux or macOS:

```bash
cmake -S . -B build/super -G Ninja -DCIP_SUPERBUILD=ON
cmake --build build/super
```

The tools are written to `build/super/CIP-build/bin`.

## Build options

Set them with `-D<option>=<value>` in the first `cmake` command.

| Option | Default | Meaning |
| --- | --- | --- |
| `CIP_SUPERBUILD` | `ON`, and `OFF` in the presets | Download and build ITK, VTK and the other dependencies |
| `CIP_FETCH_DEPENDENCIES` | `OFF`, and `ON` in the presets | Download and build Teem and SlicerExecutionModel during the configuration |
| `ITK_DIR`, `VTK_DIR`, `Teem_DIR`, `SlicerExecutionModel_DIR` | | Folder of your own build of each dependency |
| `CIP_BUILD_TESTING` | `ON` | Build the C++ tests |
| `CIP_BUILD_TESTING_PYTHON` | `ON` | Add the Python tests to `ctest`, if the Python of `CIP_PYTEST_PYTHON` has the packages they need |
| `CIP_PYTEST_PYTHON` | The Python that CMake finds | Python for those tests, for example `$PWD/.venv-dev/bin/python` |
| `CIP_BUILD_TESTING_LARGE` | `OFF` | Add the [tests with large images](development.md#tests), which are not in the repository |
| `CIP_SANITIZERS` | | Compiler checks for memory errors, such as `address,undefined` |
| `BUILD_<Tool>` | `ON` | Build one tool, for example `-DBUILD_RegisterCT=OFF` |
| `BUILD_LEGACYCLIS` | `ON` | Build the two old airway wall tools |
| `BUILD_INTERACTIVETOOLS` | `OFF` | Build the [interactive tools](cpp-libraries.md#interactive-tools) |
| `CIP_BUILD_CLI_EXECUTABLEONLY` | `OFF` | Build only the executable of every tool, without the library that 3D Slicer loads |

## Python package

`cip_python` needs Python 3.12 or later. Install it in a virtual environment, from the folder of the repository:

```bash
python3 -m venv .venv-dev
source .venv-dev/bin/activate
pip install -e '.[dicom,ml,viz]'
```

Without extras, only the packages that most modules use are installed. If a module needs an extra that is missing, the error says which one.

| Extra | For |
| --- | --- |
| `dicom` | Reading, sorting, converting and anonymizing DICOM files |
| `ml` | Classifiers, clustering, superpixels and skeletons |
| `viz` | Quality control images and plots |
| `itk` | Strain maps and ITK image conversion |
| `nipype` | nipype interfaces and workflows, such as the lobe segmentation |
| `dcnn` | Deep learning. TensorFlow has no packages for Macs with Intel processors |
| `dev` | Tests, lint and package build |

`segmentation/segment_chest_with_atlas.py` also needs a wrapper of the GraphCutsOptimization library. It is compiled only on request, because its license allows research use only:

```bash
CIP_BUILD_PYGCO=1 pip install -e .
```

## Docker

The `Dockerfile` of the repository builds an image with the C++ tools, Teem and the Python package with all its extras. Your files are in `/host`, the folder where the commands start:

```bash
docker build -t chestimagingplatform .
docker run --rm -v "$PWD":/host chestimagingplatform GeneratePartialLungLabelMap --ict ct.nrrd -o lungs.nrrd
```

The first build compiles ITK and VTK too. It takes about 40 minutes with 4 processors, and needs about 20 GB of free disk. Later builds reuse them. The image is about 5.6 GB, or smaller without TensorFlow.

The [notes about the image](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/docker/README.md) explain the build options, how to run the Python programs, where to put the deep learning models, and how to keep a container open. The image in Docker Hub, `acilbwh/chestimagingplatform`, is from an earlier version of CIP.

## Let Python find the tools

The Python modules that run command line tools look for them in the folders of these variables, and then in `PATH`. They stop with an error if a tool is missing or fails.

| Variable | Tools | Example |
| --- | --- | --- |
| `CIP_PATH` | CIP | `build/conda-release/bin` |
| `TEEM_PATH` | Teem: `unu`, `puller`, `gprobe` | `build/conda-release/_deps/Teem-build/bin` |
| `ITKTOOLS_PATH` | [ITKTools](https://github.com/ITKTools/ITKTools): `pxdistancetransform` | |
| `ANTS_PATH` | [ANTs](https://github.com/ANTsX/ANTs): `antsRegistration`, `antsApplyTransforms` | |

ITKTools and ANTs are separate projects, and only some programs use them. ANTs is needed for deformable registration and gas trapping. Use absolute paths in these variables if you work in other folders.

## Use the tools in 3D Slicer

The C++ tools follow the execution model of 3D Slicer. To add them as modules, open *Edit > Application Settings > Modules* in Slicer and add the folder of the tools to *Additional module paths*. The current version has not been tested in Slicer 5.12.4, although it uses the same ITK and VTK versions. If Slicer does not load the libraries of the tools, build with `-DCIP_BUILD_CLI_EXECUTABLEONLY=ON`, so that Slicer runs them as separate programs.

## Problems

| Problem | Solution |
| --- | --- |
| `cmake` doesn't know the option `--preset` | Use CMake 3.21 or later |
| `cmake --preset macos-release` is not available | Activate the conda environment `cip-build` first |
| Python says that a tool was not found | Set `CIP_PATH` and `TEEM_PATH` as above |
| Python says that a package is missing | Install the extra that the message names |
| `import tensorflow` fails on a Mac with an Intel processor | There are no TensorFlow packages for those Macs. The rest of the package works |
