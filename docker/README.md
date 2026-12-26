# Docker image

The image has the whole repository, ready to run: the C++ tools, Teem (`unu`, `puller`, `gprobe`) and `cip_python` with
all its extras. It is based on Ubuntu 24.04, has the ITK and VTK versions of 3D Slicer that `SuperBuild.cmake` lists, and
has no GPU support. The download is 1.4 GB, or 0.7 GB without the `dcnn` and `itk` extras.

## Build

From the root of the repository:

    docker build -t chestimagingplatform .

The first build compiles ITK and VTK. It takes about 40 minutes with 4 processors, and needs about 20 GB of disk. Later builds reuse them, unless `CMakeLists.txt`,
`SuperBuild.cmake` or the `CMake` folder change.

| Build argument | Default | Use |
| --- | --- | --- |
| `CIP_EXTRAS` | `dicom,ml,viz,itk,nipype,dcnn` | Extras of `pyproject.toml` to install. Without `dcnn` there is no TensorFlow, and without `itk` no strain maps, and the image is smaller |
| `CIP_BUILD_PYGCO` | `0` | `1` adds the GraphCutsOptimization wrapper for `segment_chest_with_atlas.py`. Its license allows research use only |
| `CIP_REVISION` | `unknown` | Commit, stored in the labels of the image |

To build it and run all the C++ and Python tests in it:

    docker build --target test -t chestimagingplatform-test .

## Use

Your files are in `/host`, which is the folder where the commands start:

    docker run --rm -v "$PWD":/host chestimagingplatform ConvertDicom --dir dicom_folder -o ct.nrrd
    docker run --rm -v "$PWD":/host chestimagingplatform GeneratePartialLungLabelMap --ict ct.nrrd -o lungs.nrrd
    docker run --rm -v "$PWD":/host chestimagingplatform \
        python -m cip_python.phenotypes.parenchyma_phenotypes \
        --in_ct ct.nrrd --in_lm lungs.nrrd --cid case1 -r WholeLung --out_csv phenotypes.csv

The scripts of the repository run with `python` and their full path, such as
`python /ChestImagingPlatform/Scripts/cip_compute_vessel_particles.py`.

For several commands, keep one container open, as with the earlier image:

    docker run -ti -d --name cip -v "$PWD":/host chestimagingplatform
    docker exec -ti cip bash

On Linux, add `--user "$(id -u):$(id -g)"` to `docker run`, so that the results belong to you and not to root.

The programs use all the processors that Docker has. To use fewer, add `--cpus 4`. On a Mac, Docker has its own memory
limit. The deep learning tools can need up to 16 GB.

| Folder or variable | Content |
| --- | --- |
| `/ChestImagingPlatform` | The repository (`CIP_SRC`) |
| `CIP_PATH`, `TEEM_PATH` | The C++ and Teem tools. They are in `PATH` too |
| `/opt/cip-python` | Python and its packages |
| `/models` | The trained models (`CIP_DCNN_MODELS_PATH`) |

## Deep learning models

The trained models are not in the image. Put them in a folder and give it to the container as `/models`:

    docker run --rm -v "$PWD":/host -v /path/to/models:/models:ro chestimagingplatform \
        python -m cip_python.dcnn.projects.lung_segmenter.lung_segmenter_dcnn --i ct.nrrd --o lungs.nrrd

`cip_python/dcnn/README.md` has the names of the files. If one is missing, the tools try to download it, and keep it only
inside the container.

## Publish

Docker builds for the processor of your computer. An image built on a Mac with Apple Silicon doesn't run natively on
most Linux servers, which need `linux/amd64`. Build and push that version with:

    docker buildx build --platform linux/amd64 --build-arg CIP_REVISION="$(git rev-parse --short HEAD)" \
        -t acilbwh/chestimagingplatform:2.0.0 --push .

On an Apple Silicon Mac this is emulated and slow. On an x86-64 Linux computer it is much faster. Push to a new tag
first, and move `latest` once you have tested it, because `latest` is what the existing users download.
