# Chest Imaging Platform

The Chest Imaging Platform (CIP) is an open-source library to analyze and measure chest CT images. It segments the lungs, lobes, airways, vessels and body composition, and turns them into quantitative measurements (*phenotypes*) for research. It is developed and maintained by the [Applied Chest Imaging Laboratory](https://acil.med.harvard.edu) (ACIL) at Brigham and Women's Hospital, Harvard Medical School.

It has 81 command line tools in C++, on top of ITK, VTK and Teem, and the Python package `cip_python`. The tools follow the execution model of [3D Slicer](https://www.slicer.org), so that Slicer can show them as modules.

**[Read the documentation](docs/index.md)** · [Installation](docs/installation.md) · [Getting started](docs/getting-started.md) · [Workflows](docs/workflows.md) · [C++ tools](docs/reference/cpp-tools.md) · [Python programs](docs/reference/python-tools.md)

## What it can do

| Area | Capabilities |
| --- | --- |
| Images | Read, sort, convert and anonymize DICOM. Crop, resample and filter CT images |
| Lungs | Segmentation of the lungs, their thirds and lobes. Fissure completeness |
| Parenchyma | Emphysema, high attenuation areas, percentiles, volume, mass, fractal dimension and progression |
| Emphysema subtypes | Classification with local histograms, and severity index |
| Vessels | Extraction with scale-space particles, and blood volume by vessel size |
| Airways | Segmentation, generations, wall measurements, Pi10 and bronchiectasis |
| Body composition | Areas and densities of muscle and fat, and densities of the structures of TotalSegmentator |
| Nodules | Segmentation, intensity, shape and texture |
| Registration | Affine and deformable registration, strain and lung deformation |
| Quality control | Images to review the results of many cases |
| Deep learning | Lung segmentation and low dose to high dose conversion. The files of the networks [are not in the repository](docs/deep-learning.md) |

CIP is research software. It is not a medical device, and it is not meant for diagnosis.

## Install

The Python package needs Python 3.12 or later, and works without the C++ tools for images that are already segmented:

```bash
git clone https://github.com/acil-bwh/ChestImagingPlatform.git
cd ChestImagingPlatform
python3 -m venv .venv-dev
source .venv-dev/bin/activate
pip install -e '.[dicom,ml,viz]'
```

The C++ tools use the ITK and VTK versions of the stable release of 3D Slicer (ITK 5.4.6 and VTK 9.6.2). On Linux and on Macs with Apple Silicon, get them with [Miniforge](https://conda-forge.org/download/):

```bash
conda env create -f environment-build.yml
conda activate cip-build
cmake --preset conda-release            # macos-release on a Mac
cmake --build --preset conda-release
export CIP_PATH=$PWD/build/conda-release/bin
export TEEM_PATH=$PWD/build/conda-release/_deps/Teem-build/bin
```

With [Docker](https://docs.docker.com/get-started/get-docker/), you can build an image with the C++ tools and the Python package, instead of installing them. Your files are in `/host`:

```bash
docker build -t chestimagingplatform .
docker run --rm -v "$PWD":/host chestimagingplatform GeneratePartialLungLabelMap --ict ct.nrrd -o lungs.nrrd
```

The first build takes about 40 minutes, because it compiles ITK and VTK, and needs about 20 GB of free disk. See the [notes about the image](docker/README.md).

The [installation guide](docs/installation.md) has the build with the packages of Ubuntu, the superbuild, the build options and the extras of the Python package.

## Quick example

This code segments the lungs of a CT, and measures the emphysema of each one:

```python
from cip_python import api

label_map = api.generate_partial_lung_label_map("ct.nrrd")
table = api.compute_parenchyma_phenotypes(
    "ct.nrrd", label_map, "case1",
    regions=["WholeLung", "LeftLung", "RightLung"],
    names=["LAA950", "Perc15", "Volume", "Mass"])
table.to_csv("case1.csv", index=False)
```

The same from the command line:

```bash
$CIP_PATH/GeneratePartialLungLabelMap --ict ct.nrrd -o case1_partialLungLabelMap.nrrd
python -m cip_python.phenotypes.parenchyma_phenotypes \
    --in_ct ct.nrrd --in_lm case1_partialLungLabelMap.nrrd \
    --cid case1 --out_csv case1.csv -r WholeLung,LeftLung,RightLung
```

[Getting started](docs/getting-started.md) has an example with the images of this repository.

## Documentation

| Page | Contents |
| --- | --- |
| [Concepts](docs/concepts.md) | Label maps, regions and types, particles and coordinates |
| [Workflows](docs/workflows.md) | How to do each analysis, with commands |
| [Phenotypes](docs/phenotypes.md) | The meaning and units of every measurement |
| [Python interface](docs/python-api.md) | Typed functions of `cip_python.api` |
| [Python packages](docs/python-packages.md) | Every package and module |
| [C++ libraries](docs/cpp-libraries.md) | Classes to write new tools |
| [Deep learning](docs/deep-learning.md) | Networks, and the files that they need |
| [Reference](docs/index.md#reference) | Every option of every tool and program |

## Contribute

[Development](docs/development.md) explains the layout of the repository, the tests, the coding style and the codes for the commit messages. Post questions and comments to chestimagingplatform-users@googlegroups.com, and problems to the [issues](https://github.com/acil-bwh/ChestImagingPlatform/issues).

## How to cite

1. San José Estépar R, Ross JC, Harmouche R, Onieva J, Diaz AA, Washko GR. Chest Imaging Platform: An Open-Source Library and Workstation for Quantitative Chest Imaging. American Thoracic Society International Conference Abstracts; 2015. pp. A4975–A4975. [doi:10.1164/ajrccm-conference.2015.191.1_MeetingAbstracts.A4975](https://doi.org/10.1164/ajrccm-conference.2015.191.1_MeetingAbstracts.A4975).
2. Onieva J, Ross J, Harmouche R, Yarmarkovich A, Lee J, Diaz A, Washko GR, San José Estépar R. Chest Imaging Platform: an open-source library and workstation for quantitative chest imaging. Int J Comput Assist Radiol Surg 2016;11 Suppl 1:S40–S41.

## License and acknowledgments

CIP has a [BSD-style license](License.txt). `Utilities/GraphCutsOptimization` has its own license, which allows research use only.

CIP is funded by the National Heart, Lung, and Blood Institute of the National Institutes of Health under Award Number R01HL116931. The content is solely the responsibility of the authors and does not necessarily represent the official views of the National Institutes of Health.
