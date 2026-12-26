# Chest Imaging Platform

The Chest Imaging Platform (CIP) is an open-source library to analyze and measure chest CT images. It segments the lungs, lobes, airways, vessels and body composition, and turns them into numbers (*phenotypes*) for research. It is developed by the [Applied Chest Imaging Laboratory](https://acil.med.harvard.edu) of Brigham and Women's Hospital, Harvard Medical School.

CIP is research software. It is not a medical device, and it is not meant for diagnosis.

## What it can do

| Area | Capabilities | Where to start |
| --- | --- | --- |
| Images | Read, sort, convert and anonymize DICOM. Crop, resample and filter CT images | [Prepare the images](workflows.md#prepare-the-images) |
| Lungs | Segment the left and right lungs, their thirds and lobes | [Segment the lungs](workflows.md#segment-the-lungs) |
| Parenchyma | Emphysema and high attenuation areas, percentiles, volume, mass, fractal dimension, progression, gas trapping | [Parenchyma](workflows.md#measure-the-parenchyma) |
| Emphysema subtypes | Classify each part of the lung from its local histogram, and compute a severity index | [Emphysema subtypes](workflows.md#classify-emphysema-subtypes) |
| Vessels | Extract the vessels as particles, and compute their blood volume by size | [Vessels](workflows.md#extract-and-measure-the-vessels) |
| Airways | Segment and extract the airways, label their generations, measure the wall, Pi10, bronchiectasis | [Airways](workflows.md#extract-and-measure-the-airways) |
| Fissures and lobes | Detect the fissures, segment the lobes, measure fissure completeness | [Lobes and fissures](workflows.md#segment-the-lobes-and-measure-the-fissures) |
| Body composition | Areas and densities of muscle, fat and other structures. Densities of the structures of TotalSegmentator | [Body composition](workflows.md#measure-the-body-composition) |
| Nodules | Segment nodules, and compute their intensity, shape, texture and surroundings | [Nodules](workflows.md#segment-and-measure-nodules) |
| Registration | Affine and deformable registration, strain and other measures of the lung deformation | [Registration](workflows.md#register-images-and-measure-deformation) |
| Quality control | Images and montages to review the results | [Quality control](workflows.md#review-the-results) |
| Deep learning | Lung segmentation, low dose to high dose conversion, and reference code to train networks | [Deep learning](deep-learning.md) |

## The parts of the platform

- **81 command line tools in C++**, on top of ITK, VTK and Teem. They follow the execution model of 3D Slicer, so that Slicer can show them as modules. See the [list of tools](reference/cpp-tools.md).
- **The Python package `cip_python`**, with the phenotypes, pipelines, quality control and deep learning. Many of its modules are also [programs](reference/python-tools.md).
- **The Python interface `cip_python.api`**, with typed functions for the most common steps. Many of them work without the C++ tools. See the [guide](python-api.md).
- **C++ libraries** to write new tools. See [C++ libraries](cpp-libraries.md).
- **The chest conventions**, the names and values of the regions and structures that all the parts share. See [concepts](concepts.md).

## Guides

| Page | Contents |
| --- | --- |
| [Installation](installation.md) | Build the C++ tools and install the Python package on Linux and macOS |
| [Getting started](getting-started.md) | A first analysis, step by step |
| [Concepts](concepts.md) | Images, label maps, regions and types, particles, points and coordinates |
| [Workflows](workflows.md) | How to do each analysis, with commands |
| [Phenotypes](phenotypes.md) | The meaning and units of every measurement |
| [Python interface](python-api.md) | How to use `cip_python.api` |
| [Deep learning](deep-learning.md) | Networks, the files that they need, and training code |

## Reference

| Page | Contents |
| --- | --- |
| [C++ tools](reference/cpp-tools.md) | Every command line tool with its options |
| [Python programs](reference/python-tools.md) | Every Python program with its options |
| [Python functions](reference/python-api-functions.md) | Every function of `cip_python.api` |
| [Python packages](python-packages.md) | Every package and module of `cip_python` |
| [C++ libraries](cpp-libraries.md) | The classes to build new tools, and the interactive tools |
| [Chest regions and types](reference/chest-conventions.md) | Every region and type with its value |
| [Development](development.md) | Repository layout, tests, style and how to update this documentation |

## How to cite

If you use CIP in your research, please cite:

1. San José Estépar R, Ross JC, Harmouche R, Onieva J, Diaz AA, Washko GR. Chest Imaging Platform: An Open-Source Library and Workstation for Quantitative Chest Imaging. American Thoracic Society International Conference Abstracts; 2015. pp. A4975–A4975. [doi:10.1164/ajrccm-conference.2015.191.1_MeetingAbstracts.A4975](https://doi.org/10.1164/ajrccm-conference.2015.191.1_MeetingAbstracts.A4975).
2. Onieva J, Ross J, Harmouche R, Yarmarkovich A, Lee J, Diaz A, Washko GR, San José Estépar R. Chest Imaging Platform: an open-source library and workstation for quantitative chest imaging. Int J Comput Assist Radiol Surg 2016;11 Suppl 1:S40–S41.
