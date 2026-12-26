# C++ libraries and interactive tools

The command line tools are small programs on top of three libraries. You can use them to write new tools. The code follows ITK and VTK, and needs C++17.

| Library | Folder | Contents |
| --- | --- | --- |
| `CIPCommon` | `Common` | Conventions, particles, lobe models, airway wall, graph algorithms, ITK and VTK filters |
| `CIPIO` | `IO` | Read and write the files of points, structures and shape models |
| `CIPUtilities` | `Utilities` | General filters and helpers, some from other projects |

## CIPCommon

**Conventions and helpers**

| Class or file | Use |
| --- | --- |
| `cip::ChestConventions` | Names, values and hierarchy of regions and types. Its values come from `Resources/ChestConventions.xml` when CIP is built |
| `cipHelper.h` | Types of the images (`cip::CTType`, `cip::LabelMapType`), and functions to read, write, crop, resample and measure them |
| `cipLabelDiscovery.h` | Finds the labels of a label map quickly |
| `cip::ChestRegionChestTypeLocations` | List of points with region and type |
| `cip::GeometryTopologyData` | Points and bounding boxes of the XML files |
| `cip::ExceptionObject`, `cipMacro.h` | Errors and return codes |

**Lungs and label maps** (ITK filters)

| Class | Use |
| --- | --- |
| `itk::CIPPartialLungLabelMapImageFilter` | Whole segmentation of `GeneratePartialLungLabelMap` |
| `itk::CIPOtsuLungCastImageFilter` | Rough mask with an Otsu threshold |
| `itk::CIPAutoThresholdAirwaySegmentationImageFilter` | Airway tree with region growing and a volume limit |
| `itk::CIPWholeLungVesselAndAirwaySegmentationImageFilter` | Approximate vessels and airways |
| `itk::CIPSplitLeftLungRightLungImageFilter` | Separates the lungs with a path of minimum cost |
| `itk::CIPLabelLungRegionsImageFilter` | Labels left, right and thirds |
| `itk::CIPExtractChestLabelMapImageFilter`, `itk::CIPMergeChestLabelMapsImageFilter` | Extract and merge regions and types |
| `itk::CIPDijkstra...` | Graphs and paths of minimum cost |

**Lobes and fissures**

| Class | Use |
| --- | --- |
| `cipThinPlateSplineSurface` | Surface of a fissure |
| `cipLobeSurfaceModel` | Shape model of the fissures, with its mean and modes |
| `cip...ThinPlateSplineSurfaceModelToParticlesMetric` | Fit between a shape model and the particles |
| `cipNewtonOptimizer`, `cipNelderMeadSimplexOptimizer` | Optimizers |
| `cipLabelMapToLungLobeLabelMapImageFilter`, `itk::CIPChestLabelMapToChestLobeLabelMapImageFilter` | Divide the lungs with the surfaces |

**Particles**

| Class | Use |
| --- | --- |
| `cipVesselParticleConnectedComponentFilter`, `cipAirwayParticle...`, `cipFissureParticle...` | Remove isolated particles |
| `cipParticlesToStenciledLabelMapImageFilter`, `cipSphereStencil`, `cipCylinderStencil` | Draw particles in a label map |
| `vtkCIPAirwayParticlesToConnectedAirwayParticlesFilter` | Connects particles as a tree |
| `vtkCIPAirwayParticlesToGenerationLabeledAirwayParticlesFilter` | Labels the airway generations with a hidden Markov model |
| `cipGraphAlgorithms` | Minimum spanning tree and other graph algorithms |

**Airway wall** (VTK filters)

| Class | Use |
| --- | --- |
| `vtkComputeAirwayWall`, `vtkComputeAirwayWallPolyData` | Measure the wall with rays from the lumen, with the FWHM, zero crossing and phase congruency methods |
| `vtkEllipseFitting` | Fits ellipses to the wall |
| `vtkImageResliceWithPlane` | Image perpendicular to an airway |
| `vtkGeneralizedPhaseCongruency`, `vtkComputeMonogenicSignal` and the kernel sources | Signals of the phase congruency method |
| `vtkExtractAirwayTree`, `vtkSimpleLungMask`, `vtkTubularScaleSelection` and others | Older filters for airways, masks and vessels |

**Views**

`cipChestDataViewer` shows images, models and particles, and `cipAirwayDataInteractor`, `cipVesselDataInteractor` and `cipFissureDataInteractor` let a person label particles.

## CIPIO

| Class | File |
| --- | --- |
| `cip::ChestRegionChestTypeLocationsIO` | Points with region and type, in CSV and VTK |
| `cip::GeometryTopologyDataIO` | Points and bounding boxes, in XML |
| `cip::LobeSurfaceModelIO` | Shape models of the lobes, in CSV |
| `cip::ThinPlateSplineSurfaceIO` | Surfaces of the fissures |

## CIPUtilities

| Folder | Contents |
| --- | --- |
| `ITK` | Vesselness and sheetness filters (Frangi, Krissian, Descoteaux, strain energy), non-local means, 3D thinning, distance maps, graphs, and conversion between ITK and VTK |
| `VTK` | Helpers for VTK |
| `ITKStrain` | Strain from a deformation field |
| `LesionSizingToolkit` | Segmentation of nodules |
| `GraphCutsOptimization` | Graph cuts. **Its license allows research use only** |
| `tclap` | Reads the options of the command line, in some tools |

## Write a new tool

Use `CommandLineTools/ExampleCLI` as the template:

1. Copy the folder with the name of your tool, and rename the files and the names inside them. A tool has a `.cxx` with the code, an `.xml` with its description and options, and a `CMakeLists.txt` with its tests.
2. Describe the options in the XML file. The build makes from it the code that reads the options, the `--help` text and the module of 3D Slicer.
3. In the code, include `<Tool>CLP.h` and start `main` with `PARSE_ARGS;`. Each option is then a variable. Return `cip::EXITSUCCESS`, or `cip::EXITFAILURE` with a message if something fails.
4. Add the name of the folder to the list of `CommandLineTools/CMakeLists.txt`.
5. Add the input and the expected output of the test. See [Tests](development.md#tests).
6. Update the [generated files](development.md#generated-files).

## Interactive tools

The folder `InteractiveTools` has programs with windows. They are older than the rest, and are not built by default.

| Tool | Use |
| --- | --- |
| `ViewChestData` | Shows images, models and particles together |
| `EditAirwayParticles` | Labels airway particles by generation, with the keys 0 to 9 |
| `EditVesselParticles` | Labels vessel particles by generation, with the keys 0 to 9 |
| `EditFissureParticles` | Chooses the particles that are a fissure, with the key `t` |
| `ACILAssistant` | Editor of label maps. It needs [FLTK](https://www.fltk.org), and has not been checked with the current code |

To build them, without `ACILAssistant`:

```bash
cmake --preset conda-release -DBUILD_INTERACTIVETOOLS=ON -DBUILD_ACILASSISTANT=OFF
cmake --build --preset conda-release
```


## Reference of the classes

`Documentation/Doxyfile` has the configuration for [Doxygen](https://www.doxygen.nl), which writes a page for every class:

```bash
cd Documentation
doxygen Doxyfile
```
