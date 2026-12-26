# Concepts

All the parts of CIP share the same names, values and files. This page explains them.

## Images

The images are 3D volumes in any format that ITK reads. NRRD (`.nrrd`, or `.nhdr` with a separate data file) is the usual one, and a few programs accept only NRRD.

- **CT images** have the intensity in Hounsfield units (HU), as signed 16-bit integers.
- **Label maps** have a code for each voxel, as unsigned 16-bit integers.

Most programs that take a CT and a label map need both with the same size and position.

## Label maps

Each voxel of a label map says two things: in which *region* of the chest it is, and what *type* of tissue or structure it is. Both are in one number:

```text
label = type * 256 + region
```

| Label | Type | Region | Meaning |
| --- | --- | --- | --- |
| 2 | 0, `UndefinedType` | 2, `RightLung` | Right lung, without details |
| 3 | 0, `UndefinedType` | 3, `LeftLung` | Left lung, without details |
| 512 | 2, `Airway` | 0, `UndefinedRegion` | Airway, in an unknown region |
| 771 | 3, `Vessel` | 3, `LeftLung` | Vessel in the left lung |

There are 79 regions and 102 types. They are all in the [list of regions and types](reference/chest-conventions.md), which comes from `Resources/ChestConventions.xml`. The C++ and Python code read that same file.

To convert between names and values:

```python
from cip_python import api

api.label_from("LeftLung", "Vessel")   # 771
api.region_of(771), api.type_of(771)   # 3, 3
```

```bash
ConvertLabelMapValueToChestRegionChestType --help
GetStructuresInLabelMap --help     # lists the structures of a label map
```

### Regions inside regions

The regions have a hierarchy. For example, `LeftSuperiorLobe` is part of `LeftLung`, which is part of `WholeLung`. When you ask for a region, you also get its parts: the volume of `LeftLung` includes the voxels labeled as any left lobe or left third.

### How to select structures

Most tools and functions can select voxels in three ways:

| Selection | Selects | Example |
| --- | --- | --- |
| Region | All the voxels of a region and its parts, of any type | `LeftLung` |
| Type | All the voxels of a type, in any region | `Airway` |
| Region and type pair | Only that type inside that region and its parts | `LeftLung`, `Vessel` |

In the Python programs, these are usually the options `-r`, `-t` and `-p`. The pairs are written one after another: `-p LeftLung,Vessel,RightLung,Vessel`.

### File names

Many scripts expect or write the same endings after the case ID, for example `case1_partialLungLabelMap.nrrd` for the segmentation of the lungs.

## Particles

Vessels, airways and fissures are not only segmented as voxels. CIP also extracts them as *particles*: points that lie exactly on the center line of a vessel or an airway, or on the surface of a fissure, with subvoxel precision. This is called scale-space particles sampling, and the Teem tool `puller` computes it.

The particles are stored in VTK files (`.vtk`), as a list of points with arrays:

| Array | Meaning |
| --- | --- |
| `scale` | Size of the structure at the point. The radius is computed from it |
| `hevec0`, `hevec1`, `hevec2` | Directions of the structure: along a vessel or airway, or perpendicular to a fissure |
| `h0`, `h1`, `h2` | Strength of the structure in those directions |
| `ChestRegionChestType` | Region and type of the point, with the same code as the label maps |
| `airwaymetrics-<method>-...` | Measurements of the airway wall, which `ComputeAirwayWallFromParticles` adds |

The spacing of the CT is also stored in the file. The tools whose names have *Particles* or *ParticleData* work with these files. See the [particle tools](reference/cpp-particles.md).

## Points and structures

There are two formats for points that a person marks, or that a program detects:

- **Region and type points**, a CSV file with the columns `Region, Type, X point, Y point, Z point`. `SegmentLungLobes` and the lobe atlas use it.
- **Geometry topology data**, an XML file with points and bounding boxes, their region, type and image feature, and the coordinate system. The module of 3D Slicer, the nodule programs and several quality control programs use it. In Python it is `cip_python.common.GeometryTopologyData`, and its schema is `Resources/Schemas/GeometryTopologyData.xsd`.

## Coordinates

ITK uses LPS coordinates (left, posterior, superior), and 3D Slicer uses RAS (right, anterior, superior). The first two axes have the opposite sign. Each option says which one it expects:

| Tool | Coordinates |
| --- | --- |
| `SegmentLungAirways --seed` | RAS |
| `SegmentLungLobes --rof`, `--lof`, `--rhf` | RAS by default. Change it with `--coordSytem` |
| `GenerateLesionSegmentation --seeds` | LPS |
| `nodule_phenotypes --coords` | LPS |

In Python, arrays are indexed as `array[x, y, z]`, which is the order of NRRD and the opposite of `SimpleITK.GetArrayFromImage`.

## Distance maps

`ComputeDistanceMap` and `api.compute_distance_map` give the distance in mm from each voxel to the border of a structure. It is **negative inside** the structure and positive outside. The option `-p` of the tool changes the sign.

## Transforms

The transforms are ITK files (`.tfm`), and ANTs also writes `.mat` files and deformation fields (`.nii.gz`). When a tool takes several transforms, the last one in the list is applied first.
