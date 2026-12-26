# Python interface

`cip_python.api` has typed functions for the most common steps. They take images and return images or tables, so you can join them without intermediate files.

```python
from cip_python import api

label_map = api.generate_partial_lung_label_map("ct.nrrd")
cropped = api.crop_lung("ct.nrrd", label_map, ["LeftLung"], padding=(5, 5, 5))
cropped.ct.write("left_lung.nrrd")

table = api.compute_parenchyma_phenotypes(
    "ct.nrrd", label_map, "case1", ["WholeLung"], names=["LAA950"])
```

The [reference](reference/python-api-functions.md) has the parameters and results of every function.

## Functions

| Group | Functions | Need the C++ tools |
| --- | --- | --- |
| Label maps | `crop_lung`, `extract_chest_label_map`, `merge_chest_label_maps`, `remap_label_map`, `split_left_lung_right_lung` | No |
| Images | `resample_ct`, `resample_label_map`, `compute_distance_map`, `compute_intensity_statistics` | No |
| Phenotypes | `compute_parenchyma_phenotypes`, `compute_body_composition_phenotypes`, `compute_biomechanical_phenotypes`, `compute_fractal_dimension_phenotypes`, `compute_fissure_phenotypes`, `compute_vasculature_phenotypes`, `compute_airway_phenotypes`, `compute_total_segmentator_phenotypes` | No |
| Segmentation | `generate_partial_lung_label_map`, `segment_lung_airways`, `segment_lung_lobes`, `fit_lobe_surface_models_to_particle_data` | Yes |
| Airway wall | `compute_airway_wall_from_images`, `compute_airway_wall_from_particles` | Yes |
| Registration | `register_ct` | Yes |
| Regions and types | `label_from`, `region_of`, `type_of`, `parse_region`, `parse_type`, `regions_within`, `region_is_within` | No |

The functions that need the C++ tools look for them [in these folders](installation.md#let-python-find-the-tools), and raise `cip_python.utils.tool_runner.ToolError` if a tool is missing or fails. The others are written in Python, and the tests compare their results with those of the C++ tools.

## Images

The functions accept a file name, a SimpleITK image or a `Volume`. They return `Volume` objects:

```python
ct = api.Volume.read("ct.nrrd")
ct.array        # NumPy array, indexed as array[x, y, z]
ct.spacing      # size of the voxels in mm
ct.origin       # position of the first voxel, in LPS coordinates
ct.direction    # directions of the axes

brighter = ct.with_array(ct.array + 100)   # same position, other values
brighter.write("brighter.nrrd")

image = ct.to_sitk()                       # to use SimpleITK
ct = api.Volume.from_sitk(image)
```

CT images are read as signed 16-bit integers, and label maps as unsigned 16-bit integers.

## Regions and types

Give the regions and types by name or by number. A region includes its parts, as in the C++ tools:

```python
api.region_is_within("LeftSuperiorLobe", "LeftLung")   # True
within = api.regions_within("LeftLung")                # array with True for each region value inside it
within[8]                                              # True, 8 is LeftInferiorLobe

vessels = api.extract_chest_label_map("lm.nrrd", types=["Vessel"])
left_vessels = api.extract_chest_label_map("lm.nrrd", pairs=[("LeftLung", "Vessel")])
```

## Things to know

- `crop_lung` replaces with `mask_value` only the voxels that are 0 in the label map. The voxels of other regions keep their intensity, as in `CropLung`.
- `segment_lung_airways` takes the seed in RAS coordinates, and the airways have the value 2 in its result.
- `compute_distance_map` is negative inside the structure.
- The phenotype functions need a CT and a label map of the same size.
- `python -m cip_python.api.crop_lung` is a program with the same options as `CropLung`, and doesn't need the C++ build.

## Run any other tool

`run_tool` runs any tool of CIP, Teem, ITKTools or ANTs, and stops with an error if it fails. Give the file names as parameters, so that spaces and other characters are safe:

```python
from cip_python.utils.tool_runner import run_tool

run_tool("ComputeDistanceMap -l {labels} -d {distance}",
         labels="case 1.nrrd", distance="case 1 distance.nrrd")
run_tool("unu 2op gt {labels} 0.5 | unu convert -t short -o {mask}",
         labels="case 1.nrrd", mask="case 1 mask.nrrd")
```

## The rest of the package

The classes for the phenotypes, particles, quality control and deep learning are in the other packages of `cip_python`. See [Python packages](python-packages.md).
