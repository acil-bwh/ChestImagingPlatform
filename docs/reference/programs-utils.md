<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Utility programs

See [all the Python programs](python-tools.md).

## anonymize_dicom

Removes the identifying values of DICOM files.

> **Note:** Always check the result before you share it. Text that is part of the image is not removed.

```bash
python -m cip_python.utils.anonymize_dicom --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_im` | Input dicom image |  |
| `--out_im` | Output dicom image. If none specified, the input file name will be used as the output file name |  |
| `--in_dir` | Input dicom directory. All dicom images inside this directory will be anonymized. It is assumed that all files inside this directory are dicom files. |  |
| `--out_dir` | Output dicom directory. If none specified, the input directory be used as the output directory, overwriting the dicom images that were read from the directory. |  |

Source: [cip_python/utils/anonymize_dicom.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/anonymize_dicom.py)

## apply_label_from_classification

Writes the results of a patch classification into a label map.

```bash
python -m cip_python.utils.apply_label_from_classification --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_lm` | Input mask file. The classification will only be computed in areas where the mask is \> 0. |  |
| `--in_patch` | Input patch file. |  |
| `--in_csv` | Input csv file with a classification for every patch |  |
| `--out_label` | Output label file with the emphysema classifications |  |

Source: [cip_python/utils/apply_label_from_classification.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/apply_label_from_classification.py)

## biomechanical_metrics

Computes the Jacobian, ADI and SRI images from the eigenvalues of the strain.

```bash
python -m cip_python.utils.biomechanical_metrics --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--l1` | first eigenvalue matrix |  |
| `--l2` | second eigenvalue matrix |  |
| `--l3` | third eigenvalue matrix |  |
| `--mask` | lung label map mask |  |
| `--J` | name the J output file | `J.nrrd` |
| `--ADI` | name the ADI output file | `ADI.nrrd` |
| `--SRI` | name the SRI output file | `SRI.nrrd` |

Source: [cip_python/utils/biomechanical_metrics.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/biomechanical_metrics.py)

## cluster_particles

Groups particles, and optionally labels them by lung or by lobe.

```bash
python -m cip_python.utils.cluster_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input particle file (vtk) to cluster |  |
| `--op` | Output prefix name |  |
| `--os` | Output suffix name | `.vtk` |
| `-s` (flag) | Split particles in left/right lung |  |
| `-l` (flag) | Split particles in lobes |  |
| `--pd` (flag) | save particles in a single vtk with region/type PointData array |  |

Source: [cip_python/utils/cluster_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/cluster_particles.py)

## compute_dice_coefficient

Computes the Dice coefficient of two label maps.

```bash
python -m cip_python.utils.compute_dice_coefficient --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--lm1` | The first label map |  |
| `--lm2` | The second label map |  |
| `--radius` | Integer value greater than or equal to 0. If specified, for a given voxel location, a search will be performed in the other label map within a neighborhood with this radius. 0 by default. | `0` |

Source: [cip_python/utils/compute_dice_coefficient.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/compute_dice_coefficient.py)

## convert_labelmap_to_int

Converts a label map to 16-bit unsigned numbers.

```bash
python -m cip_python.utils.convert_labelmap_to_int label_map.nrrd output.nrrd
```

Source: [cip_python/utils/convert_labelmap_to_int.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/convert_labelmap_to_int.py)

## data_format_conversor

Converts an image from NIfTI to NRRD.

```bash
python -m cip_python.utils.data_format_conversor --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input image name | required |
| `-o` | Output image name. |  |

Source: [cip_python/utils/data_format_conversor.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/data_format_conversor.py)

## dicom_series_sorter

Sorts DICOM files into a folder for each series.

```bash
python -m cip_python.utils.dicom_series_sorter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Path to folder containing DICOM hierarchy. | required |
| `-o` | Path to output folder where to put the sorted files. If not specified, original DICOM folder is used. |  |
| `--copy` (flag) | Copy DICOMs instead of moving them. This preserves the original DICOM hierarchy. |  |
| `--clean` (flag) | Clean empty directories after sorting DICOMs. |  |
| `--patient_folder` | Name the patient folders by patient ID or by patient name. Patient names will then be visible in the file paths, and patients with the same name share a folder. Default: id. Values: `id`, `name`. | `id` |

Source: [cip_python/utils/dicom_series_sorter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/dicom_series_sorter.py)

## extract_2D_patches_from_particles

Extracts 2D patches of a CT that are perpendicular to the particles.

```bash
python -m cip_python.utils.extract_2D_patches_from_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ict` | Input CT image | required |
| `--ipp` | Input VTK particle file | required |
| `--sz` | 2D size of the output patches. Size should be specified as x,y. Along z, the mean inter particle distance is used | required |
| `--sp` | Output spacing. Spacing should be specified as x,y. Along z, the mean inter particle distance is used | required |
| `--type` | Type of patches for reslicing. Current allowed types are: airway, vessel | required |
| `--o` | Output NRRD file | required |

Source: [cip_python/utils/extract_2D_patches_from_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/extract_2D_patches_from_particles.py)

## filter_vessel_particles_by_CSA

Keeps the vessel particles with a cross-sectional area in a range.

```bash
python -m cip_python.utils.filter_vessel_particles_by_CSA --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_pp` | Input particle file (.vtk) | required |
| `--array_name` | Name of array to use for particle group selection. Options: scale \| dnn\_radius \| dnn\_vessel\_lumen | required |
| `--min_csa` | Minimum cross-sectional area value. Particles outside \[min\_csa, max\_csa) will be removed. If not specified min CSA will be computed from particles |  |
| `--max_csa` | Maximum cross-sectional area value. Particles outside \[min\_csa, max\_csa) will be removed. If not specified, max CSA will be computed from particles |  |
| `--o` | Output particle file (.vtk) |  |

Source: [cip_python/utils/filter_vessel_particles_by_CSA.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/filter_vessel_particles_by_CSA.py)

## generate_CLIs_description

Writes a table with the category, name and description of the C++ tools.

```bash
python -m cip_python.utils.generate_CLIs_description --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--out` | Output results txt file | required |

Source: [cip_python/utils/generate_CLIs_description.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/generate_CLIs_description.py)

## geometry_topology_data_extract_slices

Extracts the slices and masks of the structures of an XML file.

```bash
python -m cip_python.utils.geometry_topology_data_extract_slices --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--input` | Input volume path |  |
| `--xml_input` | Xml input path for the GeometryTopologyData object |  |
| `--output_dir` | Path of the output directory |  |
| `--cid` | Base name for the results |  |
| `--num_extra_slices` | Number of extra slices surrounding each structure (it will be padded if necessary) | `0` |
| `--filtered_chest_regions` | Comma-separated list with chest regions to filter (the rest will be ignored). If blank, all the regions will be extracted |  |
| `--filtered_chest_types` | Comma-separated list with chest types to filter (the rest will be ignored). If blank, all the types will be extracted |  |
| `--caselist` | Path to a caselist. The results will be saved relatively for each case |  |

Source: [cip_python/utils/geometry_topology_data_extract_slices.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/geometry_topology_data_extract_slices.py)

## interpolate_volume

Interpolates a CT with thick slices by registering each slice with the next one.

```bash
python -m cip_python.utils.interpolate_volume --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input image file |  |
| `-o` | Output image file |  |
| `-s` | Output spacing | `1` |

Source: [cip_python/utils/interpolate_volume.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/interpolate_volume.py)

## iodine_map_dicom_converter

Converts a DICOM iodine map to NRRD.

```bash
python -m cip_python.utils.iodine_map_dicom_converter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input dicom folder | required |
| `-ict` | Input CT (.nrrd) file | required |
| `-o` | Output full path to nrrd file | required |
| `-tmp` | Temp folder to save re-named dicom files | required |
| `--ff` (flag) | Flag to indicate that scan is feet first |  |

Source: [cip_python/utils/iodine_map_dicom_converter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/iodine_map_dicom_converter.py)

## isotropic_dicom_converter

Converts a DICOM series with uneven slices to an NRRD with even ones.

```bash
python -m cip_python.utils.isotropic_dicom_converter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--input_dicom_folder` | Input dicom folder | required |
| `-o`, `--output_file` | Output full path to nrrd file | required |

Source: [cip_python/utils/isotropic_dicom_converter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/isotropic_dicom_converter.py)

## locate_cardiac_gating_artifacts

Finds the slices with cardiac gating artifacts.

```bash
python -m cip_python.utils.locate_cardiac_gating_artifacts --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ict` | Input CT image to analyze. |  |
| `--olm` | Output CT image for artifacts removal. |  |
| `--th` | Threshold value for sensitivity. |  |
| `--invert` (flag) | Invert the output mask. |  |

Source: [cip_python/utils/locate_cardiac_gating_artifacts.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/locate_cardiac_gating_artifacts.py)

## median_filtering

Applies a median filter to an image.

```bash
python -m cip_python.utils.median_filtering --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--input_file` | Input image volume file | required |
| `-o`, `--output_file` | Output image volume file | required |
| `-r`, `--radius` | Median filter radius | `[1, 1, 1]` |

Source: [cip_python/utils/median_filtering.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/median_filtering.py)

## merge_particle_files

Joins several particle files into one.

```bash
python -m cip_python.utils.merge_particle_files --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i` | Input particle files to merge. Multiple values allowed. |  |
| `--o` | Output file name. |  |

Source: [cip_python/utils/merge_particle_files.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/merge_particle_files.py)

## query_dicom_directories

Writes the chosen tags of many DICOM folders to a file.

```bash
python -m cip_python.utils.query_dicom_directories --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--dirs_file` | File containing a list of DICOM directories to query. Each line should contain one full path to a given directory. The DICOM info will be printed to the specified output file. If no output file is specified, the info will be printed to the screen |  |
| `--out_file` | The output (.csv) file to write the results to |  |
| `--tags` | The names of the DICOM tags to qeury. If multiple tags are desired, specify them within quotes, separated by commas. |  |
| `--dicom_dir` | A DICOM directory in which to perform the query. The info will be printed to screen. |  |
| `--show_tags` (flag) | Print out a list of DICOM tags for reference. Note that the tags NumSlices and Directory are not DICOM tags, but they are available to the other inputs in this script as if they were. |  |

Source: [cip_python/utils/query_dicom_directories.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/query_dicom_directories.py)

## quick_airway_vessel_segmentation

Makes a mask of the lungs without airways and vessels.

```bash
python -m cip_python.utils.quick_airway_vessel_segmentation --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT filename. | required |
| `--in_partial` | Input partial lung labelmap filename. | required |
| `--out_mask` | Output mask filename. Extracted structures (vessels, airways) will have a value of 0. | required |
| `--temp_dir` | Directory to store the temp data. | required |
| `--structure_size` | Options are small, large, all (for small and large structures). | `all` |
| `--vesselness_th` | Vesselness thickness. | `0.38` |
| `--airwayness_th` | Airwayness thickness. | `0.5` |
| `--C_airway` | The C param is based on the image contrast and depends on the amount of noise. | `80` |
| `--C_vessel` | The C param is based on the image contrast and depends on the amount of noise. | `245` |
| `--extract_airways` (flag) | Set to True if we want to extract airways. Default: True. |  |
| `--extract_vessels` (flag) | Set to True if we want to extract airways. Default: False. |  |

Source: [cip_python/utils/quick_airway_vessel_segmentation.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/quick_airway_vessel_segmentation.py)

## read_geometrytopologypoint_write_dataframe

Converts the points of an XML file to a CSV table.

```bash
python -m cip_python.utils.read_geometrytopologypoint_write_dataframe --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--xml` | Input xml file |  |
| `--out_csv` | Output csv file. |  |

Source: [cip_python/utils/read_geometrytopologypoint_write_dataframe.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/read_geometrytopologypoint_write_dataframe.py)

## read_geometrytopologypoint_write_polydata

Converts the points of an XML file to VTK.

```bash
python -m cip_python.utils.read_geometrytopologypoint_write_polydata --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input xml file |  |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to extract points. If regions are not specified, all the regions will be extracted. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Should be specified as a common-separated list of string values indicating the desired types over which to extract points. If types are not specified, all the types will be extracted. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-o` | Output vtkPolyData file (.vtk) |  |

Source: [cip_python/utils/read_geometrytopologypoint_write_polydata.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/read_geometrytopologypoint_write_polydata.py)

## remap_lm

Changes regions, types or pairs of a label map.

```bash
python -m cip_python.utils.remap_lm --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_lm` | Input label map |  |
| `--out_lm` | Output label map |  |
| `--region_maps` | Chest region mappings. Should be specified as a common-separated list of string values indicating the desired mappings. The first string value is interpreted as the first from-region, the second string value is interpreted as the first to-region, the third string value is interpreted as the second from-region, etc. E.g.: LeftLung,WholeLung,RightLung,WholeLung will map all voxels having a chest region value of LeftLung or RightLung to a chest region value of WholeLung. Whatever type value is contained in those voxels will be preserved. |  |
| `--type_maps` | Chest type mappings. Should be specified as a common-separated list of string values indicating the desired mappings. The first string value is interpreted as the first from-type, the second string value is interpreted as the first to-type, the third string value is interpreted as the second from-type, etc. E.g.: Vessel,NormalParenchyma will map all voxels having a chest type value of Vessel to chest type value of NormalParenchym. Whatever type region is contained in those voxels will be preserved. |  |
| `--pair_maps` | Chest region-type pair mappings. Should be specified as a common-separated list of string values indicating the desired mappings. The first two string values are interpreted as the first from-pair, the second pair of string values are interpreted as the first to-pair, the third pair of string values are interpreted as the second from-pair, etc. E.g.: LeftLung,Vessel,WholeLung,UndefinedType will map all voxels having chest region-type pair values of LeftLung, Vessel to chest region-type values corresponding to WholeLung, UndefinedType. |  |

Source: [cip_python/utils/remap_lm.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/remap_lm.py)

## resample_image_to_reference

Resamples an image to the grid of another one.

```bash
python -m cip_python.utils.resample_image_to_reference --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` |  | required |
| `-o` |  | required |
| `--ref` |  | required |
| `--interpolator` | Values: `NearestNeighbor`, `Linear`, `BSpline`, `BSpline1`, `BSpline2`, `BSpline3`, `BSpline4`, `BSpline5`, `WelchWindowedSinc`, `HammingWindowedSinc`, `CosineWindowedSinc`, `BlackmanWindowedSinc`, `LanczosWindowSinc`. | `Linear` |

Source: [cip_python/utils/resample_image_to_reference.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/resample_image_to_reference.py)

## skeletonize_labelmap

Reduces a label map to its skeleton.

```bash
python -m cip_python.utils.skeletonize_labelmap --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i_lm` | Path to labelmap (.nrrd) | required |
| `--o` | Path to save skeletonized labelmap (.nrrd) | required |
| `--dilate` (flag) | Optional. Set to dilate skeletonized label |  |
| `--r` | Radius for dilation | `[1, 1, 1]` |

Source: [cip_python/utils/skeletonize_labelmap.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/skeletonize_labelmap.py)

## trachea_noise_estimation

Measures the noise of a CT in the air of the trachea.

```bash
python -m cip_python.utils.trachea_noise_estimation --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i_ct` | Path to CT image (.nrrd) | required |
| `--i_lm` | Path to lung labelmap (.nrrd) | required |
| `-o` | Path to save .csv file with mean, sigma, perc15, skewness, and kurtosis of the CT noise | required |
| `--cid` | Case ID | required |
| `-k` | Erosion kernel size | `5` |

Source: [cip_python/utils/trachea_noise_estimation.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/trachea_noise_estimation.py)

## vtk_not_empty

Checks if a VTK file has points.

```bash
python -m cip_python.utils.vtk_not_empty --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in` | Input file | required |

Source: [cip_python/utils/vtk_not_empty.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/vtk_not_empty.py)

## weighted_average_dual_energy_image

Blends the two images of a dual-energy CT.

```bash
python -m cip_python.utils.weighted_average_dual_energy_image --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--he` | Input high energy CT file (.nrrd) | required |
| `--le` | Input low energy CT file (.nrrd) | required |
| `--p` | Percentage to use for low dose image. Default: 0.6 | required |
| `--o` | Output file (.nrrd) | required |

Source: [cip_python/utils/weighted_average_dual_energy_image.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/utils/weighted_average_dual_energy_image.py)
