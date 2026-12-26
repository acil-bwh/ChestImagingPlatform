<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Classification programs

See [all the Python programs](python-tools.md).

## apply_reader_labels

Adds the labels of the readers to a table of features.

```bash
python -m cip_python.classification.apply_reader_labels --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_seg` | Input segmentation file. This file is used to generate the mapping between the coordinates in the region-type locations file to the patch labels in the features file. Note that the same pathes (segmentation) volume must be used here as was used to generate the data in the features file |  |
| `--features` | Input features file. Once read, these features will be updated with the reader-assigned chest-region and chest-type labels contained in the region-type locations file. |  |
| `--ilocs` | Region-type locations file containing reader-assigned labels and corresponding image index coordinates. Either an index file or a points file must be specified. |  |
| `--plocs` | Region-type locations file containing reader-assigned labels and corresponding physical point coordinates. Either an index file or a points file must be specified. |  |
| `--labeled` | File name for output, labeled features file. |  |

Source: [cip_python/classification/apply_reader_labels.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/apply_reader_labels.py)

## classify_image_subtypes

Classifies the parenchyma of a CT into subtypes, such as emphysema or interstitial disease, with local histograms.

```bash
python -m cip_python.classification.classify_image_subtypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input nrrd CT file |  |
| `--in_lm` | Input nrrd mask file. The classification will only be computed in areas where the mask is \> 0. If lm is not included, the histogram will be computed everywhere. And every where inside the ct will be considered lung |  |
| `--in_distance` | Input distance nrrd file (distance to parenchymal wall). Generate one using ComputeDistanceMap command line tool. |  |
| `--out_label` | Output label file with the subtype classifications. |  |
| `--training_file` | File containing the feature vectors for the training data and associated labels. (HDF5) |  |
| `--n_neighbors` | Number of nearest neighbours. (optional) | `5` |
| `--lower_limit` | kernel density estimation lower histogram limit. (optional) | `-1024` |
| `--upper_limit` | kernel density estimation upper histogram limit. (optional) | `0` |
| `--dist_prop` | Proportion of the distance feature to be used in the knn | `0.075` |
| `--patch_size` | patch size in the x,y,z direction | `[10, 10, 10]` |
| `--feature_extent` | region size in the x direction over which the features will be estimated. The region will be centered at the patch center. | `[31, 31, 1]` |
| `--n_patches_perbatch` | Number of patches to execute at a time. This is relevant when multithreading, the higher the number, the less paralel calls are done (optional) | `10000` |
| `--high_density_label` | Label to use for patches whose mean value is above -250 | `1` |
| `--num_threads` | Number of threads in parallel. (optional) | `1` |
| `--hist_comparison` | distance metric for comparing histograms. (optional) | `l1_minkowski` |
| `--config_file` | Json file with configuration to drop classes. (optional) |  |

Source: [cip_python/classification/classify_image_subtypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/classify_image_subtypes.py)

## distance_feature_extractor

Extracts the mean distance to a structure for every patch.

```bash
python -m cip_python.classification.distance_feature_extractor --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_dist` | Input distance map file |  |
| `--in_lm` | Input mask file. The histogram will only be computed in areas where the mask is \> 0. If lm is not included, the histogram will be computed everywhere. |  |
| `--in_patches` | Input patch labels file. A label is defined for each corresponding CT voxel. A histogram will be computed for each patch label |  |
| `-r` | Chest region indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `-t` | Chest type indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `-p` | Chest region-type pair (comma-separated tuple) indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `--out_csv` | Output csv file with the features |  |
| `--in_csv` | Input csv file with the existing features. The distance features will be appended to this. |  |

Source: [cip_python/classification/distance_feature_extractor.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/distance_feature_extractor.py)

## distance_feature_extractor_from_xmlpoints

Extracts the mean distance to a structure around the points of an XML file.

```bash
python -m cip_python.classification.distance_feature_extractor_from_xmlpoints --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_dist` | Input distance map file |  |
| `--in_lm` | Input mask file. The histogram will only be computed in areas where the mask is \> 0. If lm is not included, the histogram will be computed everywhere. |  |
| `-r` | Chest region indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `-t` | Chest type indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `-p` | Chest region-type pair (comma-separated tuple) indicating what structure the distance map corresponds to. Note that either a region, or a type, or a region-type pair must be specified. |  |
| `--out_csv` | Output csv file with the features |  |
| `--in_xml` | xml input |  |
| `--x_extent` | x extent of each ROI in which the features will be computed. (optional) | `30` |
| `--y_extent` | y extent of each ROI in which the features will be computed. (optional) | `30` |
| `--z_extent` | z extent of each ROI in which the features will be computed. (optional) | `1` |
| `--in_csv` | Input csv file with the existing features. The distance features will be appended to this. |  |

Source: [cip_python/classification/distance_feature_extractor_from_xmlpoints.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/distance_feature_extractor_from_xmlpoints.py)

## kde_histogram_feature_extractor

Extracts the smooth intensity histogram of every patch.

```bash
python -m cip_python.classification.kde_histogram_feature_extractor --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--in_lm` | Input mask file. The histogram will only be computed in areas where the mask is \> 0. If lm is not included, the histogram will be computed everywhere. |  |
| `--in_patches` | Input patch labels file. A label is defined for each corresponding CT voxel. A histogram will be computed for each patch label |  |
| `--in_csv` | Input csv file with the existing features. The histogram features will be appended to this. |  |
| `--out_csv` | Output csv file with the features |  |
| `--lower_limit` | lower histogram limit. (optional) | `-1050` |
| `--upper_limit` | upper histogram limit. (optional) | `3050` |
| `--x_extent` | x extent of each ROI in which the features will be computed. (optional) | `31` |
| `--y_extent` | y extent of each ROI in which the features will be computed. (optional) | `31` |
| `--z_extent` | z extent of each ROI in which the features will be computed. (optional) | `1` |

Source: [cip_python/classification/kde_histogram_feature_extractor.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/kde_histogram_feature_extractor.py)

## kde_histogram_feature_extractor_from_xmlpoints

Extracts the smooth intensity histogram around the points of an XML file.

```bash
python -m cip_python.classification.kde_histogram_feature_extractor_from_xmlpoints --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--in_lm` | Input mask file. The histogram will only be computed in areas where the mask is \> 0. If lm is not included, the histogram will be computed everywhere. |  |
| `--in_xml` | Input xml File. Contains points around which ROIs will be created for computing the kde |  |
| `--out_csv` | Output csv file with the features |  |
| `--lower_limit` | lower histogram limit. (optional) | `-1050` |
| `--upper_limit` | upper histogram limit. (optional) | `3050` |
| `--x_extent` | x extent of each ROI in which the features will be computed. (optional) | `30` |
| `--y_extent` | y extent of each ROI in which the features will be computed. (optional) | `30` |
| `--z_extent` | z extent of each ROI in which the features will be computed. (optional) | `1` |

Source: [cip_python/classification/kde_histogram_feature_extractor_from_xmlpoints.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/kde_histogram_feature_extractor_from_xmlpoints.py)

## local_histogram_emphysema

Classifies emphysema subtypes with local histograms and the patches in `Resources/EmphysemaPatches.mat`.

```bash
python -m cip_python.classification.local_histogram_emphysema --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input image file |  |
| `-m` | Input mask file |  |
| `-p` | Patch size. Default=31 | `31` |
| `-s` | Offset between patches. Default=5 | `5` |
| `-o` | Output image file |  |
| `-t` | Number of threads in multiprocessing. Default=1 | `1` |
| `-z` | Offset along z direction. Default=2 | `2` |

Source: [cip_python/classification/local_histogram_emphysema.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/classification/local_histogram_emphysema.py)
