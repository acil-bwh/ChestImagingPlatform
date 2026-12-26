<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Segmentation programs

See [all the Python programs](python-tools.md).

## body_mask

Makes a mask of the body in a CT.

```bash
python -m cip_python.segmentation.body_mask --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--input_file` | Input image volume file (.nrrd) | required |
| `-o`, `--output_file` | Output body label map (.nrrd) | required |

Source: [cip_python/segmentation/body_mask.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/body_mask.py)

## chest_convex_hull

Computes the convex hull of the lungs in a label map.

```bash
python -m cip_python.segmentation.chest_convex_hull --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input whole lung label map file |  |
| `-o` | Convex hull output label map |  |

Source: [cip_python/segmentation/chest_convex_hull.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/chest_convex_hull.py)

## grid_segmenter

Divides a volume into a regular grid of patches.

```bash
python -m cip_python.segmentation.grid_segmenter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file. |  |
| `--out_seg` | Output grid segmentation |  |
| `--xsize` | x dimensions of each patch (optional) | `30` |
| `--ysize` | y dimensions of each patch (optional) | `30` |
| `--zoffset` | offset between consecutive slices of patches. This is essentially the z dimension of the patch (optional) | `10` |

Source: [cip_python/segmentation/grid_segmenter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/grid_segmenter.py)

## lung_splitter

Separates the left and right lungs, and optionally their thirds.

```bash
python -m cip_python.segmentation.lung_splitter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input label map |  |
| `-o` | Output label map |  |
| `-t` (flag) | Split in thirds |  |

Source: [cip_python/segmentation/lung_splitter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/lung_splitter.py)

## nodule_segmenter

Segments a nodule from a point of an XML file.

```bash
python -m cip_python.segmentation.nodule_segmenter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--xml` | XML file containing nodule information for the input ct. |  |
| `--n_lm` | Output nodule labelmap. |  |
| `--max_rad` | Maximum radius (mm) for the lesion. Recommended: 30 mm for humans and 3 mm for small animals | `30.0` |
| `--th` | Threshold value for nodule segmentation. All the voxels above the threshold will be considered nodule | `0.0` |
| `--n_id` | Nodule id to select from the xml for the segmentation | `0` |

Source: [cip_python/segmentation/nodule_segmenter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/nodule_segmenter.py)

## slic_segmenter

Divides a CT into superpixels with SLIC.

```bash
python -m cip_python.segmentation.slic_segmenter --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--out_lm` | Output SLIC segmentation |  |
| `--n_segments` | SLIC param. The (approximate) number of labels in the segmented output image. (optional) | `100` |
| `--compactness` | SLIC param. Balances color-space proximity and image-space proximity. Higher values give more weight to image-space. As compactness tends to infinity, superpixel shapes become square/cubic. (optional) | `10.0` |
| `--max_iter` | SLIC param. Maximum number of iterations of k-means. (optional) | `10` |
| `--sigma` | SLIC param. Width of Gaussian smoothing kernel for pre-processing for each dimension of the image. The same sigma is applied to each dimension in case of a scalar value. (optional) | `0.0` |
| `--spacing` | SLIC param. The voxel spacing along each image dimension. By default, slic assumes uniform spacing (same voxel resolution along z, y and x). This parameter controls the weights of the distances along z, y, and x during k-means clustering. (optional). |  |
| `--enforce_connectivity` (flag) | Whether the generated segments are connected or not |  |
| `--min_size_factor` | SLIC param. Proportion of the minimum segment size to be removed with respect to the supposed segment size `depth\*width\*height/n\_segments`(optional). | `0.5` |
| `--max_size_factor` | SLIC param. Proportion of the maximum connected segment size. A value of 3 works in most of the cases. (optional). | `3.0` |
| `--slic_zero` (flag) | Run SLIC-zero, the zero-parameter mode of SLIC. http://ivrgwww.epfl.ch/supplementary\_material/RK\_SLICSuperpixels/ |  |

Source: [cip_python/segmentation/slic_segmenter.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/slic_segmenter.py)

## split_into_thirds

Divides the lungs into upper, middle and lower thirds.

```bash
python -m cip_python.segmentation.split_into_thirds --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i` | Input labelmap file (.nrrd) | required |
| `--o` | Output labelmap file (.nrrd). If not declared, input labelmap is overwritten. |  |

Source: [cip_python/segmentation/split_into_thirds.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/segmentation/split_into_thirds.py)
