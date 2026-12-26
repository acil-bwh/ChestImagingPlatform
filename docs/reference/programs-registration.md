<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Registration programs

See [all the Python programs](python-tools.md).

## affine_registration

Registers two images with a rigid, similarity or affine transform, in several resolutions.

```bash
python -m cip_python.registration.affine_registration --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--fixed` | Path to the fixed (reference) image | required |
| `--moving` | Path to the moving image | required |
| `--output_transform` | Path to save the resulting transformation |  |
| `--mask_fixed` | Path to the fixed image mask (optional) |  |
| `--mask_moving` | Path to the moving image mask (optional) |  |
| `--transform_type` | Transformation type to apply during registration. Values: `affine`, `rigid`, `similarity`, `scaling`, `rigidwithscaling`. | `affine` |
| `--metric` | Similarity metric to use: ncc (Normalized Cross Correlation), mse (Mean Squares), mmi (Matte's Mutual Information) or antsncc (ANTS Neighborhood Correlation). Values: `ncc`, `mse`, `mmi`, `antsncc`. | `ncc` |
| `--centering` (flag) | Center the images before processing. |  |
| `--use_mask_centering` (flag) | Use mask images for centering. |  |
| `--centering_type` | Values: `geometry`, `moments`. | `geometry` |
| `--scaling_from_mask` (flag) | Set an initial scaling factor along the z coordinate based on the mask volume ratio (optional). |  |
| `--scaling_factor` | Scale factor to apply to the mask volume ratio to define initial scaling (optional). | `0.4` |
| `--initial_transform` | Optional: Path to an initial transformation file. If provided, the optimization will start from this transform, and the final output transform will be relative to the original space (optional) |  |
| `--qc_image` | Path to qc image for registration result (optional) |  |
| `--report` | Path to a csv file containing the performnace metrics of the registration (optional) |  |
| `--cid_fixed` | CID of fixed image to save with performance metrics (optional). |  |
| `--cid_moving` | CID of moving image to save with performance metrics (optional). |  |
| `--inverse` (flag) | Perform registration in the inverse direction (i.e fixed image is moving and the other way around). However, deformation is provided as moving to fix) |  |
| `--lungpipeline` (flag) | Perform affine lung registration based on the predefined pipeline optimized for our worked. It requires lung masks for both fixed and moving images) |  |
| `--prefix_output_transform` | Prefix name for the output transformation when using the lung pipeline option |  |

Source: [cip_python/registration/affine_registration.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/registration/affine_registration.py)

## compute_strain_and_eigenmaps

Computes the strain of a deformation field and its eigenvalues.

```bash
python -m cip_python.registration.compute_strain_and_eigenmaps --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-df`, `--dense_field` | Dense deformation field |  |
| `-r`, `--ref` | Reference image |  |
| `-sp`, `--save_prefix` | Save prefix file |  |
| `-ss`, `--save_strain` (flag) | Save strain as numpy |  |
| `-t`, `--transforms` | List of transformations, for example \[Affine, FFD\] |  |
| `-sf`, `--strain_form` | Values: `lagragian`, `eulerian`, `infinitesimal`. | `infinitesimal` |

Source: [cip_python/registration/compute_strain_and_eigenmaps.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/registration/compute_strain_and_eigenmaps.py)

## resample_image

Resamples an image with a list of transforms.

```bash
python -m cip_python.registration.resample_image --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-r`, `--ref` | Reference image | required |
| `-m`, `--moving` | Moving image | required |
| `-o`, `--output` | Resampled moving image file | required |
| `-t`, `--transforms` | List of transformations, for example -t FFD Taffine or -t \[Taffine,1\] FFDinverse. \[T,1\] implements the inverse of the transformation. | required |
| `--interpolator` | Values: `NearestNeighbor`, `Linear`, `BSpline`, `BSpline1`, `BSpline2`, `BSpline3`, `BSpline4`, `BSpline5`, `WelchWindowedSinc`, `HammingWindowedSinc`, `CosineWindowedSinc`, `BlackmanWindowedSinc`, `LanczosWindowSinc`. | `Linear` |
| `-c`, `--correction` (flag) | Include intensity correction using the Jacobian |  |
| `-oc`, `--offset_correction` |  | `0` |

Source: [cip_python/registration/resample_image.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/registration/resample_image.py)

## tx2dfield

Joins a list of transforms into one deformation field.

```bash
python -m cip_python.registration.tx2dfield --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-r`, `--ref` | Reference image | required |
| `-s`, `--save` | Save file | required |
| `-t`, `--transforms` | List of transformations, for example \[Affine, FFD\] | required |

Source: [cip_python/registration/tx2dfield.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/registration/tx2dfield.py)
