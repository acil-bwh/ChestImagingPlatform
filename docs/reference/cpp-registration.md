<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Registration tools

See [all the C++ tools](cpp-tools.md).

## ComputeStrainFromDeformationField

Computes the eigenvalues of the strain tensor of a deformation field.

This module computes a the strain tensor eigenvalues from a deformation field.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inputDeformation` | transform, input | Input Deformation field file name |  |
| `--outputL1` | image, output | Output first (smallest) strain tensor eigenvalue |  |
| `--outputL2` | image, output | Output second (middle) strain tensor eigenvalue |  |
| `--outputL3` | image, output | Output thrid (largest) strain tensor eigenvalue |  |
| `-t`, `--straintype` | string | Type of strain tensor (symmetric second order tensor) Lagrangian - Green-Lagrangian definition that tracks a material point Almansi - Eulerian-Almansi definition that tracks a spatial point Infinitesimal- feature strength based on Krissian paper (only for line-like structures). Values: `Lagrangian`, `Almansi`, `Infinitesimal`. | `Lagrangian` |
| `--deformationTensor` | flag | Computes the deformation tensor instead of strain. |  |

Source: [CommandLineTools/ComputeStrainFromDeformationField](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeStrainFromDeformationField)

## FitBSplineToDeformationField

Fits a B-spline transform to a deformation field.

This module fits a Bspline transformation to a non-linear displacement field.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inputDeformation` | transform, input | Input Deformation field file name |  |
| `-o`, `--outputBSpline` | transform, output | Output Bspline transfomration (.tfm) |  |
| `-n`, `--nnodes` | integer | Number of nodes for the BSpline. | `50` |

Source: [CommandLineTools/FitBSplineToDeformationField](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FitBSplineToDeformationField)

## RegisterCT

Finds the affine transform that aligns two CT images.

> **Note:** The options of the optimizer have no effect.

This program registers a moving CT image to a fixed CT image with an affine transform. The registration can be limited to the regions and types of a label map. It writes the transform and, optionally, the resampled CT image.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--fct` | image, input | fixed Image File Name |  |
| `--mct` | image, input | moving Image FileName |  |
| `--otx` | transform, output | Output transform file name |  |
| `--oct` | image, output | output Resampled CT FileName |  |
| `--mlm` | image, input | moving LabelMap FileName |  |
| `--movingImageID` | string | Moving Image subject ID. If not specified, the subject ID will be automatically extracted from the file path |  |
| `--fixedImageID` | string | Fixed Image subject ID. If not specified, the subject ID will be automatically extracted from the file path |  |
| `--registrationID` | string | unique Id for the registration process. |  |
| `-d`, `--degrees` | float | downsampleFactor | `1.0` |
| `--max` | float | maxStepLength | `1.0` |
| `--min` | float | minStepLength | `0.001` |
| `--numberOfIterations` | integer | Number of iterations. | `20` |
| `--translationScale` | float | translationScale | `0.001` |
| `--ciprVec` | list of integer | Specify a region in a region-type pair you want to crop. This flag should be used together with the -typePair flag |  |
| `--typeVec` | list of integer | Specify a region in a region-type pair you want to crop. This flag should be used together with the -typePair flag |  |
| `--typePairVec` | list of integer | Specify a type in a region type pair you want to crop. This flag should be used together with the egionPair flag |  |
| `--regionPairVec` | list of integer | Specify a region in a region type pair you want to crop. This flag should be used together with the -typePair flag |  |
| `--dim` | integer | Dimension of the image being resampled. Default: 3. | `3` |

Source: [CommandLineTools/RegisterCT](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RegisterCT)

## RegisterLabelMaps

Finds the affine transform that aligns two label maps.

This program Registers an input label map to a target label map. It takes as input the 2 label maps and generates either a transform file or outputs the values of the transformation matrix and header information to a file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--flm` | image, input | fixed Labelmap File Name |  |
| `--mlm` | image, input | moving Labelmap FileName |  |
| `--olm` | image, output | Output Resampled label map file name |  |
| `-t`, `--otx` | transform, output | Output transform file name |  |
| `--movingImageID` | string | Moving Image subject ID. If not specified, the subject ID will be automatically extracted from the file path |  |
| `--fixedImageID` | string | Fixed Image subject ID. If not specified, the subject ID will be automatically extracted from the file path |  |
| `--registrationID` | string | unique Id for the registration process. |  |
| `--down` | float | downsampleFactor | `1.0` |
| `--max` | float | maxStepLength | `1.0` |
| `--min` | float | minStepLength | `0.001` |
| `-n`, `--numberOfIterations` | integer | Number of iterations. | `20` |
| `--translationScale` | float | translationScale | `0.001` |
| `-d`, `--dim` | integer | Dimension of the image being resampled. Default: 3. | `3` |

Source: [CommandLineTools/RegisterLabelMaps](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RegisterLabelMaps)

## RegisterLungAtlas

Aligns the convex hull of a lung atlas with the ribs of a CT.

This program is used to register a lung atlas convex hull mesh to the bones (ribs) in CT image. It used the iterativeclosest point algorithm with an affine transform to perform the registration. The input CT image is thresholded at a specified level: all voxels (physical points) above the threshold are added to the target point set. We assume that the ribs will be the bony objects that the mesh points will attract to. The final transform is written to file for image resampling using other tools.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-c`, `--ct` | image, input | CT file name |  |
| `-m`, `--mesh` | geometry, input | Convex hull mesh file name |  |
| `-o`, `--trans` | string | Output transform file name |  |
| `-b`, `--bone` | integer | Threshold value for bone. Any voxel having HU intensity greater than or equal to this value will be considered bone and will be added to the fixed point set. | `600` |
| `-i`, `--iterations` | integer | Number of iterations | `200` |

Source: [CommandLineTools/RegisterLungAtlas](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RegisterLungAtlas)
