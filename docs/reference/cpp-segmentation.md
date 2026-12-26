<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Segmentation tools

See [all the C++ tools](cpp-tools.md).

## GenerateBinaryThinning3D

Reduces a binary mask to its skeleton.

This program generates a skeleton from a binary mask

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | Input binary mask |  |
| `-o`, `--out` | image, output | Output skeleton |  |

Source: [CommandLineTools/GenerateBinaryThinning3D](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateBinaryThinning3D)

## GenerateLesionSegmentation

Segments a lung nodule from seed points.

This program segmenta a nodular lesion for quantiative assesment

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | Input CT image |  |
| `-o`, `--out` | image, output | Output level set of the segmented nodule. The nodule boundary is set at the -0.5 level |  |
| `-f`, `--fulloutput` | flag | Resample the output levelset to match the input image. |  |
| `--seeds` | point, repeatable | Seed points on module (LPS coordinates) | `0,0,0` |
| `--maximumRadius` | float | Maximum radius of the lesion in mm. This can be used as an alternate way of specifiying the bounds. | `30.0` |
| `--ROI` | list of double | Bounds of the ROI if any: 6 parameters in LPS coordinates | `0,0,0,0,0,0` |
| `--outputROI` | flag | Output ROI |  |
| `--roiImage` | image, output | ROI Image |  |
| `--sigma` | list of float | Manually specify sigma. This is an array with 3 values in physical units. This defaults to the maximumsspacing in the dataset, if unspecified | `0,0,0` |
| `--partSolid` | flag | Specify whether the lesion is part-solid. Default solid lesion. |  |

Source: [CommandLineTools/GenerateLesionSegmentation](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateLesionSegmentation)

## GenerateOtsuLungCast

Makes a first rough mask of the lungs and airways with an Otsu threshold.

This program produces an Otsu lung cast. (Cast is meant to refer to it being a preliminary mask from which other masks are derived / molded). The program simply interfaces with the itkCIPOtsuLungCastImageFilter. Before invoking the filter, however, the user has the option to clip the intensity values of the input image. It's generally recommend to clip anything below -1024 or above 1024 to 1024.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ict` | image, input | Input CT image file name |  |
| `-o`, `--olm` | image, output | Output lung mask file name |  |
| `-l`, `--lowerClip` | integer | Lower clip value applied to input image before segmentation. Any value below the value specified with this flag will be replaced with the value specified by -r flag. | `-1024` |
| `-r`, `--lowerReplace` | integer | Lower replacement value applied to input image before segmentation. | `-1024` |
| `-u`, `--upperClip` | integer | Upper clip value applied to input image before segmentation.Any value above the value specified with this flag will be replaced with the value specified by the -R flag. If the -R flag is not used, a default value of 1024 will be used as the replacement value. | `1024` |
| `-R`, `--upperReplace` | integer | Upper replacement value applied to input image before segmentation. Any value above the value specified with this flag will replace the value specified using the -u flag. If no value is specified with the -u flag, the default of 1024 will be used. | `1024` |

Source: [CommandLineTools/GenerateOtsuLungCast](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateOtsuLungCast)

## GeneratePartialLungLabelMap

Segments the left and right lungs, their thirds and the airways of a CT. It is the first step of most analyses.

Segment a CT image into lung regions with an approximate aiway segmentation.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | CT image file name |  |
| `-o`, `--olm` | image, output | Output segmentation file name |  |
| `--hm` | image, input | Help mask file name. The helper mask is a crude lung segmentation that can be supplied to assist the segmentation for difficult cases. |  |
| `--lcv` | integer | Lower clip value applied to input image before segmentation. Everything below the clip value will be assigned the replacement value. | `-1024` |
| `--lrv` | integer | Lower replacement value applied to input image before segmentation. Everything below the clip value will be assigned the replacement value. | `-1024` |
| `--ucv` | integer | Upper clip value applied to input image before segmentation. Everything above the clip value will be assigned the replacement value. | `1024` |
| `--urv` | integer | Upper replacement value applied to input image before segmentation. Everything above the clip value will be assigned the replacement value. | `1024` |
| `--lsr` | integer | Radius used to split the left and right lungs. Large values lead to more aggressive splitting, and may slightly degrade the segmentation quality around the splitting region. | `1` |
| `--al` | integer | Lower intensity thresold for airways | `-1024` |
| `--au` | integer | Upper intensity thresold for airways | `-800` |
| `--av` | float | The maximum total volume of the airway tree segmentation in mm^3 | `30000` |
| `--ff` | flag | Indicates if scan is feet first. |  |

Source: [CommandLineTools/GeneratePartialLungLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GeneratePartialLungLabelMap)

## GenerateSimpleLungMask

Makes a simple mask of the lungs, without separating left and right.

Generate Simple Lung Mask

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | image, input | Input Chest CT volume |  |
| `-o`, `--output` | image, output | Output Lung Mask |  |
| `-l`, `--lowDose` | flag | Enable if this is a low dose-noisy scan | `true` |

Source: [CommandLineTools/GenerateSimpleLungMask](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateSimpleLungMask)

## SegmentLungAirways

Segments the airway tree from a seed point inside the trachea.

> **Note:** The output has the value 2 in the airways, not a complete chest label (`type * 256 + region`). The seed is in RAS coordinates, like in 3D Slicer.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-s`, `--seed` | point, repeatable | One single seed point in the trachea has to be specified for the region growing algorithm | `0,0,0` |
| `-i`, `--input` | image, input | Input volume to be filtered |  |
| `-o`, `--output` | image, output | Airway Label |  |
| `-k`, `--kernel` | string | Reconstruction kernel type used to reconstruct the input dataset. STANDARD - compatible with smooth recon kernels like B20f, B30f, B, C, FC10, FC12 and STD depending on the vendor LUNG - compatible with sharp recon kernels like B50f, B60f, D, FC50, FC52 and LUNG B70f - compatible with ultrasharp recon kernels. Values: `STANDARD`, `LUNG`, `B70f`. | `STANDARD` |
| `-r`, `--region` | string | Region to segment. Values: `WholeAirway`, `Trachea`, `RightAirway`, `LeftAirway`. | `WholeAirway` |

Source: [CommandLineTools/SegmentLungAirways](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/SegmentLungAirways)

## SegmentLungLobes

Divides the lungs into lobes from fissure points, fissure particles or fitted shape models.

This program reads a label map image (where the labels correspond to the conventions laid out cipChestConventions.h) as well as particles defining the lobe boundaries and produces a label map with the lung lobes identified. The input is assumed to have the left and right lungs uniquely labeled. The user can pass particles for the left lung only (left oblique fissure particles), right lung only (both right oblique and right horizontal fissure particles) or both. Thin plate splines are used to define the interpolation boundaries between the lobes. It is assumed that the input particles datasets are 'clean' in the sense that each particle corresponds to (or is very likely to correspond to) the fissure it represents.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ilm` | image, input | Input lung label map file name. Left and right lungs must be uniquely labeled. |  |
| `-o`, `--olm` | image, output | Output label map file name with the lung lobe segmented. |  |
| `--ilsm` | string | File name of shape model describing the boundary between the lobes in the left lung. |  |
| `--irsm` | string | File name of shape model describing the boundaries between the lobes in the right lung. |  |
| `--rhf` | point, repeatable | Fiducals along right horizontal fissure | `0,0,0` |
| `--rof` | point, repeatable | Fiducials along right oblique fissure | `0,0,0` |
| `--lof` | point, repeatable | Fiducials along left oblique fissure | `0,0,0` |
| `-c`, `--coordSytem` | string | Point coordinate system. RAS - Right-Anterior-Superior LPS - Left-Posterior-Superior Index - Image index coordinates. Values: `RAS`, `LPS`, `Index`. | `RAS` |
| `--lofp` | string | Left oblique particles file name. It's assumed that all particles are "highly likely" to represent the left oblique fissure (i.e. essentially no noise particles). An interpolating surface will be fit through these points to define the boundary between the lobes. |  |
| `--rofp` | string | Right oblique particles file name. It's assumed that all particles are "highly likely" to represent the right oblique fissure (i.e. essentially no noise particles). An interpolating surface will be fit through these points to define the boundary between the lobes. |  |
| `--rhfp` | string | Right horizontal particles file name. It's assumed that all particles are "highly likely" to represent the right horizontal fissure (i.e. essentially no noise particles). An interpolating surface will be fit through these points to define the boundary between the lobes. |  |
| `--irtp` | string | Region and type points file indicating a set of points that lying on the lobe boundaries. If specified, these points will be used in addition to any particle points supplied in order to form a full set of points along the lobe boundaries through which interpolating surfaces will be fit. |  |
| `-l`, `--lambda` | double | Thin plate spline smoothing parameter. | `0.1` |
| `--rms` | flag | Setting this flag will cause the mean of the right shape model to be used instead of the fit shape model. |  |
| `--lms` | flag | Setting this flag will cause the mean of the left shape model to be used instead of the fit shape model. |  |

Source: [CommandLineTools/SegmentLungLobes](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/SegmentLungLobes)

## SplitLeftLungRightLung

Separates the left and right lungs in the slices where they touch.

This program reads a label map and splits the left and right lungs so that they are uniquely labeled. If the input is already split, the output will be identical to the input.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ct` | image, input | "Input CT file name |  |
| `--lm` | image, input | "Input label map file name |  |
| `-o`, `--out` | image, output | "Output label map file name |  |
| `-t`, `--timeConst` | double | Exponential time constant | `-700` |
| `-c`, `--coefficient` | double | Exponential coefficient. | `200.0` |
| `-r`, `--rad` | integer | The radius to use when splitting. The larger the radius, the larger the cleaved split through the label map. | `1` |

Source: [CommandLineTools/SplitLeftLungRightLung](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/SplitLeftLungRightLung)
