<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Quantification tools

See [all the C++ tools](cpp-tools.md).

## ComputeAirwayWallFromImages

Measures the airway wall in images that are perpendicular to an airway, and writes a CSV.

This program extract the airway wall and computes multiple airway wall metrics from an airway image array using multiple approaches. The output is csv files with the metrics for each image slice along the z-axis.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | image, input | Input airway image file name |  |
| `-o`, `--output` | file, output | Output csv file name |  |
| `-m` | string | Method used for the wall computation. FWHM - Full Width at a Half Maximum ZC - Zero Crossing of the second order derivative PC - Phase Congruency Phase congruency is the recommended one. Values: `FWHM`, `ZC`, `PC`. | `PC` |
| `-n`, `--numberOfRays` | integer | Number of rays to cast from the airway lumen center to compute the airway wall | `30` |
| `--wth` | integer | Wall constrast threshold at the candidate edge point to qualify (positive value). | `150` |
| `--gth` | double | Gradient threshold at the candidate edge point to qualify. | `100` |
| `--pcth` | double | Phase congruency value threshold at the candidate edge point to qualify. | `0.6` |
| `--stdFactor` | double | Factor of the std that will be allowed. This factor can be used to reject wall detections that are outlier. Reducing the factor will less variance arond the mean value. | `2` |
| `--largeAirways` | flag | Adjust parameters to measure large airways (main bronchi and trachea). |  |
| `--save` | flag | Save airway images (one per particle) for quality control purposes. |  |
| `--saveDir` | directory, output | Directory to save airway images |  |
| `--airwayPrefix` | string | Prefix for airway image file. | `airwaySlice` |

Source: [CommandLineTools/ComputeAirwayWallFromImages](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeAirwayWallFromImages)

## ComputeCrossSectionalArea

Computes the axial area of every region and type of a label map.

This program can be used to compute cross sectional areas of structures in the input label map image. The cross-sectional area is computed with respect to the axial plane. The algorithm proceeds by tallying all voxels of various types in the label map. The tally for each entity is then multiplied by the in-plane (axial) spacing value to give the cross sectional areas. Quantities are printed to std out.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inputFile` | image, input | e |  |
| `-o`, `--outputFile` | string, output | Output CSV file |  |

Source: [CommandLineTools/ComputeCrossSectionalArea](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeCrossSectionalArea)

## ComputeIntensityStatistics

Prints the mean, standard deviation, minimum, maximum and median intensity of every region and type.

This program is used to compute intensity statistics for chest-region chest-type pairs. For every pair present in the input label map, the mean, min, max, median, and standard deviation are computed. The results are printed to the command line.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--labelMapFileName` | image, input | Input label map file name |  |
| `-c`, `--ctFileName` | image, input | Input CT file name |  |
| `-o`, `--output` | string, output | Output CSV file |  |

Source: [CommandLineTools/ComputeIntensityStatistics](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeIntensityStatistics)

## EvaluateLungLobeSegmentationResults

Compares a lobe segmentation with a reference: Dice scores, and distances from the fissures to reference points.

> **Note:** The surface distances of the versions built between November 2014 and December 2026 are not reliable. The Dice scores are correct.

This program evaluates a lung lobe segmentation. It computes the Dice score of each lobe when an automatic and a ground truth label map are given, and the distances between the ground truth fissure points and the lobe boundary surfaces, which are given as particles or as shape models.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--gtLabelMap` | image, input | Ground truth lung lobe label map used to compute Dice scores. Specifying has no effect if the automatic lung lobe label map is not also specified (with the --autoLabelMap flag)"; std::string autoLabelMapFileNameDesc = "Automatic lung lobe label map used to compute Dice scores. Specifying has no effect if the ground truth lobe label map is not also specified (with the --gtLabelMap flag) |  |
| `--autoLabelMap` | image, input | NA |  |
| `-i` | file, input | Region and type points file name. If specified, the ground truth lobe boundary surfaces will be computed with respect to the fissure points indicated in this file. Point-wise surface descrepancies between the ground truth surface and the automaticly segmented lobe surfaces will be computed with the points specified in this file. Additionally, full surface discrepancy measures will also be computed. |  |
| `--lo` | geometry, input | NA |  |
| `--ro` | geometry, input | NA |  |
| `--rh` | geometry, input | NA |  |
| `--loGT` | geometry, input | NA |  |
| `--roGT` | geometry, input | NA |  |
| `--rhGT` | geometry, input | NA |  |

Source: [CommandLineTools/EvaluateLungLobeSegmentationResults](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/EvaluateLungLobeSegmentationResults)

## GenerateParenchymaPhenotypes

Computes regional histograms and parenchyma phenotypes. `cip_python` computes more phenotypes, see [phenotypes](../phenotypes.md).

This program is used to compute regional histograms and typical parenchyma phenotypes for emphysema assessment and other parenchymal abnormalities.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-c`, `--ic` | image, input | Input CT file name |  |
| `-p`, `--ipl` | image, input | Input partial lung label map file name |  |
| `-l`, `--ill` | image, input | Input lung lobe label map file name |  |
| `--oh` | file, output | Output histogram file name |  |
| `--op` | file, output | Output phenotypes file name |  |
| `--min` | integer | Value at low end of histogram. | `-1024` |
| `--max` | integer | Value at high end of histogram. | `1024` |

Source: [CommandLineTools/GenerateParenchymaPhenotypes](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateParenchymaPhenotypes)

## GetTransformationKappa

Computes the kappa overlap between two label maps after a transform.

This program computes the overlap (kappa) between a fixed label map and a moving label map after a transformation is applied to the moving one. It writes the result to an xml file if one is specified.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--fct` | image, input | fixed CT File Name |  |
| `--mct` | image, input | moving CT FileName |  |
| `-t`, `--itx` | list of string | Input transform file name(s). The last transform entered will be applied first |  |
| `-f`, `--flm` | image, input | fixed Image File Name |  |
| `-m`, `--mlm` | image, input | moving LabelMap FileName. The similarity measure will only be computed inside the labelmap region. |  |
| `-x`, `--oxml` | file, output | The name of the output xml file. If not specified, no xml file will be output. |  |
| `-s`, `--movingImageID` | string | Moving Image subject ID. If not specified, the subject ID will be null. |  |
| `-u`, `--fixedImageID` | string | Fixed Image subject ID. If not specified, the subject ID will be null. |  |
| `--invertTransformations` | list of integer | Uses the inverse transformation for each transformation index specified (comma separated). Default: null (all transformations non-inverted). |  |
| `--dimension` | integer | Dimension of the image being resampled. Default: 3. | `3` |

Source: [CommandLineTools/GetTransformationKappa](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GetTransformationKappa)

## GetTransformationKappa2D

Computes the kappa overlap between two 2D label maps after a transform.

This program computes the overlap (kappa) between a fixed 2D label map and a moving 2D label map after a transformation is applied to the moving one. It writes the result to an xml file if one is specified.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-g`, `--fixedCTFileName` | image, input | fixed CT File Name |  |
| `-a`, `--movingCTFileName` | image, input | moving CT FileName |  |
| `-q`, `--inputTransform` | list of string | Input transform file name(s). The last transform entered will be applied first |  |
| `-f`, `--fixedLabelMapFileName` | image, input | fixed Image File Name |  |
| `-m`, `--movingLabelMapFileName` | image, input | moving LabelMap FileName. The similarity measure will only be computed inside the labelmap region. |  |
| `-e`, `--outputXMLFile` | file, output | The name of the output xml file. If not specified, no xml file will be output. |  |
| `-v`, `--SimilarityMetric` | string | Similarity metric to be used. Choice between: MI (for mutual information), NMI (for normalized mutual information), and mean squares (msqr), NormalizedCorrelationImageToImageMetric (nc), gradient difference (gd). Default: MI | `MI` |
| `-s`, `--movingImageID` | string | Moving Image subject ID. If not specified, the subject ID will be null. |  |
| `-u`, `--fixedImageID` | string | Fixed Image subject ID. If not specified, the subject ID will be null. |  |
| `--invertTransformations` | list of integer | Uses the inverse transformation for each transformation index specified (comma separated). Default: null (all transformations non-inverted). |  |

Source: [CommandLineTools/GetTransformationKappa2D](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GetTransformationKappa2D)

## GetTransformationSimilarityMetric

Computes the similarity of two CT images after a transform: mutual information, normalized mutual information or mean squares.

This program calculates a similarity measure between 2 CT images in a region specified by a label map. It takes as input the 2 CT images and their corresponding label maps, and a transformation file, and appends the values of the similarity metric to an existing xml file if one is provided.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--fct` | image, input | fixed CT File Name |  |
| `--mct` | image, input | moving CT FileName |  |
| `--itx` | list of string | Input transform file name(s). The last transform entered will be applied first |  |
| `--flm` | image, input | fixed labelmap File Name, will be used as mask |  |
| `--movingLabelMapFileName` | image, input | moving LabelMap FileName. The similarity measure will only be computed inside the labelmap region. |  |
| `--oxml` | file, output | The name of the output xml file. If not specified, no xml file will be output. |  |
| `--SimilarityMetric` | string | Similarity metric to be used. Choice between: MI (for mutual information), NMI (for normalized mutual information), and mean squares (msqr), NormalizedCorrelationImageToImageMetric (nc), gradient difference (gd). Default: MI | `MI` |
| `--movingImageID` | string | Moving Image subject ID. If not specified, the subject ID will be null. |  |
| `--fixedImageID` | string | Fixed Image subject ID. If not specified, the subject ID will be null. |  |
| `--inverttx` | list of integer | Uses the inverse transformation for each transformation index specified (comma separated). Default: null (all transformations non-inverted). |  |
| `--dim` | integer | Dimension of the image being resampled. Default: 3. | `3` |

Source: [CommandLineTools/GetTransformationSimilarityMetric](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GetTransformationSimilarityMetric)
