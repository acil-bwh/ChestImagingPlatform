<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Processing tools

See [all the C++ tools](cpp-tools.md).

## ComputeDistanceMap

Computes the distance in mm to the border of the labels, negative inside and positive outside.

> **Note:** Use `-p` for positive distances inside and negative ones outside.

This program computes a distance map from an input binary map. A donwsampling can be applied prior to the distance map computation to improve performance. The resulting distance map will by upsampled by the same amount before writing.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--labelMap` | image, input | Input label map file name |  |
| `-d`, `--distanceMap` | image, output | Output distance map file name |  |
| `-m`, `--method` | string | Method. Either Maurer or Danielsson. Values: `Maurer`, `Danielsson`. | `Maurer` |
| `-s`, `--downsample` | integer | Downsample factor. The input label map will be downsampled by the specified amount before the distance map is computed. The resulting distance map will then be scaled up by the same amount before writing. | `1` |
| `-p`, `--positive` | flag | Set this flag to indicate that the interior of the structure of interest should be assigned positive distance values. |  |
| `--squaredDistance` | flag | Set this flag to output the squared distance. |  |

Source: [CommandLineTools/ComputeDistanceMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeDistanceMap)

## ComputeFeatureStrength

Enhances vessels, airways or fissures with filters based on the Hessian, such as Frangi.

Compute the feature strength for an image. A feature can be a ridge line (vessel), valley line (airway), a ridge surface (fissure) or a valley surface

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inFileName` | image, input | Input CT file |  |
| `-o`, `--outFileName` | image, output | Output Strenght map file name |  |
| `--outScaleFileName` | image, output | Output Optimal scale file name |  |
| `--std` | list of double | Gaussian smoothing standard deviation. 1 value: sigma, 3 values: sigmaMin, sigmaMax, numberOfSteps |  |
| `--ssm` | integer | Sigma step method. Choose one of: 0 - Equispapced sigma steps, 1 - Logarithmic sigma steps. Values: `0`, `1`. | `1` |
| `--rescaleOff` | flag | Rescale the output in the range 0-1 |  |
| `--threads` | integer | Number of threads used. Default all (0) | `0` |
| `-m`, `--method` | string | Feature strength method. Frangi - Frangi method StrainEnergy - Strain energy method ModifiedKrissian - feature strength based on Krissian paper (only for line-like structures) Descoteaux - Descoteaux method (only for surface-like structures) FrangiXiao - Frangi-Xiao (only for surface-like structures) DescoteauxXiao - Descoteaux-Xiao (only for surface-like structures). Values: `Frangi`, `StrainEnergy`, `ModifiedKrissian`, `Descoteaux`, `FrangiXiao`, `DescoteauxXiao`. | `Frangi` |
| `-f`, `--feature` | string | Feature to extract. RidgeLine - Bright tubes. Vessel-like structures ValleyLine - Dark tubes. Airway-like structures RidgeSurface - Bright sheets. Fissure-like structures ValleySurface - Dark sheets. Cartilage-like structures. Values: `RidgeLine`, `ValleyLine`, `RidgeSurface`, `ValleySurface`. | `RidgeLine` |
| `--alpha` | double | alpha param: distinguish sheets from lines | `0.5` |
| `--beta` | double | beta param: blobness | `0.5` |
| `--C` | double | C param: noise leve | `500` |
| `--alphase` | double | alpha param in strain energy: brightness contrast | `0.25` |
| `--nu` | double | nu param in stain energy: structure strenght | `0` |
| `--kappa` | double | kappa param in strain energy: sharpness of vesselness function | `0.5` |
| `--betase` | double | beta param in strain energy: step edge supression | `0.1` |

Source: [CommandLineTools/ComputeFeatureStrength](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeFeatureStrength)

## ComputeFissureFeatureVectors

Computes the features that a fissure classifier uses, at given points.

This program generates a collection of feature vectors at point locations indicated by an input polydata file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ct` | image, input | Input CT file to be enhanced. |  |
| `--lm` | image, input | Input lung label map file name. This label map will be used to determine whether the feature vectors to compute are in the left or right lung. |  |
| `--vp` | string | Vessel particles to use for the enhancement. Particles are expected to be unfiltered (filtering is done internally for consistency with other data sets). |  |
| `--points` | string | Particles file indicating at what locations to compute the feature vectors. |  |
| `--rsm` | string | Right lung lobe boundaries shape model file name. The mean points of the shape model will be used to create thin plate spline surfaces. These surfaces will be used to compute certain features. A right shape model file OR a left shape model file (but not both) must be specified. |  |
| `--lsm` | string | Left lung lobe boundaries shape model file name. The mean points of the shape model will be used to create a thin plate spline surface. This surface will be used to compute certain features. A right shape model file OR a left shape model file (but not both) must be specified. |  |
| `--outt` | string, output | Comma-separated value (csv) file that will contain the true fissure feature vectors for each point location indicated by the input polydata file. |  |
| `--outf` | string, output | Comma-separated value (csv) file that will contain the false fissure feature vectors for each point location indicated by the input polydata file. |  |

Source: [CommandLineTools/ComputeFissureFeatureVectors](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeFissureFeatureVectors)

## CropLung

Crops a CT and its label map around the chosen regions and types.

Crop a CT lung volume for a specified region. This tools provides the cropped CT volume and optionally the cropped lung masked.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | Input CT file |  |
| `--ilm` | image, input | Label map file name |  |
| `--oct` | image, output | Output Cropped CT volume |  |
| `--olm` | image, output | Ouput label map volume |  |
| `--cipr` | list of string | Specify a region you want to crop (ex: WholeLung) |  |
| `--cipt` | list of string | Specify a type you want to crop (ex:Airway) |  |
| `--rpair` | list of string | Specify a region in a region type pair you want to crop. This flag should be used together with the typePair flag |  |
| `-w`, `--tpair` | list of string | Specify a type in a region type pair you want to crop. This flag should be used together with the regionPair flag |  |
| `-p`, `--padding` | list of integer | Specify padding along region/type x,y,z bounding box | `0,0,0` |
| `-m`, `--maskFlag` | integer | Set to 0 if you don't want the voxels outside the defined region-type to be set to a fixed value. Set to 1 otherwise (default=1) | `1` |
| `-v`, `--value` | integer | Value to set voxels outside the region that is cropped. (default=0) | `0` |

Source: [CommandLineTools/CropLung](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/CropLung)

## EnhanceFissuresInImage

Enhances the fissures of a CT with logistic regression classifiers.

This program enhances fissure image features using logistic regression classifiers.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--lm` | image, input | Input lung label map file name. Only CT voxels in the foreground region of this label map will be enhanced. |  |
| `--ct` | image, input | Input CT file to be enhanced. |  |
| `--out` | image, output | Output, fissure-enhanced CT file name. |  |
| `--rsm` | string | Right lung lobe boundaries shape model file name. The mean points of the shape model will be used to create thin plate spline surfaces. These surfaces will be used to compute certain features. A right shape model file OR a left shape model file (but not both) must be specified. |  |
| `--lsm` | string | Left lung lobe boundaries shape model file name. The mean points of the shape model will be used to create a thin plate spline surface. This surface will be used to compute certain features. A right shape model file OR a left shape model file (but not both) must be specified. |  |

Source: [CommandLineTools/EnhanceFissuresInImage](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/EnhanceFissuresInImage)

## ExtractChestLabelMap

Keeps only the chosen regions and types of a label map.

This program takes in a lung label map and producs a lung label map; it assumes the labeling conventions coded in cipConventions.h. The user specifies the regions and types he/she is interested in. All other regions/types are set to UndefinedType and UndefinedRegion. Given that regions are hierarchical, a region that is higher in the hierarchy will be preferred to one that is lower. E.g., if the user specifies both WholeLung and LeftSuperiorLobe, the region in the LeftSuperiorLobe will be defined as such, and WholeLung will be used elsewhere. Precedence will be as follows: types, regions, region-type pairs. In other words, if the user requests both LeftLung and Airway (not as a pair), then an Airway voxel in the LeftLung will be mapped to LeftLung in the output. If the user additionally requests the Airway, LeftLung pair, then the entire voxel will be preserved.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ilm` | image, input | Input label map file name |  |
| `-o`, `--olm` | image, output | Output label map file name |  |
| `-r`, `--regions` | list of string | Specify a chest region/regions name you want to extract (ex: LeftUpperLobe) |  |
| `-t`, `--types` | list of string | Specify a chest type/types name you want to extract (ex: Airway) |  |
| `-b`, `--regionPair` | list of string | Specify a region name in a region-type pair you want to extract |  |
| `-w`, `--typePair` | list of string | Specify a type name in a region-type pair you want to extract |  |

Source: [CommandLineTools/ExtractChestLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ExtractChestLabelMap)

## ExtractFissureBoundaryFromLobeMap

Marks the fissures in a label map of the lobes, as chest types.

Label fissures from a lobe segmentantion following the CIP Chest conventions. The output labelmap contains the input labelmap with the fissure information encoded as a chest type.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ilm` | image, input | Input CT file name |  |
| `-o`, `--olm` | image, output | Output CT file name |  |

Source: [CommandLineTools/ExtractFissureBoundaryFromLobeMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ExtractFissureBoundaryFromLobeMap)

## FilterConnectedComponents

Removes from a label map the connected components that are too small.

This program filters out connected components that are smaller than a set size. It reads a labelmap and regions and types. For each region / type or pair in the inclusion set (or each pair not in the exclusion set) , it first finds all the connected components having the corresponding label value. It then proceeds to remove labels for all connected components having a voxel number that is less than a user input threshold.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inFileName` | image, input | Input label map which we want to filter. |  |
| `-o`, `--outFileName` | image, output | Output filtered label map file name. |  |
| `-s`, `--sizeThreshold` | integer | Minimum number of voxels in the connected component. Connected componented with number of voxels below this value will be removed from the labelmap. | `1` |
| `--regionVecInclude` | list of integer | Specify a region in a region-type pair you want to include in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--typeVecInclude` | list of integer | Specify a region in a region-type pair you want to include in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--typePairVecInclude` | list of integer | Specify a type in a region type pair you want to include in the filtering process. This flag should be used together with the -regionPair flag. Cannot set both include and exclude criteria. |  |
| `--regionPairVecInclude` | list of integer | Specify a region in a region type pair you want to include in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--regionVecExclude` | list of integer | Specify a region in a region-type pair you want to exclude in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--typeVecExclude` | list of integer | Specify a region in a region-type pair you want to exclude in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--typePairVecExclude` | list of integer | Specify a type in a region type pair you want to exclude in the filtering process. This flag should be used together with the -regionPair flag. Cannot set both include and exclude criteria. |  |
| `--regionPairVecExclude` | list of integer | Specify a region in a region type pair you want to exclude in the filtering process. This flag should be used together with the -typePair flag. Cannot set both include and exclude criteria. |  |
| `--ax` | flag | Set if the connected components will be evaluted on one axial slice at a time. |  |
| `--cor` | flag | Set if the connected components will be evaluted on one coronal slice at a time. |  |
| `--sag` | flag | Set if the connected components will be evaluted on one saggital slice at a time. |  |
| `--vol` | flag | Set if the connected components will be evaluted on a volumetric basis. |  |

Source: [CommandLineTools/FilterConnectedComponents](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FilterConnectedComponents)

## GenerateAtlasConvexHull

Computes the convex hull of the left and right lung atlases.

his program reads atlas lung images and generates a convex hull image corresponding to them. It is assumed that the atlas exists as two separate atlases: one for the left lung and one for the right. It is also assumed that the the maximum value in each corresponds to a probability of 1 and the value 0 corresponds to a probability of 0. The algorithm proceeds by reading in the left atlas and thresholding according to a specified probability threhold (a float-valued quantity ranging from 0 to 1). The right atlas is read in and similarly thresholded. The union of the two images is created, and the resulting image is downsampled for faster processing. After downsampling, the convex hull is created. The convex hull is represented as a binary image (0 = background, 1 = foreground). The convex hull is upsampled so that it has the same extent as the original image, and it is then written to file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--leftAtlas` | image, input | Left lung atlas file name |  |
| `-r`, `--rightAtlas` | image, input | Right lung atlas file name |  |
| `-o`, `--output` | geometry, input | Output convex hull file name |  |
| `-n`, `--numRotations` | integer | Number of rotations. This quanity relates to the accuracy of the final convex hull. Increasing the number of rotations increases accuracy. If this quantity changes, so should the resolution degrees parameter (specified by the -dr flag). E.g. if number of rotations increases by a factor of two, degrees resolution should decrease by a factor of two. | `1` |
| `-d`, `--degrees` | float | Degrees resolution. This quanity relates to the accuracy of the final convex hull. Decreasing the degrees resolution increases accuracy. If this quantity changes, so should the number of rotations parameter (specified by the -nr flag). E.g. if number of rotations increases by a factor of two, degrees resolution should decrease by a factor of two | `45` |
| `-s`, `--sample` | float | Down sample factor | `1` |
| `-p`, `--probability` | float | Probability threshold in the interval \[0,1\]. This parameter controls the level at which the atlas is thresholded prior to convex hull creation | `0.5` |

Source: [CommandLineTools/GenerateAtlasConvexHull](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateAtlasConvexHull)

## GenerateDistanceMapFromLabelMap

Computes the distance map of one region or type of a label map.

> **Note:** In versions before December 2026, the options to choose a region or a type gave wrong results.

This program can be used to compute a distance map from an input label map (that adheres to the CIP label map conventions laid out in cipConventions.h). The user must specify which structure of interest the distance map should be computed with respect to by indicating the chest region and/or chest type. If the chest type is not specified, any voxel meeting the indicated chest type will be set to foreground and vice versa. The user also has the option of downsampling the label map prior to distance map computation, which should speed computation time. The resulting distance map will by upsampled by the same amount before writing.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--labelMap` | string | Input label map file name |  |
| `-d`, `--distanceMap` | string, output | Output distance map file name |  |
| `-s`, `--downsample` | double | Downsample factor. The input label map will be downsampled by the specified amount before the distance map is computed. The resulting distance map will then be scaled up by the same amount before writing. | `1.0` |
| `-r`, `--region` | integer | Specify the chest region of the object the distance map is to be computed with respect to. UNDEFINEDREGION by default | `0` |
| `-t`, `--type` | integer | Specify the chest type of the object the distance map is to be computed with respect to. UNDEFINEDTYPE by default | `0` |
| `-p`, `--interiorPositive` | flag | Set this flag to indicate that the interior of the structure of interest should be assigned positive distance values |  |

Source: [CommandLineTools/GenerateDistanceMapFromLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateDistanceMapFromLabelMap)

## GenerateImageSubVolumes

Divides a CT, and optionally its label map, into small volumes that contain labels.

This program accepts as input a CT image and a corresponding label map. It produces a collection of subvolumes of the CT image and (optionally) of the label map image. The user specifies the size of the sub-volume to extract and can optionally supply an overlap value (the amount of overlap between sub-volumes). Sub-volumes over a given region of the image will only be extracted provided that there is at least one foreground label map voxel in that region. The user only specifies an output prefix; each of the subvolumes written will have a numerical suffix attached to it.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--lm` | image, input | Label map file name |  |
| `-c`, `--ct` | image, input | CT file name |  |
| `--ctPre` | string | CT sub-volume file name prefix. Each sub-volume extracted will be written to file. The file name used will be this prefix plus a numerical identifier followed by the .nhdr file extension. |  |
| `--lmPre` | string | Label map sub-volume file name prefix. This is an optional argument and will have no effect unless the --wls flag is set to 1. Each sub-volume extracted will be written to file. The file name used will be this prefix plus a numerical identifier followed by the .nhdr file extension. |  |
| `--wls` | flag | Boolean flag to indicate whether label map sub-volumes should be written in addition to the CT sub-volumes. Default: False. |  |
| `-r`, `--roi` | integer | Length in voxels of sub-volume edge to extract. | `31` |
| `-o`, `--overlap` | integer | Length in voxels of overlap between sub-volume regions. | `0` |

Source: [CommandLineTools/GenerateImageSubVolumes](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateImageSubVolumes)

## GenerateLobeSurfaceModels

Builds shape models of the fissures for a case, from the atlas of training cases.

This program is used to generate fissure shape models based on a training set. The basic approach is as follows: a reference image is read and then registered to the label map for which the user wants to produce fissure models. Additionally, a set of training data is read in. These data sets consist of fissure indices and a transform file that indicates the mapping between the training data label map and the reference label map. Once the reference image is registered to the input image, the resulting transform in conjunction with the training data transform is used to map the training fissure points to the input image's coordinate frame. This is done repeatedly for all the training data sets. Once all the fissure points are in the coordinate frame of the input image, PCA is performed to get the mean and modes of the fissure points. This data is then printed to file. The output file format is as follows: the first line contains the origin of the input image. The second line contains the spacing of the input image. The third line indicates the number of modes, N. The fourth line is the mean vector. The entries are for the continuous index z-values of the control points. The next N lines contain the mode variances and a weight value. Upon generation of the shape model file, the weight value will be 0. Later in the lobe segmentation process, this value can be overwritten with a weight has been found by fitting to particles data. The next N lines are the modes themselves -- again, the modes represent the variation of the control points in the z-direction (the range of our TPS function). The length of each mode (and mean) vector is m, where m indicates the number of control points. Finally, the next m lines indicate the control point indices (the domain locations). Note that the z-value for these entries is 0. This is to emphasize that they are in the domain -- the x-y plane. Two shape model files can be saved: one for the left lung and one for the right lung. In the right lung PCA is performed over the right oblique and right horizontal surfaces taken together. In the corresponding saved file, the first half of the points represent the right oblique surface, and the second half of the points represent the right horizontal surface. Note that the right oblique and right horizontal surfaces share the same points in the domain.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ilm` | image, input | Input label map to serve as starting point for lung lobe segmentation .The level of lung segmentation 'grunularity' should be at the left lung right lung split level. In other words, a mask divided into thirds (left and right) will work fine, as will one for which only the left and right lung are labeled |  |
| `--irlm` | image, input | Reference image label map corresponding to the reference points. This is the image to which all other image data in the training set is registered to. |  |
| `--dir` | string | Directory containing resources needed to build the shape model. This directory is expected to contain a collection of file pairs: a transform file and a region and type points file. Each pair corresponds to a single case. The transform file indicates how to transform the case so that it aligns with a reference case and is expected to have the extension '\_TO\_10002K\_INSP\_STD\_BWH\_COPD\_transform.txt'. The region and type points file contains physical coordinates along the right horizontal, right oblique, and left oblique lobe boundaries. It is expected to have the extension '\_regionAndTypePoints.csv'. For a given pair the prefix is expected to be the same. |  |
| `--orsm` | file, output | Output right oblique and right horizontal shape model file name. The first half of the entries in the saved fill will correspond to the right oblique boundary surface. The second half of the entries will correspond to the right horizontal boundary surface. |  |
| `--olsm` | file, output | Output left lung shape model file name. This file will contain the shape model describing the boundary between the left upper and left lower lobes. |  |
| `--ot` | string | Output reference image to input label map transform file name. |  |
| `--max` | double | Maximum step length for registration | `1.0` |
| `--min` | double | Minimum step length for registration | `0.001` |
| `-t`, `--transScale` | double | Translation scale for affine registration | `0.001` |
| `-d`, `--down` | double | Downsample factor to apply before registration | `4.0` |
| `-n`, `--numIters` | integer | Number of iterations | `20` |

Source: [CommandLineTools/GenerateLobeSurfaceModels](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateLobeSurfaceModels)

## GenerateMedianFilteredImage

Applies a median filter to a CT.

Median Filter of a CT volume

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-r`, `--radius` | double | Median filter radius | `1.0` |
| `-i`, `--ict` | image, input | Input CT file name |  |
| `-o`, `--oct` | image, output | Output CT file name |  |
| `-d`, `--CTDirectory` | directory, input | Directory image series |  |

Source: [CommandLineTools/GenerateMedianFilteredImage](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateMedianFilteredImage)

## GenerateNLMFilteredImage

Reduces the noise of a CT with non-local means.

This module implements a fast version of the popular Non-Local Means filter for image denoising. The whole description of this version may be found in the following paper (please, cite it if you are willing to use this software): A. Tristan-Vega, V. Garcia Perez, S. Aja-Fenandez, and C.-F. Westin, "Efficient and Robust Nonlocal Means Denoising of MR Data Based on Salient Features Matching", Computer Methods and Programs in Biomedicine. 2011.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inputFile` | image, input | Input CT file name |  |
| `-o`, `--outputFile` | image, output | Output CT file name |  |
| `-d`, `--CTDirectory` | directory, input | Directory image series |  |
| `-s`, `--sigma` | double | Noise power. If it is underestimated, the algorithm fails to remove the noise. If it is overestimated, over-blurring is likely to occur. | `5.0` |
| `--rs` | list of integer | The algorithm search for similar voxels in a neighborhood of this radius (radii larger than 5,5,5 are very slow, and the results can be only marginally better. Small radii may fail to effectively remove the noise). | `3,3,3` |
| `--rc` | list of integer | Similarity between blocks is computed as the difference between mean values and gradients. These parameters are computed fitting a hyperplane with LS inside a neighborhood of this size | `1,1,1` |
| `--hp` | float | This parameter is related to noise; the larger the parameter, the more aggressive the filtering. Should be near 1, and only values between 0.8 and 1.2 are allowed | `1.0` |
| `--ps` | float | To accelerate computations, preselection is used: if the normalized difference is above this threshold, the voxel will be discarded (non used for average) | `2.0` |

Source: [CommandLineTools/GenerateNLMFilteredImage](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateNLMFilteredImage)

## GenerateStatisticsForAirwayGenerationLabeling

Was meant to compute the statistics used to label airway generations.

> **Note:** The computation is not implemented, so this tool stops with an error (exit code 2).

This program computes statistics needed as inputs to the LabelAirwayParticlesByGeneration program. It computes these statistics over (possibly) multiple, labeled input airway particles datasets. The user must specify information needed to construct the minimum spanning tree (which encodes topology over the particles). This information should be the same that is used for the LabelAirwayParticlesByGeneration program.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | list of string | Input particles file names. |  |
| `-r`, `--ref` | geometry, input | Specify a (labeled) reference particle dataset to compute statistics for emission probabilities. For each particle in this dataset, every other particle in the files specified with the -i flag will be considered. If the two particles have the same generation label and are within the distance specified by the --ed flag, then the scale difference, angle, and distance between the particles will be computed and used to compute the class conditional probabilities for that generation. This is an optional argument. Note that if it is specified, the same file should not also appear as an input specified with the -i flag. |  |
| `-e` | file, output | csv file in which to write the computed emission probability statistics. |  |
| `--ntp` | file, output | csv file in which to write the computed transition probability scale and angle statics. |  |
| `--tp` | file, output | csv file in which to write the transition probabilities. The output will be an 11x11 matrix. The rows indicate the 'from' generation and the columns represent the 'to' generation. The probabilities are computed simply by counting the number of times a given transition occurs and then normalizing. |  |
| `-d`, `--distThresh` | double | Particle distance threshold for constructing minimum spanning tree. Particles further apart than this distance will not have an edge placed between them in the weighted graph passed to the min spanning tree algorithm | `20.0` |
| `--ed` | double | The radius of the epsilon ball used when considering if a particle should be considered for computing the class-conditional emission probabilities. Only necessary if a reference particle dataset is specified with the --ed flag. | `20.0` |

Source: [CommandLineTools/GenerateStatisticsForAirwayGenerationLabeling](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateStatisticsForAirwayGenerationLabeling)

## GraphCutsOptimization

Solves a labeling problem with graph cuts.

Compute GraphCut Optimization.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--out` | string, output | String for output file (.txt) |  |
| `--adj` | string | Specify the txt file containing the adjacency matrix to compute GC |  |
| `--source` | string | Txt file with w\_source vector containing artery probabilities |  |
| `--sink` | string | Txt file with wW\_sink vector containing vein probabilities |  |
| `--m` | string | Specify method to compute GC (Swap/Expansion). Values: `Swap`, `Expansion`. | `Swap` |

Source: [CommandLineTools/GraphCutsOptimization](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GraphCutsOptimization)

## LabelMapFromRegionAndTypePoints

Makes a label map from a file of region and type points.

Reads a region and types points file and creates a label map of the labels at the specified coordinates using the CIP labeling conventions.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--i` | image, input | Input CT file. Either an input CT file or an input label map must be specified in order to acquire the size, spacing, and origin information needed to create |  |
| `--l` | image, input | Label map file name. Either an input CT file or an input label map must be specified in order to acquire the size, spacing, and origin information needed to create. |  |
| `--r` | string | Region and type points file from which to create the label map. |  |
| `--o` | image, output | Output label map file name. |  |

Source: [CommandLineTools/LabelMapFromRegionAndTypePoints](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/LabelMapFromRegionAndTypePoints)

## PerformMorphological

Dilates, erodes, opens or closes the regions and types of a label map.

This program performs morphological operations such as dilation , erosion, opening and closing.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ilm` | image, input | Input label map file name. |  |
| `-o`, `--olm` | image, output | Output label map file name. |  |
| `--cl` | flag | If specified, morphological closing will be performed. Default: False. Only one morphological operation can be specified. Operations are considered in the following order: dilate, erode, open, close. E.g., if dilation is specified, only it will be performed regardless of whether the other operations have requested. |  |
| `-d`, `--dilate` | flag | If specified, morphological dilation will be performed. Default: False. Only one morphological operation can be specified. Operations are considered in the following order: dilate, erode, open, close. E.g., if dilation is specified, only it will be performed regardless of whether the other operations have requested. |  |
| `-e`, `--erode` | flag | If specified, morphological erosion will be performed. Default: False. Only one morphological operation can be specified. Operations are considered in the following order: dilate, erode, open, close. E.g., if dilation is specified, only it will be performed regardless of whether the other operations have requested. |  |
| `--op` | flag | If specified, morphological opening will be performed. Default: False. Only one morphological operation can be specified. Operations are considered in the following order: dilate, erode, open, close. E.g., if dilation is specified, only it will be performed regardless of whether the other operations have requested. |  |
| `--radx` | integer | Radius of morphology kernel in the x-direction. | `1` |
| `--rady` | integer | Radius of morphology kernel in the y-direction. | `1` |
| `--radz` | integer | Radius of morphology kernel in the xzdirection. | `1` |
| `-r`, `--region` | list of string | Users must specify chest-region chest-type pairs. Only labels corresponding to the pairs will be operated on. Use this flag to specify the string indicator of the chest region of a given pair. Each time this flag is used, the -t or --type flag should also be used to specify the corresponding type |  |
| `-t`, `--type` | list of string | Users must specify chest-region chest-type pairs; only labels corresponding to the pairs will be operated on. Use this flag to specify the string indicator of the chest type of a given pair. Each time this flag is used, the -r or --region flag should also be used to specify the corresponding region |  |
| `-a`, `--all` | flag | If specified, all chest-region chest-type pairs present in the input label map will be processed. Any region-type pairs specified using the -r (--region) and -t (--type) flags will be ignored. (0 by default). |  |

Source: [CommandLineTools/PerformMorphological](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/PerformMorphological)

## ResampleCT

Resamples a CT with one or several transforms and linear interpolation.

This program resamples a CT image using one or more transforms (read from files)

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | CT file name to resample |  |
| `-t`, `--itx` | list of string | Input transform file name(s). The last transform entered will be applied first |  |
| `--oct` | image, input | Resampled label map (output) file name |  |
| `--destct` | image, input | Label map file name to resampDestinatin file name. This should be a header file that contains the necessary information (image spacing, origin, and size) for the resampling process. |  |
| `--invertTransformation` | flag | Uses the inverse transformation if set to True. Default: False. |  |
| `--dim` | integer | Dimension of the image being resampled. | `3` |

Source: [CommandLineTools/ResampleCT](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ResampleCT)

## ResampleLabelMap

Resamples a label map with one or several transforms and the nearest value.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--labelMapFile` | image, input | Label map file name to resample |  |
| `-t`, `--inputTransform` | list of string | Input transform file name(s). The last transform entered will be applied first |  |
| `-r`, `--resampledFile` | image, output | Resampled label map (output) file name |  |
| `-d`, `--destinationFile` | image, input | Label map file name to resampDestinatin file name. This should be a header file that contains the necessary information (image spacing, origin, and size) for the resampling process. |  |
| `-f`, `--invertTransformation` | flag | Uses the inverse transformation if set to True. Default: False. |  |
| `-m`, `--dimension` | integer | Dimension of the image being resampled. Default: 3. | `3` |

Source: [CommandLineTools/ResampleLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ResampleLabelMap)

## RescaleLabelMap

Changes the size of a label map by a factor.

This program rescales (either upsamples or downsamples) a label map by a specified amount

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | Label map file name to resample |  |
| `-o`, `--out` | image, output | Rescaled label map (output) file name |  |
| `--up` | integer | Up-scale factor | `1` |
| `--down` | integer | Down-scale factor | `1` |
| `-d`, `--dim` | integer | Dimension of the image being rescaled. Default: 3. | `3` |

Source: [CommandLineTools/RescaleLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RescaleLabelMap)
