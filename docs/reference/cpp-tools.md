<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# C++ command line tools

The build creates 81 tools. Every tool shows its options with `--help`, and its description in XML with `--xml`, which is how 3D Slicer loads it.

File names of images can have any format that ITK reads, and NRRD (`.nrrd`) is the usual one. In the options that are a list, separate the values with commas. A repeatable option is written once for each value.

## Segmentation tools

| Tool | What it does |
| --- | --- |
| [GenerateBinaryThinning3D](cpp-segmentation.md#generatebinarythinning3d) | Reduces a binary mask to its skeleton. |
| [GenerateLesionSegmentation](cpp-segmentation.md#generatelesionsegmentation) | Segments a lung nodule from seed points. |
| [GenerateOtsuLungCast](cpp-segmentation.md#generateotsulungcast) | Makes a first rough mask of the lungs and airways with an Otsu threshold. |
| [GeneratePartialLungLabelMap](cpp-segmentation.md#generatepartiallunglabelmap) | Segments the left and right lungs, their thirds and the airways of a CT. It is the first step of most analyses. |
| [GenerateSimpleLungMask](cpp-segmentation.md#generatesimplelungmask) | Makes a simple mask of the lungs, without separating left and right. |
| [SegmentLungAirways](cpp-segmentation.md#segmentlungairways) | Segments the airway tree from a seed point inside the trachea. |
| [SegmentLungLobes](cpp-segmentation.md#segmentlunglobes) | Divides the lungs into lobes from fissure points, fissure particles or fitted shape models. |
| [SplitLeftLungRightLung](cpp-segmentation.md#splitleftlungrightlung) | Separates the left and right lungs in the slices where they touch. |

## Processing tools

| Tool | What it does |
| --- | --- |
| [ComputeDistanceMap](cpp-processing.md#computedistancemap) | Computes the distance in mm to the border of the labels, negative inside and positive outside. |
| [ComputeFeatureStrength](cpp-processing.md#computefeaturestrength) | Enhances vessels, airways or fissures with filters based on the Hessian, such as Frangi. |
| [ComputeFissureFeatureVectors](cpp-processing.md#computefissurefeaturevectors) | Computes the features that a fissure classifier uses, at given points. |
| [CropLung](cpp-processing.md#croplung) | Crops a CT and its label map around the chosen regions and types. |
| [EnhanceFissuresInImage](cpp-processing.md#enhancefissuresinimage) | Enhances the fissures of a CT with logistic regression classifiers. |
| [ExtractChestLabelMap](cpp-processing.md#extractchestlabelmap) | Keeps only the chosen regions and types of a label map. |
| [ExtractFissureBoundaryFromLobeMap](cpp-processing.md#extractfissureboundaryfromlobemap) | Marks the fissures in a label map of the lobes, as chest types. |
| [FilterConnectedComponents](cpp-processing.md#filterconnectedcomponents) | Removes from a label map the connected components that are too small. |
| [GenerateAtlasConvexHull](cpp-processing.md#generateatlasconvexhull) | Computes the convex hull of the left and right lung atlases. |
| [GenerateDistanceMapFromLabelMap](cpp-processing.md#generatedistancemapfromlabelmap) | Computes the distance map of one region or type of a label map. |
| [GenerateImageSubVolumes](cpp-processing.md#generateimagesubvolumes) | Divides a CT, and optionally its label map, into small volumes that contain labels. |
| [GenerateLobeSurfaceModels](cpp-processing.md#generatelobesurfacemodels) | Builds shape models of the fissures for a case, from the atlas of training cases. |
| [GenerateMedianFilteredImage](cpp-processing.md#generatemedianfilteredimage) | Applies a median filter to a CT. |
| [GenerateNLMFilteredImage](cpp-processing.md#generatenlmfilteredimage) | Reduces the noise of a CT with non-local means. |
| [GenerateStatisticsForAirwayGenerationLabeling](cpp-processing.md#generatestatisticsforairwaygenerationlabeling) | Was meant to compute the statistics used to label airway generations. |
| [GraphCutsOptimization](cpp-processing.md#graphcutsoptimization) | Solves a labeling problem with graph cuts. |
| [LabelMapFromRegionAndTypePoints](cpp-processing.md#labelmapfromregionandtypepoints) | Makes a label map from a file of region and type points. |
| [PerformMorphological](cpp-processing.md#performmorphological) | Dilates, erodes, opens or closes the regions and types of a label map. |
| [ResampleCT](cpp-processing.md#resamplect) | Resamples a CT with one or several transforms and linear interpolation. |
| [ResampleLabelMap](cpp-processing.md#resamplelabelmap) | Resamples a label map with one or several transforms and the nearest value. |
| [RescaleLabelMap](cpp-processing.md#rescalelabelmap) | Changes the size of a label map by a factor. |

## Quantification tools

| Tool | What it does |
| --- | --- |
| [ComputeAirwayWallFromImages](cpp-quantification.md#computeairwaywallfromimages) | Measures the airway wall in images that are perpendicular to an airway, and writes a CSV. |
| [ComputeCrossSectionalArea](cpp-quantification.md#computecrosssectionalarea) | Computes the axial area of every region and type of a label map. |
| [ComputeIntensityStatistics](cpp-quantification.md#computeintensitystatistics) | Prints the mean, standard deviation, minimum, maximum and median intensity of every region and type. |
| [EvaluateLungLobeSegmentationResults](cpp-quantification.md#evaluatelunglobesegmentationresults) | Compares a lobe segmentation with a reference: Dice scores, and distances from the fissures to reference points. |
| [GenerateParenchymaPhenotypes](cpp-quantification.md#generateparenchymaphenotypes) | Computes regional histograms and parenchyma phenotypes. `cip_python` computes more phenotypes, see [phenotypes](../phenotypes.md). |
| [GetTransformationKappa](cpp-quantification.md#gettransformationkappa) | Computes the kappa overlap between two label maps after a transform. |
| [GetTransformationKappa2D](cpp-quantification.md#gettransformationkappa2d) | Computes the kappa overlap between two 2D label maps after a transform. |
| [GetTransformationSimilarityMetric](cpp-quantification.md#gettransformationsimilaritymetric) | Computes the similarity of two CT images after a transform: mutual information, normalized mutual information or mean squares. |

## Particle tools

| Tool | What it does |
| --- | --- |
| [ClassifyFissureParticles](cpp-particles.md#classifyfissureparticles) | Classifies fissure particles into oblique fissure, horizontal fissure and noise. |
| [ComputeAirwayWallFromParticles](cpp-particles.md#computeairwaywallfromparticles) | Measures the airway wall at every airway particle, and stores the results in the particles. |
| [ExtractParticlesFromChestRegionChestType](cpp-particles.md#extractparticlesfromchestregionchesttype) | Keeps the particles of the chosen region or type. |
| [FilterAirwayParticleData](cpp-particles.md#filterairwayparticledata) | Removes airway particles that don't form large enough connected components. |
| [FilterFissureParticleData](cpp-particles.md#filterfissureparticledata) | Removes fissure particles that don't form large enough connected components. |
| [FilterVesselParticleData](cpp-particles.md#filtervesselparticledata) | Removes vessel particles that don't form large enough connected components. |
| [FitLobeSurfaceModelsToParticleData](cpp-particles.md#fitlobesurfacemodelstoparticledata) | Fits the shape models of the fissures to the particles of a case. |
| [GenerateStenciledLabelMapFromParticles](cpp-particles.md#generatestenciledlabelmapfromparticles) | Draws the particles in a label map as spheres or cylinders. |
| [LabelAirwayParticlesByGeneration](cpp-particles.md#labelairwayparticlesbygeneration) | Labels airway particles by generation with a hidden Markov model and labeled atlases. |
| [LabelParticlesByChestRegionChestType](cpp-particles.md#labelparticlesbychestregionchesttype) | Gives a region and a type to the particles. |
| [MergeParticleDataSets](cpp-particles.md#mergeparticledatasets) | Joins several particle files into one. |
| [PerturbParticles](cpp-particles.md#perturbparticles) | Moves a set of particles by a random offset, for experiments. |
| [ReadParticlesWriteConnectedParticles](cpp-particles.md#readparticleswriteconnectedparticles) | Connects airway or vessel particles with lines, using a minimum spanning tree. |
| [RemoveParticlesFromParticlesDataSet](cpp-particles.md#removeparticlesfromparticlesdataset) | Removes from a particle file the particles of another file. |
| [TransferFieldDataToFromPointData](cpp-particles.md#transferfielddatatofrompointdata) | Moves the arrays of a particle file between its field data and its point data. |
| [UpdateParticlesData](cpp-particles.md#updateparticlesdata) | Updates old particle files to the arrays that the current tools use. |

## Registration tools

| Tool | What it does |
| --- | --- |
| [ComputeStrainFromDeformationField](cpp-registration.md#computestrainfromdeformationfield) | Computes the eigenvalues of the strain tensor of a deformation field. |
| [FitBSplineToDeformationField](cpp-registration.md#fitbsplinetodeformationfield) | Fits a B-spline transform to a deformation field. |
| [RegisterCT](cpp-registration.md#registerct) | Finds the affine transform that aligns two CT images. |
| [RegisterLabelMaps](cpp-registration.md#registerlabelmaps) | Finds the affine transform that aligns two label maps. |
| [RegisterLungAtlas](cpp-registration.md#registerlungatlas) | Aligns the convex hull of a lung atlas with the ribs of a CT. |

## Conversion and label map utilities

| Tool | What it does |
| --- | --- |
| [ConvertChestRegionChestTypeToLabelMapValue](cpp-utilities.md#convertchestregionchesttypetolabelmapvalue) | Prints the label map value of a region and a type. |
| [ConvertDicom](cpp-utilities.md#convertdicom) | Converts a folder with a DICOM series to a single image file. |
| [ConvertLabelMapValueToChestRegionChestType](cpp-utilities.md#convertlabelmapvaluetochestregionchesttype) | Prints the region and the type of a label map value. |
| [CreateVolumeFromSlices](cpp-utilities.md#createvolumefromslices) | Joins numbered image files into a volume, for example for micro-CT. |
| [ExampleCLI](cpp-utilities.md#examplecli) | Template for a new tool. It smooths an image with a Gaussian filter. |
| [ExecuteSystemCommand](cpp-utilities.md#executesystemcommand) | Runs a system command. 3D Slicer modules use it for background work. |
| [FindPatchMatch](cpp-utilities.md#findpatchmatch) | Finds the position of a small image inside a larger one. |
| [GenerateModel](cpp-utilities.md#generatemodel) | Makes a 3D surface from a label map. |
| [GenerateOverlayImages](cpp-utilities.md#generateoverlayimages) | Writes color images of the label map on top of the CT. |
| [GetStructuresInLabelMap](cpp-utilities.md#getstructuresinlabelmap) | Lists the regions and types that a label map contains. |
| [MaskOutLabelMapStructures](cpp-utilities.md#maskoutlabelmapstructures) | Removes the chosen structures from a label map. |
| [MergeChestLabelMaps](cpp-utilities.md#mergechestlabelmaps) | Merges the chosen structures of a label map into another one. |
| [QualityControl](cpp-utilities.md#qualitycontrol) | Writes 2D projections of a label map, to check it quickly. |
| [ReadDicomWriteTags](cpp-utilities.md#readdicomwritetags) | Writes the chosen DICOM tags of a series to a file. |
| [ReadNRRDsWriteVTK](cpp-utilities.md#readnrrdswritevtk) | Joins the NRRD files that `puller` writes into one VTK particle file. |
| [ReadVidaWriteCIP](cpp-utilities.md#readvidawritecip) | Converts a VIDA label map to the chest conventions of CIP. |
| [ReadVTKWriteNRRDs](cpp-utilities.md#readvtkwritenrrds) | Writes every array of a particle file to a NRRD file. |
| [ReadWriteImageData](cpp-utilities.md#readwriteimagedata) | Reads and writes an image, to rename it or change its format. |
| [ReadWriteRegionAndTypePoints](cpp-utilities.md#readwriteregionandtypepoints) | Converts region and type points between CSV and VTK. |
| [RegionTypeLocationsToROIVolume](cpp-utilities.md#regiontypelocationstoroivolume) | Makes a volume with a box around each region and type point. |
| [RemapLabelMap](cpp-utilities.md#remaplabelmap) | Changes some values of a label map. |
| [RemoveChestTypeFromLabelMapUsingParticles](cpp-utilities.md#removechesttypefromlabelmapusingparticles) | Was meant to remove structures from a label map at the position of the particles. |
| [TransferRegionAndTypeIndicesToFromPoints](cpp-utilities.md#transferregionandtypeindicestofrompoints) | Converts region and type files between voxel indices and physical points. |
