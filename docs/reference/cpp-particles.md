<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Particle tools

See [all the C++ tools](cpp-tools.md).

## ClassifyFissureParticles

Classifies fissure particles into oblique fissure, horizontal fissure and noise.

This program is used to classify fissure particles using Fischer's Linear Discriminant. Left or right lung fissure particles are read in along with lobe boundary shape models for the left or right lung. For each particle, its distance and angle with respect to the lobe boundaries are computed. The weighted sum of these quantities is then computed and compared to a threshold value, and a classification decision is made (either fissure or noise). If particles in the right lung are being considered, a particle is classified according to which entity it is most like (noise, right horizontal or right oblique). The classified particles are then written to file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--lm` | string | Lung lobe label map. If specified, surface points along the right oblique, left oblique, and right horizontal boundaries will be extracted from the label map, and they will be used to define the thin plate surfaces that will be used to classify the fissure particles. |  |
| `--ifp` | geometry, input | Particles file name |  |
| `--ilsm` | file, input | Left lung shape model file name |  |
| `--irsm` | file, input | Right lung shape model file name |  |
| `--olo` | geometry, output | Left oblique classified particles file name |  |
| `--oro` | geometry, output | Right oblique classified particles file name |  |
| `--orh` | geometry, output | Right horizontal classified particles file name |  |
| `-d`, `--dist` | double | Distance weight for Fischer discriminant projection | `-0.4677` |
| `-a`, `--angle` | double | Angle weight for Fischer discriminant projection | `-0.8839` |
| `-t`, `--fischer_thresh` | double | Threshold for Fischer discriminant based classification | `-30.0` |
| `--dist_thresh` | double | Optional. A particle will be classified as fissure if the Fischer linear discrimant classifier classifies it as such and if it is within this distance to the lobe surface model. | `1000` |

Source: [CommandLineTools/ClassifyFissureParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ClassifyFissureParticles)

## ComputeAirwayWallFromParticles

Measures the airway wall at every airway particle, and stores the results in the particles.

This program extract the airway wall and computes multiple airway wall metrics from a particle's VTK files using multiple approaches. The output is another particle's' VTK file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ip` | geometry, input | Input particles file name |  |
| `--ict` | image, input | Input CT image |  |
| `-o`, `--op` | geometry, output | Output particles file name |  |
| `-m` | string | Method used for the wall computation. FWHM - Full Width at a Half Maximum ZC - Zero Crossing of the second order derivative PC - Phase Congruency Phase congruency is the recommended one. Values: `FWHM`, `ZC`, `PC`. | `PC` |
| `-n`, `--numberOfRays` | integer | Number of rays to cast from the airway lumen center to compute the airway wall | `30` |
| `--wth` | integer | Wall constrast threshold at the candidate edge point to qualify (positive value). | `150` |
| `--gth` | double | Gradient threshold at the candidate edge point to qualify. | `100` |
| `--pcth` | double | Phase congruency value threshold at the candidate edge point to qualify. | `0.6` |
| `--stdFactor` | double | Factor of the std that will be allowed. This factor can be used to reject wall detections that are outlier. Reducing the factor will less variance arond the mean value. | `2` |
| `--inPlane` | flag | Compute airway wall in-plane ignoring airway longitudinal axis. |  |
| `--centroidCentering` | flag | Center airway point based on lumen centroid. |  |
| `--fineCentering` | flag | Center airway point at lumen intensity minimum. |  |
| `--largeAirways` | flag | Adjust parameters to measure large airways (main bronchi and trachea). |  |
| `--save` | flag | Save airway images (one per particle) for quality control purposes. |  |
| `--saveDir` | directory, output | Directory to save airway images |  |
| `--airwayPrefix` | string | Prefix for airway image file. | `airwaySlice` |

Source: [CommandLineTools/ComputeAirwayWallFromParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ComputeAirwayWallFromParticles)

## ExtractParticlesFromChestRegionChestType

Keeps the particles of the chosen region or type.

This program allows you to extract particles from an input particles data set using either an input label map or the particles themselves. Particles datasets contain a 'ChestRegionChestType' point data array. The values in this array can be used to isolate particles of interest. Alternatively, a label map can be specified, and only the particles falling in the specified region of interest will be written.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ilm` | image, input | Input label map file name. This is an optional input. If no label map is specified, the 'ChestRegion' and 'ChestType' arrays in the input will be used to extract the region or type specified with the '--cipr' and '--cipt' flags, respectively |  |
| `--ip` | geometry, input | Input particles file name |  |
| `--op` | geometry, output | Output particles file name |  |
| `--cipr` | list of string | Chest regions from which to extract particles. |  |
| `--cipt` | list of string | Chest types for which to extract particles. If specifying a label map this flag is not relevent. |  |

Source: [CommandLineTools/ExtractParticlesFromChestRegionChestType](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ExtractParticlesFromChestRegionChestType)

## FilterAirwayParticleData

Removes airway particles that don't form large enough connected components.

This program reads airway particles and filters them based on connected components analysis. Particles are placed in the same component provided they are sufficiently close to one another, have scale that is sufficiently similar, and sufficiently define a local cylinder (i.e. they are sufficiently parallel with the vector connecting the two paticle spatial locations). Only components that have cardinality greater than or equal to that specified by the user will be retained in the output. Furthermore, the output particles will have a defined 'unmergedComponents' array that indicates the component label assigned to each particle.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--iap` | geometry, input | Input particles file name |  |
| `-o`, `--oap` | geometry, output | Output particles file name |  |
| `-d`, `--dist` | double | Maximum inter-particle distance. Two particles must be at least this close together to be considered for connectivity. | `3.0` |
| `-a`, `--angle` | double | Particle angle threshold used to test the connectivity between two particles (in degrees). The vector connecting two particles is computed. The angle formed between the connecting vector and the particle Hessian eigenvector pointing in the direction of the airway axis is then considered. For both particles, this angle must be below the specified threshold for the particles to be connected. | `20.0` |
| `-r`, `--ratio` | double | Scale ratio threshold in the interval \[0,1\]. This value indicates the degree to which two particles can differ in scale and still be considered for connectivity. The higher the value, the more permisse the filter is with respect to scale differences. | `1.0` |
| `-m`, `--maxSize` | integer | Maximum component size. No component will be larger than the specified size | `10000` |
| `-s`, `--size` | integer | Component size cardinality threshold. Only components with this many particles or more will be retained in the output. | `0` |
| `--maxScale` | double | Max allowable scale. No connection will be made between two particles if either of them have a scale that exceeds this amount. | `100` |
| `--minScale` | double | Min allowable scale. No connection will be made between two particles if either of them have a scale that exceeds this amount. | `0` |

Source: [CommandLineTools/FilterAirwayParticleData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FilterAirwayParticleData)

## FilterFissureParticleData

Removes fissure particles that don't form large enough connected components.

This program reads fissure particles and filters them based on connected components analysis. Particles are placed in the same component provided they are sufficiently close to one another and sufficiently define a local sheet (i.e. they are sufficiently orthogonal to the vector connecting the two paticle spatial locations). Only components that have cardinality greater than or equal to that specified by the user will be retained in the output. Furthermore, the output particles will have a defined 'unmergedComponents' array that indicates the component label assigned to each particle.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ifp` | geometry, input | Input particles file name |  |
| `--ofp` | geometry, output | Output particles file name |  |
| `-d`, `--dist` | double | Maximum inter-particle distance. Two particles must be at least this close together to be considered for connectivity | `3.0` |
| `-a`, `--angle` | double | Particle angle threshold (degrees). The vector connecting two particles is compared to their respective orientation vectors (indicating the approximate normal vector to the local sheet they potentially lie on). If the angle between either of these vectors and the connecting vector is less than this threshold, the particles are considered to be disconnected | `70.0` |
| `-s`, `--size` | integer | Component size cardinality threshold. Only components with this many particles or more will be retained in the output | `110` |
| `-m`, `--maxSize` | integer | Maximum component size. No component will be larger than the specified size | `4000` |

Source: [CommandLineTools/FilterFissureParticleData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FilterFissureParticleData)

## FilterVesselParticleData

Removes vessel particles that don't form large enough connected components.

This program reads vessels particles and filters them based on connected components analysis. Particles are placed in the same component provided they are sufficiently close to one another, have scale that is sufficiently similar, and sufficiently define a local cylinder (i.e. they are sufficiently parallel with the vector connecting the two paticle spatial locations). Only components that have cardinality greater than or equal to that specified by the user will be retained in the output. Furthermore, the output particles will have a defined 'unmergedComponents' array that indicates the component label assigned to each particle.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ivp` | geometry, input | Input particles file name |  |
| `-o`, `--ovp` | geometry, input | Output particles file name |  |
| `-d`, `--dist` | double | Maximum inter-particle distance. Two particles must be at least this close together to be considered for connectivity | `3.0` |
| `-a`, `--angle` | double | Particle angle threshold used to test the connectivity between two particles (in degrees). The vector connecting two particles is computed. The angle formed between the connecting vector and the particle Hessian eigenvector pointing in the direction of the vessel axis is then considered. For both particles, this angle must be below the specified threshold for the particles to be connected | `20.0` |
| `-r`, `--ratio` | double | Scale ratio threshold in the interval \[0,1\]. This value indicates the degree to which two particles can differ in scale and still be considered for connectivity. The higher the value, the more permisse the filter is with respect to scale differences | `1.0` |
| `-s`, `--size` | integer | Component size cardinality threshold. Only components with this many particles or more will be retained in the output | `0` |
| `-m`, `--maxSize` | integer | Maximum component size. No component will be larger than the specified size | `10000` |
| `--maxScale` | double | Max allowable scale. No connection will be made between two particles if either of them have a scale that exceeds this amount. | `1000` |
| `--minScale` | double | Min allowable scale. No connection will be made between two particles if either of them have a scale that exceeds this amount. | `0` |
| `--radiusName` | string | Name of the array containing the radius size. If not specified, the particles scale will be used. | `scale` |

Source: [CommandLineTools/FilterVesselParticleData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FilterVesselParticleData)

## FitLobeSurfaceModelsToParticleData

Fits the shape models of the fissures to the particles of a case.

This program is used to fit left and right lobe boundary shape models to particles data. It is expected that the input shape model is generated with the 'GenerateLobeSurfaceModels' program. The output shape models have the same form as the input shape models, but they indicate how much to weight each of the primary modes of variation in order to achieve a good fit to the particles data.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ilfp` | geometry, input | Left lung fissure particles file name |  |
| `--ilvp` | geometry, input | Left lung vessel particles file name |  |
| `--ilap` | geometry, input | Left lung airway particles file name |  |
| `--irfp` | geometry, input | Right lung fissure particles file name |  |
| `--irvp` | geometry, input | Right lung vessel particles file name |  |
| `--irap` | geometry, input | Right lung airway particles file name |  |
| `--ilsm` | file, input | Input left lobes surface model file name |  |
| `--irsm` | file, input | Input right lobes surface model file name |  |
| `--olsm` | file, output | Output left lobes surface model file name |  |
| `--orsm` | file, output | Output right lobes surface model file name |  |
| `-v`, `--var` | double | Shape variance threshold. This indicates how much of the variance you want accounted for during the shape model fitting process | `0.99` |
| `--fd` | double | Fissure sigma distance value for the TPS to particles optimization | `20.0` |
| `--vd` | double | Vessel sigma distance value for the TPS to particles optimization | `5.0` |
| `--ad` | double | Airway sigma distance value for the TPS to particles optimization | `5.0` |
| `--ft` | double | Fissure sigma theta value for the TPS to particles optimization | `20.0` |
| `--vt` | double | Vessel sigma theta value for the TPS to particles optimization | `20.0` |
| `--at` | double | Airway sigma theta value for the TPS to particles optimization | `20.0` |
| `--reg` | double | The higher this value, the more departures from the mean shape are penalized | `100` |
| `--lw` | flag | Set to 1 to use stored mode weights for initialization. Set to 0 otherwise. |  |
| `--rw` | flag | Set to 1 to use stored mode weights for initialization. Set to 0 otherwise. |  |
| `-n`, `--iters` | integer | Number of iterations to perform for Nelder-Mead simplex model fitting | `20` |

Source: [CommandLineTools/FitLobeSurfaceModelsToParticleData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FitLobeSurfaceModelsToParticleData)

## GenerateStenciledLabelMapFromParticles

Draws the particles in a label map as spheres or cylinders.

This program reads a particles dataset and creates a stenciled label map corresponding to them. An input label map is used simply to get spacing, origin, and dimensions of the output label map. Particles can correspond to vessels, airways, or fissures. Currently, sphere and cylinder stencils are supported. The user has the option of scaling the stencil pattern using the particle scale. Scaling in this case means scaling the radius for both the sphere and cylinder stencils. The height of the cylinder stencil remains fixed.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ilm` | image, input | Input label map file name. Used to retrieve spacing, origin, and dimensions for creating output label map |  |
| `-o`, `--olm` | image, output | Output label map file name |  |
| `--ip` | geometry, input | Input particles file name |  |
| `--sigma` | double | The CT scanner point spread function sigma. 0.0 by default. | `0.0` |
| `--radius` | double | Stencil radius in mm. | `1.0` |
| `--height` | double | Cylinder stencil height in mm. Default is 1mm. This should typically be set to the inter-particle distance. | `1.0` |
| `-v`, `--vessel` | flag | Set this flag to indicate that in the input particles correspond to vessels. |  |
| `-a`, `--airway` | flag | Set this flag to indicate that in the input particles correspond to airways. |  |
| `-f`, `--fissure` | flag | Set this flag to indicate that in the input particles correspond to fissures. |  |
| `-s`, `--sphere` | flag | Set this flag to indicate that the sphere stencil should be used. |  |
| `-c`, `--cylinder` | flag | Set this flag to indicate that the cylinder stencil should be used. |  |
| `--scale` | flag | Setting this flag will cause the stencil pattern to be scaled according to particle scale. If set, any radius value specified using the -r flag will be ignored. Scaling will be performed using predetermined equations relating particle scale and CT point spread function sigma (set using the -ctSigma flag). |  |
| `--dnn_radius` | flag | Setting this flag will cause the stencil pattern to be scaled according to particle dnn radius. If set, any radius value specified using the -r flag will be ignored. Scaling will be performed using predetermined equations relating particle dnn\_radius and CT point spread function sigma (set using the -ctSigma flag). |  |
| `--dnn_radius_name` | string | Name of the particles array containing dnn radius information. If not specified, no information will be used for generating the stencil. |  |

Source: [CommandLineTools/GenerateStenciledLabelMapFromParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateStenciledLabelMapFromParticles)

## LabelAirwayParticlesByGeneration

Labels airway particles by generation with a hidden Markov model and labeled atlases.

> **Note:** Its accuracy has only been tested with artificial labels. Check it with cases whose generations you know.

This program takes an input airway particles dataset and assigns airway generation labels to each particle. The assigned labels are coded in the ChestType point data arrays in the output particles data set. The algorithm uses a Hidden Markov Model framework work to perform the generation labeling.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inPart` | geometry, input | Input particles file name |  |
| `-o`, `--outPart` | geometry, output | Output particles file name |  |
| `-a`, `--atlas` | list of string | Airway generation labeled atlas file name. An airway generation labeled atlas is a particles data set that has point data array point named 'ChestType' that, for each particle, has a correctly labeled airway generation label. Labeling must conform to the standards set forth in 'cipConventions.h'. The atlas must be in the same coordinate frame as the input dataset that is to be labeled. Multiple atlases may be specified. These atlases are used to compute the emission probabilities (see descriptions of the HMM algorithm) using kernel density estimation. |  |
| `-d`, `--distThresh` | double | Particle distance threshold. If two particles are farther apart than this threshold, they will not considered connected. Otherwise, a graph edge will be formed between the particles where the edge weight is a function of the distance between the particles. The weighted graph is then fed to a minimum spanning tree algorithm, the output of which is used to establish directionality throught the particles for HMM analysis. | `2.0` |
| `--kdeROI` | double | The spherical radius region of interest over which contributions to the kernel density estimation are made. Only atlas particles that are within this physical distance will contribute to the estimate. By default, all atlas particles will contribute to the estimate. | `DBL_MAX` |
| `-r`, `--root` | integer | The particle ID of the airway tree root if known. | `-1` |
| `--results` | flag | Print results. Setting this flag assumes that the input particles have been labeled. This option can be used for debugging and for quality assessment. |  |
| `--kdeMode` | flag | Set to 1 to use KDE-based classification for airway label assignment. This is equivalent to only using the emission probabilities from the overall HMTM model. |  |

Source: [CommandLineTools/LabelAirwayParticlesByGeneration](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/LabelAirwayParticlesByGeneration)

## LabelParticlesByChestRegionChestType

Gives a region and a type to the particles.

This program is used to label particles datasets by chest region and chest type. The user must specify the type of the input particles, but the chest region can either be determined by an input label map or be specified at the command line.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ip` | geometry, input | Input particles file name. |  |
| `--op` | geometry, input | Output particles file name. |  |
| `--ilm` | image, input | Input label map file name. If specified the 'ChestRegion' value will be determined from the label map |  |
| `--cipr` | string | Chest region for particles labeling. UndefinedRegion by default | `UndefinedRegion` |
| `--cipt` | string | Chest type for particles labeling. UndefinedType by default | `UndefinedType` |

Source: [CommandLineTools/LabelParticlesByChestRegionChestType](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/LabelParticlesByChestRegionChestType)

## MergeParticleDataSets

Joins several particle files into one.

This program accepts as input multiple particle data sets and merges them into one data set for output. If any of the inputs do not have ChestType and ChestRegion fields defined this program will create them and initialize entries to UNDEFINEDTYPE and UNDEFINEDREGION.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | geometry, repeatable, input | Input particles file names |  |
| `--o` | geometry, input | Output particles file name |  |

Source: [CommandLineTools/MergeParticleDataSets](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/MergeParticleDataSets)

## PerturbParticles

Moves a set of particles by a random offset, for experiments.

This program can used to perturb a particles dataset. This kind of operation can be useful for experimentation purposes. Currently, the program simply translates the particles dataset by a random offset in the x, y, and z directions. The user can control the magnitude of the random offset that is used.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ip` | geometry, input | Input particles file name. |  |
| `-o`, `--op` | geometry, output | Output particles file name. |  |
| `-m`, `--mag` | double | Random offsets are drawn from the uniform distribution. This parameter controls the magnitude of the translation by scaling the uniform distribution by the specified amount. | `1.0` |
| `-s`, `--seed` | integer | Seed for random offset initialization | `0` |

Source: [CommandLineTools/PerturbParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/PerturbParticles)

## ReadParticlesWriteConnectedParticles

Connects airway or vessel particles with lines, using a minimum spanning tree.

This program reads either an airway particles dataset or a vessel particles dataset and uses Kruskall's min-spanning tree algorithm to define a topology on the particles points. The output polydata is equivalent to the input polydata but with polylines defined indicating the edges between particle points found by the min spanning tree algorithm. The connected dataset is written to file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-v`, `--vessel` | geometry, input | Vessel particles file name |  |
| `-a`, `--airway` | geometry, input | Airway particles file name |  |
| `-o`, `--out` | geometry, output | Output particles file name |  |
| `--vis` | flag | Visualize the connected polydata |  |
| `-d`, `--distThresh` | double | Particle distance threshold. If two particles are farther apart than this threshold, they will not considered connected. Otherwise, a graph edge will be formed between the particles where the edge weight is a function of the distance between the particles. The weighted graph is then fed to a minimum spanning tree algorithm, the output of which is used to establish directionality throught the particles for HMM analysis | `2.0` |

Source: [CommandLineTools/ReadParticlesWriteConnectedParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadParticlesWriteConnectedParticles)

## RemoveParticlesFromParticlesDataSet

Removes from a particle file the particles of another file.

This program accepts two inputs: a particles dataset and another particles dataset indicating which particles should be removed from the first dataset. The output of the set of particles in the first dataset but not in the second.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | geometry, input | Input particles file name |  |
| `-r` | geometry, input | Particle data set file name indicating which particles should be removed from the input data set |  |
| `-o`, `--out` | geometry, output | Output particle data set file name. The particles in the output will consist of the particles in the data set specified with the -i flag minus the particles in the data set specified with the -r flag. |  |

Source: [CommandLineTools/RemoveParticlesFromParticlesDataSet](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RemoveParticlesFromParticlesDataSet)

## TransferFieldDataToFromPointData

Moves the arrays of a particle file between its field data and its point data.

This program can be used to transfer the contents of a VTK polydata's field data to point data and vice-versa. Generally, field data applies to a dataset as a whole and need not have a one-to-one correspondence with the points. However, this may be the case in some instances (esp. with the particles datasets). In those cases it may be helpful to have the data contained in field data arrays also stored in point data arrays (e.g. for rendering purposes). Field data will only be transferred provided that the number of tuples in the field data array is the same as the number of points.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | geometry, input | Input VTK polydata file name\]. |  |
| `-o`, `--output` | geometry, output | Output VTK polydata file name\]. |  |
| `--mf` | flag | Use this flag to maintain the field data. Setting it to false will eliminate the field data from the output. Only relevant if requesting to transfer field data to point data. |  |
| `--mp` | flag | Use this flag to maintain the point data. Only relevant if requesting to transfer point data to field data. |  |
| `--fp` | flag | Use this flag to transfer field data to point data. |  |
| `--pf` | flag | Use this flag to transfer point data to field data. |  |
| `-b`, `--binary` | flag | Set to true to save data to binary. |  |

Source: [CommandLineTools/LegacyCLIs/TransferFieldDataToFromPointData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/LegacyCLIs/TransferFieldDataToFromPointData)

## UpdateParticlesData

Updates old particle files to the arrays that the current tools use.

This program can be applied to particles data sets created by older versions of the CIP in order to make them compliant with the current CIP version.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ip` | geometry, input | Input particles file name (VTK polydata file)\]. |  |
| `-o`, `--op` | geometry, output | Output particles file name (VTK polydata file). |  |
| `-s`, `--scale` | double | Scale value to assign to the scale array for every particle. Should only be used if existing scale array values are incorrect (e.g. 0). A value less than or equal to 0 will be ignored. | `0` |

Source: [CommandLineTools/LegacyCLIs/UpdateParticlesData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/LegacyCLIs/UpdateParticlesData)
