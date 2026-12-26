# Python packages

This page lists every package and module of `cip_python`. The modules marked with ▶ are also programs, and their options are in the [reference of programs](reference/python-tools.md). Run them with `python -m`, for example `python -m cip_python.utils.remap_lm --help`.

The packages load each module when you use it, so a missing extra only matters for the modules that need it. The main classes can be imported from their package: `from cip_python.phenotypes import ParenchymaPhenotypes`.

| Package | Contents |
| --- | --- |
| [`api`](#api) | Typed functions for the most common steps |
| [`common`](#common) | Chest conventions, points and structures |
| [`input_output`](#input_output) | Images, H5 files, and transforms for training |
| [`segmentation`](#segmentation) | Lungs, partitions, nodules, atlases, patches |
| [`classification`](#classification) | Emphysema subtypes and tissue classifiers |
| [`particles`](#particles) | Vessel, airway, fissure and diaphragm particles |
| [`phenotypes`](#phenotypes) | The measurements |
| [`registration`](#registration) | Affine registration, transforms and strain |
| [`quality_control`](#quality_control) | Images to review the results |
| [`visualization`](#visualization) | 3D views of particles |
| [`nipype`](#nipype) | Interfaces and workflows for nipype |
| [`dcnn`](#dcnn) | Deep learning |
| [`utils`](#utils) | Run tools, DICOM, particles, label maps and other helpers |

## api

See the [guide](python-api.md) and the [functions](reference/python-api-functions.md).

| Module | Contents |
| --- | --- |
| `volume` | `Volume`, an image with its position |
| `regions` | Names and values of regions and types |
| `label_maps` | Extract, merge and change labels |
| `crop_lung` ▶ | Crop a CT and its label map |
| `split_lungs` | Separate the left and right lungs |
| `resampling` | Resample CT images and label maps |
| `distance_map` | Distance to the border of a structure |
| `intensity_statistics` | Statistics of each structure |
| `phenotypes` | All the phenotypes as tables |
| `cpp_tools` | Functions that run the C++ tools |

## common

| Module | Contents |
| --- | --- |
| `chest_conventions` | `ChestConventions`: names, values, hierarchy and colors of regions and types |
| `chest_conventions_static` | `ChestRegion`, `ChestType`, `ImageFeature` and `Plane`, with one attribute for each name |
| `geometry_topology_data` | `GeometryTopologyData`, `Point` and `BoundingBox`: read and write the XML files of points |
| `anatomic_structures_manager` ▶ | Joins, compares and exports the XML files of structures of many cases |
| `paths` | `Paths`: folders of the resources and the test data |
| `cipChestConventionsXmlParser` | Used by CMake to write the C++ header of the conventions, and to make color tables for 3D Slicer |
| `example_pythonCLI` ▶ | Template for a new program |

## input_output

| Module | Contents |
| --- | --- |
| `image_reader_writer` | `ImageReaderWriter`: reads and writes images as arrays, with their header |
| `volume_file` | `VolumeFile`: an array with its metadata |
| `h5_dataset_store` | `H5DatasetStore`: H5 files with many cases, for training |
| `concat_h5_datasets` ▶, `concat_full_h5s` ▶ | Join H5 files |
| `data_operators` | Random transforms for training: `elastic_2D_transform_DO`, `flipping_DO`, `gaussian_noise_DO`, `invert_intensities_DO`, `perspective_skew_2D_transform_DO`, `rotation_DO`, `shear_DO`, `shifting_2D_DO`, `shifting_3D_DO`, `transpose_2d_DO`, `uniform_affine_2D_transform_DO`, `uniform_similarity_3D_transform_with_coords_DO`. They derive from the interface of `data_operator` |

## segmentation

| Module | Contents |
| --- | --- |
| `lung_splitter` ▶ | Separates the lungs, and makes their thirds |
| `split_into_thirds` ▶ | Divides the lungs into thirds of the same volume |
| `body_mask` ▶ | Mask of the body |
| `chest_convex_hull` ▶ | Convex hull of the lungs |
| `nodule_segmenter` ▶ | Segments nodules from points |
| `grid_segmenter` ▶, `slic_segmenter` ▶ | Divide an image into patches or superpixels |
| `chest_partition`, `chest_partition_manager` | Base class and list of the partitions of the lung |
| `anterior_vs_posterior_partition`, `rind_core_partition` | Partitions in front and back, and in outer and inner parts |
| `construct_chest_atlas` | Probability atlas from many label maps |
| `segment_chest_with_atlas` | Segmentation with an atlas and graph cuts. It needs the [optional wrapper](installation.md#python-package) |
| `gaussian_rician` | Probability functions for the atlas segmentation |
| `pectoralis_segmentor`, `construct_pec_atlas_from_filenames`, `register_tobase_get_closest`, `comput_image_similarity` | Segmentation of the pectoralis muscles with an atlas. It needs the tools `RegisterCT2D`, `ResampleLabelMap2D` and `GetTransformationSimilarityMetric2D`, which are not in this repository |

## classification

| Module | Contents |
| --- | --- |
| `local_histogram_emphysema` ▶ | Classifies emphysema subtypes with the examples of `Resources` |
| `classify_image_subtypes` ▶ | `ParenchymaSubtypeClassifier`: classifies with the histogram and the distance to the chest wall |
| `kde_histogram_feature_extractor` ▶, `distance_feature_extractor` ▶ | Histogram and distance of each patch of an image |
| `kde_histogram_feature_extractor_from_xmlpoints` ▶, `distance_feature_extractor_from_xmlpoints` ▶ | The same, at the points of an XML file, to make training data |
| `kde_histogram_feature_extractor_from_ROI`, `distance_feature_extractor_from_ROI` | The same, for a single patch |
| `get_ct_patch_from_center` | Takes a patch of an image around a point |
| `hist_dist_knn`, `hist_dist_scikit_knn` | Nearest neighbors classifiers with the histogram and the distance |
| `lattice_classifier` | Classifier that also uses the neighboring patches |
| `localHistogramModel`, `localHistogramMapper` | Create, join and change training data, for example to group classes |
| `kde_`, `kde_bandwidth` | Bandwidth for kernel density estimation |
| `apply_reader_labels` ▶ | Applies the labels of a reader to the patches of a segmentation |

## particles

| Module | Contents |
| --- | --- |
| `chest_particles` | `ChestParticles`: base class that runs `puller` in three passes |
| `vessel_particles` ▶, `airway_particles` ▶, `fissure_particles` ▶, `diaphragm_particles` ▶ | Extract the particles of each structure |
| `multires_vessel_particles` ▶, `multires_airway_particles` ▶ | The same with several resolutions, for structures of very different sizes |
| `feature_strength_map` | Image with the strength of vessels, airways or fissures |
| `transfer_particles_region_type_values` ▶ | Copies the region and type of labeled particles to others |
| `particle_metrics` | Dice coefficient between two sets of particles |

For a whole CT, start with the scripts [cip_compute_vessel_particles and cip_compute_airway_particles](reference/programs-scripts.md), which prepare the images and call these classes.

## phenotypes

[Phenotypes](phenotypes.md) explains the measurements.

| Module | Contents |
| --- | --- |
| `phenotypes` | `Phenotypes`: base class |
| `parenchyma_phenotypes` ▶ | Densities, percentiles, volume and mass |
| `parenchyma_phenotypes_progression` ▶, `PhenotypesProgression` | Changes between two CT images |
| `fractal_dimension_phenotypes` ▶ | Fractal dimension and lacunarity |
| `body_composition_phenotypes` ▶ | Areas and densities of muscle and fat |
| `totalsegmentator_phenotypes` ▶ | Densities of the structures of TotalSegmentator |
| `format_cardiac_phenotypes` ▶ | Heart and great vessels, from the previous table |
| `vasculature_phenotypes` ▶ | Blood volume by vessel size |
| `airway_phenotypes` ▶ | Airway wall and Pi10 |
| `bronchiectasis` ▶ | Ratio between airways and arteries |
| `fissure_phenotypes` ▶ | Fissure completeness |
| `biomechanical_phenotypes` ▶ | Lung deformation |
| `gas_trapping` ▶ | Inspiration and expiration |
| `emphysema_severity` ▶ | Severity index |
| `diaphragm_thickness` ▶ | Thickness of the diaphragm |
| `nodule_phenotypes` ▶ | Intensity, shape, texture and surroundings of nodules |
| `gaussian_quadrature` | Numeric integration |

`vasculature`, `totalsegmentator_densitometry`, `totalsegmentator_bone_tissue_densitometry` and `totalsegmentator_aortic_branches_densitometry` are old names, which show a warning and will be removed in the next release.

## registration

| Module | Contents |
| --- | --- |
| `affine_registration` ▶ | `AffineRegistration`: rigid, similarity and affine registration with SimpleITK |
| `resample_image` ▶ | Applies transforms to an image |
| `transform` | `CompositeTransform`: a list of transforms |
| `tx2dfield` ▶ | Converts a list of transforms to a deformation field |
| `compute_strain_and_eigenmaps` ▶ | Strain of a deformation, and its eigenvalues |

## quality_control

| Module | Contents |
| --- | --- |
| `qc_base` | `ImageOverlay`, `Montage`, `LabelmapQC` and the colors, to build new images |
| `ct_qc` ▶ | Views of a CT |
| `lung_segmentation_qc` ▶ | Lungs, thirds and lobes on the CT |
| `body_composition_qc` ▶ | Muscle and fat on the CT |
| `vasculature_qc` ▶ | Vessels, with their sizes |
| `airway_qc` ▶, `bronchial_tree_qc` ▶ | Airways, with their sizes |
| `mucus_plugs_qc` ▶ | Mucus plugs |
| `xml_points_qc` ▶ | Patches around the points of an XML file |
| `ct_registration_qc` ▶ | Two registered images |
| `extract_qc_image_from_region` ▶ | Image of one region |

## visualization

| Module | Contents |
| --- | --- |
| `display_particles` ▶ | Shows vessel, airway and fissure particles in 3D, and saves images |
| `display_particles_volume` ▶ | Shows particles with the CT, and lets you select them |

Both need a screen.

## nipype

| Module | Contents |
| --- | --- |
| `interfaces.cip` | One interface for each of the 81 C++ tools, and interfaces for the fissure particles and three phenotypes |
| `interfaces.unu` | Interfaces for the Teem commands `unu heq`, `unu 2op`, `unu convert` and `unu resample` |
| `workflows.lung_lobe_segmentation_workflow` ▶ | Lobes from a CT |
| `workflows.parenchyma_phenotype_workflow` ▶ | Lungs and parenchyma phenotypes from a CT |
| `workflows.fissure_phenotypes_workflow` ▶ | Fissure completeness |
| `workflows.vessel_particles_mask_workflow` ▶ | Mask of the possible vessels |
| `workflows.cip_workflow` | `CipWorkflow`: base class |
| `workflows.vessel_particles_workflow` | Unfinished. Use `Scripts/cip_compute_vessel_particles.py` |
| `cip_node`, `cip_convention_manager`, `workflow_dispatcher` | Helpers for the workflows |

`interfaces/cip/cip.py` is written by `generate_classes.py` from the XML of the tools. See [how to update it](development.md#generated-files).

## dcnn

See [Deep learning](deep-learning.md), with its modules.

## utils

**Run other programs**

| Module | Contents |
| --- | --- |
| `tool_runner` | `run_tool`, `find_tool` and `ToolError`: run the tools of CIP, Teem, ITKTools and ANTs |

**DICOM and images**

| Module | Contents |
| --- | --- |
| `dicom_series_sorter` ▶ | One folder for each series |
| `anonymize_dicom` ▶ | Removes the personal data |
| `query_dicom_directories` ▶ | Tags of many folders |
| `isotropic_dicom_converter` ▶, `iodine_map_dicom_converter` ▶ | DICOM to NRRD with isotropic voxels |
| `data_format_conversor` ▶ | Converts between image formats |
| `interpolate_volume` ▶, `resample_image_to_reference` ▶ | Change the resolution |
| `median_filtering` ▶ | Median filter |
| `weighted_average_dual_energy_image` ▶ | Joins the two images of a dual energy CT |
| `itk_sitk_support` | Converts between ITK and SimpleITK images |
| `trachea_noise_estimation` ▶ | Noise and intensity of the air in the trachea |
| `locate_cardiac_gating_artifacts` ▶ | Finds the slices with artifacts of the heart |

**Label maps**

| Module | Contents |
| --- | --- |
| `region_type_parser` | `RegionTypeParser`: regions, types and pairs of a label map, and their masks |
| `intensity_histogram` | Statistics of many structures with a single read of the image |
| `remap_lm` ▶ | Changes labels |
| `convert_labelmap_to_int` ▶ | Changes the data type to integer |
| `compute_dice_coefficient` ▶ | Compares two label maps |
| `skeletonize_labelmap` ▶ | Center lines of a structure |
| `quick_airway_vessel_segmentation` ▶ | Fast and approximate segmentation of vessels and airways |
| `apply_label_from_classification` ▶ | Label map from the class of each patch |
| `generate_overlay_image` | Color image of a label map on a CT |

**Particles**

| Module | Contents |
| --- | --- |
| `cluster_particles` ▶ | Groups particles, and labels them by lung or lobe |
| `merge_particle_files` ▶ | Joins files |
| `filter_vessel_particles_by_CSA` ▶ | Keeps the vessels of some sizes |
| `extract_2D_patches_from_particles` ▶ | Images that are perpendicular to each vessel or airway |
| `read_nrrds_write_vtk` | Writes the VTK file of the particles |
| `vtk_not_empty` ▶ | Checks that a file has points |

**Points and structures**

| Module | Contents |
| --- | --- |
| `geometry_topology_data_extract_slices` ▶ | Slices of the structures of an XML file |
| `read_geometrytopologypoint_write_dataframe` ▶, `read_geometrytopologypoint_write_polydata` ▶ | Convert the points to CSV or VTK |

**Mathematics and atlases**

| Module | Contents |
| --- | --- |
| `biomechanical_metrics` ▶ | Jacobian, ADI and SRI |
| `monogenic_signal_2D` | Monogenic signal of an image |
| `feature_maps`, `polynomial_feature_map` | Polynomial features of images |
| `weighted_feature_map_densities`, `WeightedFeatureMapDensity` | Probability of each structure from its features |
| `get_closest_cases`, `get_mi_similarity_vec` | Most similar cases of an atlas |

**Documentation**

| Module | Contents |
| --- | --- |
| `generate_CLIs_description` ▶ | Table with the descriptions of the C++ tools |

## Files in the main folder

| Module | Contents |
| --- | --- |
| `_lazy` | Loads the modules of a package when they are used, and explains which extra is missing |
| `ReadNRRDsWriteVTK` | Old name of `utils.read_nrrds_write_vtk` |
