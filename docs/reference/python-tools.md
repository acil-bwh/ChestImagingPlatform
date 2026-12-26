<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Python programs

These 98 programs are modules of `cip_python` or files of the `Scripts` folder. Every one shows its options with `--help`.

## Segmentation programs

| Program | What it does |
| --- | --- |
| [body_mask](programs-segmentation.md#body_mask) | Makes a mask of the body in a CT. |
| [chest_convex_hull](programs-segmentation.md#chest_convex_hull) | Computes the convex hull of the lungs in a label map. |
| [grid_segmenter](programs-segmentation.md#grid_segmenter) | Divides a volume into a regular grid of patches. |
| [lung_splitter](programs-segmentation.md#lung_splitter) | Separates the left and right lungs, and optionally their thirds. |
| [nodule_segmenter](programs-segmentation.md#nodule_segmenter) | Segments a nodule from a point of an XML file. |
| [slic_segmenter](programs-segmentation.md#slic_segmenter) | Divides a CT into superpixels with SLIC. |
| [split_into_thirds](programs-segmentation.md#split_into_thirds) | Divides the lungs into upper, middle and lower thirds. |

## Phenotype programs

| Program | What it does |
| --- | --- |
| [airway_phenotypes](programs-phenotypes.md#airway_phenotypes) | Computes airway dimensions, wall area and Pi10 from measured airway particles. |
| [biomechanical_phenotypes](programs-phenotypes.md#biomechanical_phenotypes) | Computes statistics of the deformation of the lungs: Jacobian, ADI and SRI. |
| [body_composition_phenotypes](programs-phenotypes.md#body_composition_phenotypes) | Computes areas and densities of muscles, fat and other structures. |
| [bronchiectasis](programs-phenotypes.md#bronchiectasis) | Compares the size of each airway with its artery, from particles. |
| [diaphragm_thickness](programs-phenotypes.md#diaphragm_thickness) | Measures the thickness of the diaphragm from particles. |
| [emphysema_severity](programs-phenotypes.md#emphysema_severity) | Computes the emphysema severity index from the fractions of the emphysema subtypes. |
| [fissure_phenotypes](programs-phenotypes.md#fissure_phenotypes) | Computes how complete the lung fissures are. |
| [format_cardiac_phenotypes](programs-phenotypes.md#format_cardiac_phenotypes) | Selects the heart and the great vessels from a table of TotalSegmentator phenotypes. |
| [fractal_dimension_phenotypes](programs-phenotypes.md#fractal_dimension_phenotypes) | Computes the fractal dimension and the lacunarity of the structures of a label map. |
| [gas_trapping](programs-phenotypes.md#gas_trapping) | Computes gas trapping from an inspiratory and an expiratory CT, with registration. |
| [nodule_phenotypes](programs-phenotypes.md#nodule_phenotypes) | Segments a nodule and computes its intensity, shape, texture and surroundings. |
| [parenchyma_phenotypes](programs-phenotypes.md#parenchyma_phenotypes) | Computes densities, percentiles, volume and mass for the regions of a label map. |
| [parenchyma_phenotypes_progression](programs-phenotypes.md#parenchyma_phenotypes_progression) | Compares the parenchyma of the same person in two CT images. |
| [totalsegmentator_phenotypes](programs-phenotypes.md#totalsegmentator_phenotypes) | Computes the parenchyma phenotypes for the structures that TotalSegmentator segments. |
| [vasculature_phenotypes](programs-phenotypes.md#vasculature_phenotypes) | Computes the blood volume of the lung vessels by size, from vessel particles. |

## Particle programs

| Program | What it does |
| --- | --- |
| [airway_particles](programs-particles.md#airway_particles) | Samples airway particles in a CT with Teem `puller`. |
| [diaphragm_particles](programs-particles.md#diaphragm_particles) | Samples diaphragm particles in a CT with Teem `puller`. |
| [fissure_particles](programs-particles.md#fissure_particles) | Samples fissure particles in a CT with Teem `puller`. |
| [multires_airway_particles](programs-particles.md#multires_airway_particles) | Samples airway particles at several resolutions. |
| [multires_vessel_particles](programs-particles.md#multires_vessel_particles) | Samples vessel particles at several resolutions. |
| [transfer_particles_region_type_values](programs-particles.md#transfer_particles_region_type_values) | Copies the labels of a particle file to the nearest particles of another one. |
| [vessel_particles](programs-particles.md#vessel_particles) | Samples vessel particles in a CT with Teem `puller`. |

## Classification programs

| Program | What it does |
| --- | --- |
| [apply_reader_labels](programs-classification.md#apply_reader_labels) | Adds the labels of the readers to a table of features. |
| [classify_image_subtypes](programs-classification.md#classify_image_subtypes) | Classifies the parenchyma of a CT into subtypes, such as emphysema or interstitial disease, with local histograms. |
| [distance_feature_extractor](programs-classification.md#distance_feature_extractor) | Extracts the mean distance to a structure for every patch. |
| [distance_feature_extractor_from_xmlpoints](programs-classification.md#distance_feature_extractor_from_xmlpoints) | Extracts the mean distance to a structure around the points of an XML file. |
| [kde_histogram_feature_extractor](programs-classification.md#kde_histogram_feature_extractor) | Extracts the smooth intensity histogram of every patch. |
| [kde_histogram_feature_extractor_from_xmlpoints](programs-classification.md#kde_histogram_feature_extractor_from_xmlpoints) | Extracts the smooth intensity histogram around the points of an XML file. |
| [local_histogram_emphysema](programs-classification.md#local_histogram_emphysema) | Classifies emphysema subtypes with local histograms and the patches in `Resources/EmphysemaPatches.mat`. |

## Registration programs

| Program | What it does |
| --- | --- |
| [affine_registration](programs-registration.md#affine_registration) | Registers two images with a rigid, similarity or affine transform, in several resolutions. |
| [compute_strain_and_eigenmaps](programs-registration.md#compute_strain_and_eigenmaps) | Computes the strain of a deformation field and its eigenvalues. |
| [resample_image](programs-registration.md#resample_image) | Resamples an image with a list of transforms. |
| [tx2dfield](programs-registration.md#tx2dfield) | Joins a list of transforms into one deformation field. |

## Quality control programs

| Program | What it does |
| --- | --- |
| [airway_qc](programs-quality-control.md#airway_qc) | Draws the airway particles and their measurements. |
| [body_composition_qc](programs-quality-control.md#body_composition_qc) | Writes slices with the segmentation of the body composition on top. |
| [bronchial_tree_qc](programs-quality-control.md#bronchial_tree_qc) | Draws the airway tree. |
| [ct_qc](programs-quality-control.md#ct_qc) | Writes a mosaic of slices of a CT. |
| [ct_registration_qc](programs-quality-control.md#ct_registration_qc) | Writes a mosaic that compares two registered CT images. |
| [extract_qc_image_from_region](programs-quality-control.md#extract_qc_image_from_region) | Writes the central slices of one label of a CT. |
| [lung_segmentation_qc](programs-quality-control.md#lung_segmentation_qc) | Writes slices with a lung segmentation on top. |
| [mucus_plugs_qc](programs-quality-control.md#mucus_plugs_qc) | Writes images to review mucus plugs, from a label map or an XML file of points. |
| [vasculature_qc](programs-quality-control.md#vasculature_qc) | Draws the vessel particles by size. |
| [xml_points_qc](programs-quality-control.md#xml_points_qc) | Writes an image around each point of an XML file. |

## Visualization programs

| Program | What it does |
| --- | --- |
| [display_particles](programs-visualization.md#display_particles) | Shows particle files in 3D, and can save images. |
| [display_particles_volume](programs-visualization.md#display_particles_volume) | Shows particle files together with the lungs in 3D. |

## Utility programs

| Program | What it does |
| --- | --- |
| [anonymize_dicom](programs-utils.md#anonymize_dicom) | Removes the identifying values of DICOM files. |
| [apply_label_from_classification](programs-utils.md#apply_label_from_classification) | Writes the results of a patch classification into a label map. |
| [biomechanical_metrics](programs-utils.md#biomechanical_metrics) | Computes the Jacobian, ADI and SRI images from the eigenvalues of the strain. |
| [cluster_particles](programs-utils.md#cluster_particles) | Groups particles, and optionally labels them by lung or by lobe. |
| [compute_dice_coefficient](programs-utils.md#compute_dice_coefficient) | Computes the Dice coefficient of two label maps. |
| [convert_labelmap_to_int](programs-utils.md#convert_labelmap_to_int) | Converts a label map to 16-bit unsigned numbers. |
| [data_format_conversor](programs-utils.md#data_format_conversor) | Converts an image from NIfTI to NRRD. |
| [dicom_series_sorter](programs-utils.md#dicom_series_sorter) | Sorts DICOM files into a folder for each series. |
| [extract_2D_patches_from_particles](programs-utils.md#extract_2d_patches_from_particles) | Extracts 2D patches of a CT that are perpendicular to the particles. |
| [filter_vessel_particles_by_CSA](programs-utils.md#filter_vessel_particles_by_csa) | Keeps the vessel particles with a cross-sectional area in a range. |
| [generate_CLIs_description](programs-utils.md#generate_clis_description) | Writes a table with the category, name and description of the C++ tools. |
| [geometry_topology_data_extract_slices](programs-utils.md#geometry_topology_data_extract_slices) | Extracts the slices and masks of the structures of an XML file. |
| [interpolate_volume](programs-utils.md#interpolate_volume) | Interpolates a CT with thick slices by registering each slice with the next one. |
| [iodine_map_dicom_converter](programs-utils.md#iodine_map_dicom_converter) | Converts a DICOM iodine map to NRRD. |
| [isotropic_dicom_converter](programs-utils.md#isotropic_dicom_converter) | Converts a DICOM series with uneven slices to an NRRD with even ones. |
| [locate_cardiac_gating_artifacts](programs-utils.md#locate_cardiac_gating_artifacts) | Finds the slices with cardiac gating artifacts. |
| [median_filtering](programs-utils.md#median_filtering) | Applies a median filter to an image. |
| [merge_particle_files](programs-utils.md#merge_particle_files) | Joins several particle files into one. |
| [query_dicom_directories](programs-utils.md#query_dicom_directories) | Writes the chosen tags of many DICOM folders to a file. |
| [quick_airway_vessel_segmentation](programs-utils.md#quick_airway_vessel_segmentation) | Makes a mask of the lungs without airways and vessels. |
| [read_geometrytopologypoint_write_dataframe](programs-utils.md#read_geometrytopologypoint_write_dataframe) | Converts the points of an XML file to a CSV table. |
| [read_geometrytopologypoint_write_polydata](programs-utils.md#read_geometrytopologypoint_write_polydata) | Converts the points of an XML file to VTK. |
| [remap_lm](programs-utils.md#remap_lm) | Changes regions, types or pairs of a label map. |
| [resample_image_to_reference](programs-utils.md#resample_image_to_reference) | Resamples an image to the grid of another one. |
| [skeletonize_labelmap](programs-utils.md#skeletonize_labelmap) | Reduces a label map to its skeleton. |
| [trachea_noise_estimation](programs-utils.md#trachea_noise_estimation) | Measures the noise of a CT in the air of the trachea. |
| [vtk_not_empty](programs-utils.md#vtk_not_empty) | Checks if a VTK file has points. |
| [weighted_average_dual_energy_image](programs-utils.md#weighted_average_dual_energy_image) | Blends the two images of a dual-energy CT. |

## Programs of the Python interface

| Program | What it does |
| --- | --- |
| [crop_lung](programs-api.md#crop_lung) | Crops a CT and its label map, with the same options as the C++ tool `CropLung`. |

## Programs of the common package

| Program | What it does |
| --- | --- |
| [anatomic_structures_manager](programs-common.md#anatomic_structures_manager) | Extracts the slices and images of the structures in an XML file of bounding boxes. |
| [example_pythonCLI](programs-common.md#example_pythoncli) | Template for a new Python program. |

## HDF5 programs

| Program | What it does |
| --- | --- |
| [concat_full_h5s](programs-input-output.md#concat_full_h5s) | Joins several complete HDF5 files with the same structure into one. |
| [concat_h5_datasets](programs-input-output.md#concat_h5_datasets) | Joins the datasets of several HDF5 files into one file. |

## nipype workflows

| Program | What it does |
| --- | --- |
| [fissure_phenotypes_workflow](programs-nipype.md#fissure_phenotypes_workflow) | Computes fissure completeness from a lobe label map and a fissure image. |
| [lung_lobe_segmentation_workflow](programs-nipype.md#lung_lobe_segmentation_workflow) | Segments the lung lobes of a CT: lungs, fissure particles, shape models, fit and lobes. |
| [parenchyma_phenotype_workflow](programs-nipype.md#parenchyma_phenotype_workflow) | Computes the parenchyma phenotypes of a CT, with an optional filter. |
| [vessel_particles_mask_workflow](programs-nipype.md#vessel_particles_mask_workflow) | Makes the seed mask of the vessel particles. |

## Deep learning programs

| Program | What it does |
| --- | --- |
| [av_segmentation_dataset_generator](programs-dcnn.md#av_segmentation_dataset_generator) | Example that creates a training dataset for artery and vein segmentation. |
| [airway_flow_run_training_testing](programs-dcnn.md#airway_flow_run_training_testing) | Example that trains and tests a network for airway flow. |
| [engine](programs-dcnn.md#engine) | Template of the training engine, which other projects extend. |
| [low_to_high_dose_engine](programs-dcnn.md#low_to_high_dose_engine) | Trains and tests the low-dose to high-dose networks. |
| [low_to_high_dose_filter_dcnn](programs-dcnn.md#low_to_high_dose_filter_dcnn) | Makes a low-dose CT look like a high-dose one with a neural network. |
| [lung_segmenter_dcnn](programs-dcnn.md#lung_segmenter_dcnn) | Segments the lungs with neural networks. |

## Pipelines of the Scripts folder

| Program | What it does |
| --- | --- |
| [cip_compute_airway_particles](programs-scripts.md#cip_compute_airway_particles) | Airway particle pipeline, with the same structure as the one for vessels. |
| [cip_compute_vessel_particles](programs-scripts.md#cip_compute_vessel_particles) | Vessel particle pipeline: crop, distance to the wall, vesselness, mask and particles for each region. |
| [cip_registration](programs-scripts.md#cip_registration) | Registers two cases with ANTs: affine and elastic steps, with optional masks. |
