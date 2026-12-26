from cip_python._lazy import attach

attach(__name__, {
    ".WeightedFeatureMapDensity": [
        "ExpoentialWeightedFeatureMapDensity",
        "WeightedFeatureMapDensity",
    ],
    ".anonymize_dicom": ["anonymize_dicom"],
    ".apply_label_from_classification": ["apply_label_from_classification"],
    ".cluster_particles": [
        "ClusterParticles",
        "LeftRightParticleLabeling",
        "LobeParticleLabeling",
    ],
    ".compute_dice_coefficient": ["compute_dice_coefficient"],
    ".feature_maps": ["FeatureMap", "PolynomialFeatureMap"],
    ".generate_CLIs_description": ["generate_CLIs_description"],
    ".generate_overlay_image": ["generate_overlay_image"],
    ".get_closest_cases": ["getClosestCases", "getRandomCases"],
    ".get_mi_similarity_vec": ["getMISimilarityVec"],
    ".intensity_histogram": ["IntensityHistogram", "LabelHistograms"],
    ".interpolate_volume": ["InterpolateVolume"],
    ".isotropic_dicom_converter": ["IsotropicDicomConverter"],
    ".monogenic_signal_2D": ["MonogenicSignal2D"],
    ".polynomial_feature_map": ["polynomial_feature_map"],
    ".query_dicom_directories": [
        "formatted_line_from_dicom_info",
        "get_file_in_dir",
        "print_dicom_tags",
        "print_info_to_file",
        "print_info_to_screen",
        "query_dicom_directories",
    ],
    ".quick_airway_vessel_segmentation": ["quickAirwayVesselSegmentator"],
    ".read_geometrytopologypoint_write_dataframe": [
        "ReadGeometryTopologyPointWriteDataFrame",
    ],
    ".read_geometrytopologypoint_write_polydata": [
        "ReadGeometryTopologyPointWritePolyData",
    ],
    ".read_nrrds_write_vtk": ["ReadNRRDsWriteVTK"],
    ".region_type_parser": ["RegionTypeParser"],
    ".remap_lm": ["remap_lm"],
    ".tool_runner": ["ToolError", "find_tool", "run_tool"],
    ".weighted_feature_map_densities": ["ExpWeightedFeatureMapDensity"],
    # Names of other packages that were also available here
    "cip_python.common.chest_conventions": ["ChestConventions"],
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
})
