from cip_python._lazy import attach

attach(__name__, {
    ".apply_reader_labels": ["LabelsReader"],
    ".classify_image_subtypes": ["ParenchymaSubtypeClassifier"],
    ".distance_feature_extractor": ["DistanceFeatureExtractor"],
    ".distance_feature_extractor_from_ROI": ["DistExtractorFromROI"],
    ".distance_feature_extractor_from_xmlpoints": [
        "DistanceFeatureExtractorFromXML",
    ],
    ".get_ct_patch_from_center": ["Patcher"],
    ".hist_dist_knn": ["HistDistKNN"],
    ".hist_dist_scikit_knn": ["HistDistScikitKNN"],
    ".kde_": ["botev_bandwidth2"],
    ".kde_histogram_feature_extractor": ["kdeHistExtractor"],
    ".kde_histogram_feature_extractor_from_ROI": ["kdeHistExtractorFromROI"],
    ".kde_histogram_feature_extractor_from_xmlpoints": [
        "kdeHistExtractorFromXML",
    ],
    ".localHistogramMapper": ["LocalHistogramModelMapper"],
    ".localHistogramModel": ["LocalHistogramModel"],
    ".local_histogram_emphysema": [
        "LocalHistogramEmphysema",
        "botev_bandwidth",
    ],
    # Names of other packages that were also available here
    "cip_python.common.chest_conventions": ["ChestConventions"],
    "cip_python.common.geometry_topology_data": ["GeometryTopologyData"],
    "cip_python.common.paths": ["Paths"],
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
    "cip_python.segmentation.grid_segmenter": ["GridSegmenter"],
})
