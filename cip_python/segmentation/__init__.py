from cip_python._lazy import attach

attach(__name__, {
    ".chest_partition": ["ChestPartition"],
    ".comput_image_similarity": [
        "blur_image",
        "compute_image_gradient",
        "compute_image_similarity",
        "compute_simple_mask",
    ],
    ".construct_chest_atlas": ["construct_probabilistic_atlas"],
    ".gaussian_rician": [
        "compute_gauss_centered_rician_negloglikelihood",
        "compute_gauss_noncentered_rician_negloglikelihood",
        "gauss_centered_rician_pdf",
        "gauss_noncentered_rician_pdf",
    ],
    ".grid_segmenter": ["GridSegmenter"],
    ".lung_splitter": ["LungSplitter"],
    ".nodule_segmenter": ["NoduleSegmenter"],
    ".register_tobase_get_closest": [
        "clean_ct",
        "compute_ct_mask_similarity",
        "compute_ct_mask_similarity_withlabel",
        "compute_dice_similarity_from_filenames",
        "compute_dice_with_transfo",
        "compute_edge_mask",
        "compute_similarity_from_filenames",
        "crop_ct_to_moving_mask",
        "register_2d_ct",
        "register_tobase_get_closest",
    ],
    ".slic_segmenter": ["SlicSegmenter"],
    # Names of other packages that were also available here
    "cip_python.common.chest_conventions": ["ChestConventions"],
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
    "cip_python.utils.get_closest_cases": ["getClosestCases"],
})
