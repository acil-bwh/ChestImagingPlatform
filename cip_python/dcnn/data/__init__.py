from cip_python._lazy import attach

attach(__name__, {
    ".data_augmentor": ["DataAugmentor"],
    ".data_processing": ["DataProcessing"],
    ".h5_manager": ["H5Manager"],
})
