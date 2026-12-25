from cip_python._lazy import attach

attach(__name__, {
    ".h5_dataset_store": ["Axis", "H5DatasetStore", "H5DatasetStoreTests"],
    ".image_reader_writer": ["ImageReaderWriter"],
    ".volume_file": ["VolumeFile"],
})
