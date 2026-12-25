from cip_python._lazy import attach

attach(__name__, {
    ".vasculature_qc": ["VasculatureQualityControl"],
    ".xml_points_qc": ["xMLPointsQC"],
    # Names of other packages that were also available here
    "cip_python.classification.get_ct_patch_from_center": ["Patcher"],
    "cip_python.common.chest_conventions": ["ChestConventions"],
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
})
