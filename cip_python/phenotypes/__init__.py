from cip_python._lazy import attach

attach(__name__, {
    ".biomechanical_phenotypes": ["BiomechanicalPhenotypes"],
    ".body_composition_phenotypes": ["BodyCompositionPhenotypes"],
    ".bronchiectasis": ["Bronchiectasis"],
    ".diaphragm_thickness": ["DiaphragmThickness"],
    ".emphysema_severity": ["EmphysemaSeverityIndex"],
    ".nodule_phenotypes": [
        "FirstOrderStatistics",
        "GeometricalMeasures",
        "MorphologyStatistics",
        "NodulePhenotypes",
        "ParenchymalVolume",
        "RenyiDimensions",
        "TextureGLCM",
        "TextureGLRL",
        "get_all_features",
        "get_nodule_information",
        "ras_to_lps",
        "run_lung_segmentation",
        "write_csv_first_row",
    ],
    ".parenchyma_phenotypes": ["ParenchymaPhenotypes"],
    ".phenotypes": ["Phenotypes"],
    ".vasculature_phenotypes": ["VasculaturePhenotypes"],
    # Names of other packages that were also available here
    "cip_python.common.chest_conventions": ["ChestConventions"],
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
    "cip_python.segmentation.nodule_segmenter": ["NoduleSegmenter"],
    "cip_python.utils.region_type_parser": ["RegionTypeParser"],
})
