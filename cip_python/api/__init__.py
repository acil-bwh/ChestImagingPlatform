"""Interface of CIP for Python.

    from cip_python import api

    cropped = api.crop_lung("ct.nrrd", "label_map.nrrd", ["LeftLung"])
    cropped.ct.write("left_lung.nrrd")

The functions accept file names, SimpleITK images or `Volume` objects, whose
arrays are indexed as array[x, y, z]. They return `Volume` objects.
"""
from cip_python._lazy import attach

attach(__name__, {
    ".crop_lung": ["CroppedLung", "crop_lung"],
    ".distance_map": ["compute_distance_map"],
    ".intensity_statistics": [
        "IntensityStatistics",
        "compute_intensity_statistics",
    ],
    ".label_maps": [
        "extract_chest_label_map",
        "merge_chest_label_maps",
        "remap_label_map",
    ],
    ".regions": [
        "label_from",
        "parse_region",
        "parse_type",
        "region_is_within",
        "region_of",
        "regions_within",
        "type_of",
    ],
    ".resampling": ["resample_ct", "resample_label_map"],
    ".split_lungs": ["split_left_lung_right_lung"],
    ".volume": ["ImageLike", "Volume"],
})
