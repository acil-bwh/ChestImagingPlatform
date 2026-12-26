"""Interface of CIP for Python.

    from cip_python import api

    cropped = api.crop_lung("ct.nrrd", "label_map.nrrd", ["LeftLung"])
    cropped.ct.write("left_lung.nrrd")

The functions accept file names, SimpleITK images or `Volume` objects, whose
arrays are indexed as array[x, y, z]. They return `Volume` objects.
"""
from cip_python._lazy import attach

attach(__name__, {
    ".regions": [
        "label_from",
        "parse_region",
        "parse_type",
        "region_is_within",
        "region_of",
        "regions_within",
        "type_of",
    ],
    ".volume": ["ImageLike", "Volume"],
})
