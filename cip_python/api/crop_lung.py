"""Crop a CT image and its label map around some chest regions.

    python -m cip_python.api.crop_lung --ict ct.nrrd --ilm label_map.nrrd \\
        --cipr LeftLung --padding 5,5,5 --oct cropped_ct.nrrd
"""
import argparse
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from .label_maps import extraction_table
from .regions import RegionLike, TypeLike
from .volume import (CT_DTYPE, ImageLike, Volume, check_same_shape, load_ct,
                     load_label_map)


class CroppedLung(NamedTuple):
    """Result of `crop_lung`."""
    ct: Volume
    label_map: Volume


def crop_lung(ct: ImageLike, label_map: ImageLike,
              regions: Sequence[RegionLike] = (),
              types: Sequence[TypeLike] = (),
              pairs: Sequence[tuple[RegionLike, TypeLike]] = (),
              padding: Sequence[int] = (0, 0, 0),
              mask_value: int | None = 0) -> CroppedLung:
    """Crop a CT image and its label map around some regions and types.

    Counterpart of the tool CropLung.

    Parameters
    ----------
    ct : image
        CT image

    label_map : image
        Label map of the same size

    regions : list, optional
        Regions to include in the crop, with all their parts

    types : list, optional
        Types to include in the crop, in any region

    pairs : list of (region, type), optional
        Types to include in the crop only for a region and its parts

    padding : three ints, optional
        Voxels to add at both sides of x, y and z, without leaving the image

    mask_value : int, optional
        Value for the voxels of the CT that are 0 in the label map. Like in
        the C++ tool, the voxels of other regions keep their intensity. Use
        None to keep the intensity of all the voxels.

    Returns
    -------
    ct, label_map : Volume
        The cropped images. The label map keeps all its labels.
    """
    ct, label_map = load_ct(ct), load_label_map(label_map)
    check_same_shape(ct, label_map)
    padding = [int(p) for p in padding]
    if len(padding) != len(ct.shape) or min(padding) < 0:
        raise ValueError("The padding must have a number of voxels for each "
                         "dimension of the image")
    if not (regions or types or pairs):
        raise ValueError("Choose at least one region, type or pair")

    selected = extraction_table(regions, types, pairs)[label_map.array] != 0
    box = []
    for axis, size in enumerate(ct.shape):
        others = tuple(a for a in range(selected.ndim) if a != axis)
        indices = np.flatnonzero(selected.any(axis=others))
        if indices.size == 0:
            raise ValueError("The label map does not have any of the regions "
                             "and types to crop")
        box.append(slice(max(int(indices[0]) - padding[axis], 0),
                         min(int(indices[-1]) + padding[axis] + 1, size)))
    box = tuple(box)

    cropped_labels = label_map.array[box].copy()
    cropped_ct = ct.array[box].copy()
    if mask_value is not None:
        limits = np.iinfo(CT_DTYPE)
        if not limits.min <= mask_value <= limits.max:
            raise ValueError("The mask value must be between %d and %d" %
                             (limits.min, limits.max))
        cropped_ct[cropped_labels == 0] = mask_value
    return CroppedLung(_crop_of(ct, box, cropped_ct),
                       _crop_of(label_map, box, cropped_labels))


def _crop_of(volume, box, array):
    offset = np.array([b.start for b in box]) * volume.spacing
    direction = np.reshape(volume.direction, (len(box), len(box)))
    return Volume(array, volume.spacing, volume.origin + direction @ offset,
                  volume.direction)


def _names(text):
    return [name.strip() for name in text.split(",") if name.strip()]


def main(arguments=None):
    parser = argparse.ArgumentParser(
        prog="python -m cip_python.api.crop_lung",
        description="Crop a CT image and its label map around some chest "
        "regions. The options are the same as in the C++ tool CropLung.")
    parser.add_argument("--ict", required=True, help="Input CT image")
    parser.add_argument("--ilm", required=True, help="Input label map")
    parser.add_argument("--oct", help="Output CT image")
    parser.add_argument("--olm", help="Output label map")
    parser.add_argument("--cipr", "--regions", type=_names, default=[],
                        help="Regions to crop, separated by commas")
    parser.add_argument("--cipt", "--types", type=_names, default=[],
                        help="Types to crop, separated by commas")
    parser.add_argument("--rpair", type=_names, default=[],
                        help="Regions of the region-type pairs to crop")
    parser.add_argument("-w", "--tpair", type=_names, default=[],
                        help="Types of the region-type pairs to crop")
    parser.add_argument("-p", "--padding", default="0,0,0",
                        help="Voxels to add in x,y,z (default: %(default)s)")
    parser.add_argument("-m", "--maskFlag", type=int, choices=[0, 1],
                        default=1, help="Change the voxels of the CT that are "
                        "0 in the label map (default: %(default)s)")
    parser.add_argument("-v", "--value", type=int, default=0,
                        help="Value for those voxels (default: %(default)s)")
    options = parser.parse_args(arguments)
    if not (options.oct or options.olm):
        parser.error("Choose at least one output, --oct or --olm")
    if len(options.rpair) != len(options.tpair):
        parser.error("--rpair and --tpair must have the same number of values")
    try:
        cropped = crop_lung(
            options.ict, options.ilm, options.cipr, options.cipt,
            list(zip(options.rpair, options.tpair)),
            [int(p) for p in options.padding.split(",")],
            options.value if options.maskFlag else None)
    except ValueError as error:
        parser.error(str(error))
    if options.oct:
        cropped.ct.write(options.oct)
    if options.olm:
        cropped.label_map.write(options.olm)


if __name__ == "__main__":
    main()
