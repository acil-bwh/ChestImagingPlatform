"""Distance to the border of the structures of a label map."""
from typing import Literal

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .volume import ImageLike, Volume, load_label_map


def compute_distance_map(label_map: ImageLike,
                         method: Literal["Maurer", "Danielsson"] = "Maurer",
                         downsample_factor: int = 1,
                         interior_is_positive: bool = False,
                         squared_distance: bool = False) -> Volume:
    """Compute the distance in mm to the border of the labels.

    Counterpart of the tool ComputeDistanceMap. All the values of the label
    map other than 0 are considered the same object. The distances are
    negative at one side of the border and positive at the other one. In the
    C++ tool this is also true, except for the method Maurer without the
    option --positive, which gives negative distances at both sides.

    Parameters
    ----------
    label_map : image
        Input label map

    method : str, optional
        "Maurer" gives the exact distance to the nearest voxel of the border
        of the object. "Danielsson" gives an approximation.

    downsample_factor : int, optional
        Compute the map in an image that is this number of times smaller, and
        enlarge the result

    interior_is_positive : bool, optional
        Use positive distances inside the object and negative ones outside,
        instead of the opposite

    squared_distance : bool, optional
        Get the square of the distances

    Returns
    -------
    distance_map : Volume
        Distances, with 32-bit floating point values
    """
    if method not in ("Maurer", "Danielsson"):
        raise ValueError("The method must be Maurer or Danielsson, not %r" %
                         (method,))
    if downsample_factor < 1:
        raise ValueError("The downsample factor can't be less than 1")
    image = load_label_map(label_map).to_sitk()
    if downsample_factor > 1:
        if min(image.GetSize()) < downsample_factor:
            raise ValueError("The image is too small for that downsample "
                             "factor")
        image = _resize(image, [int(s / downsample_factor)
                                for s in image.GetSize()],
                        sitk.sitkNearestNeighbor)

    reduced = Volume.from_sitk(image)
    inside = reduced.array != 0
    if inside.all() or not inside.any():
        raise ValueError("The label map must have both labels and background")
    if method == "Maurer":
        distances = reduced.with_array(_exact_distances(
            inside, reduced.spacing, interior_is_positive, squared_distance))
    else:
        distances = Volume.from_sitk(sitk.SignedDanielssonDistanceMap(
            image, insideIsPositive=interior_is_positive,
            squaredDistance=squared_distance, useImageSpacing=True))

    if downsample_factor > 1:
        distances = Volume.from_sitk(_resize(
            distances.to_sitk(), [s * downsample_factor
                                  for s in distances.shape], sitk.sitkLinear))
    return distances


def _exact_distances(inside, spacing, interior_is_positive, squared):
    # The border are the voxels of the object that share a face or an edge
    # with the background
    neighborhood = ndimage.generate_binary_structure(inside.ndim, 2)
    border = inside & ndimage.binary_dilation(~inside, neighborhood)
    distances = ndimage.distance_transform_edt(~border, sampling=spacing)
    if squared:
        distances *= distances
    distances[inside != interior_is_positive] *= -1
    return distances.astype(np.float32)


def _resize(image, size, interpolator):
    # Like cip::DownsampleImage and cip::UpsampleImage
    spacing = [s * (old / new) for s, old, new in
               zip(image.GetSpacing(), image.GetSize(), size)]
    return sitk.Resample(image, size, sitk.Transform(), interpolator,
                         image.GetOrigin(), spacing, image.GetDirection(), 0)
