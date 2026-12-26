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
    negative inside the object and positive outside.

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
    # The positions of the nearest voxels of the border use half of the memory
    # of the distances that SciPy computes
    nearest = ndimage.distance_transform_edt(
        ~border, sampling=spacing, return_distances=False, return_indices=True)
    distances = np.empty(inside.shape, np.float32)
    grid = np.ogrid[tuple(slice(size) for size in inside.shape[1:])]
    for i in range(inside.shape[0]):
        squares = sum(((position - own) * step) ** 2 for position, own, step in
                      zip(nearest[:, i], (i, *grid), spacing))
        distances[i] = squares if squared else np.sqrt(squares)
    np.negative(distances, out=distances,
                where=inside != interior_is_positive)
    return distances


def _resize(image, size, interpolator):
    # Like cip::DownsampleImage and cip::UpsampleImage
    spacing = [s * (old / new) for s, old, new in
               zip(image.GetSpacing(), image.GetSize(), size)]
    return sitk.Resample(image, size, sitk.Transform(), interpolator,
                         image.GetOrigin(), spacing, image.GetDirection(), 0)
