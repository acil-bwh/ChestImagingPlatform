"""Resampling of CT images and label maps."""
import os
from collections.abc import Sequence
from typing import TypeAlias

import SimpleITK as sitk

from .volume import ImageLike, Volume, load_ct, load_image, load_label_map

# Transform, or name of a file with it
TransformLike: TypeAlias = sitk.Transform | str | os.PathLike


def resample_ct(ct: ImageLike, reference: ImageLike,
                transforms: TransformLike | Sequence[TransformLike] = (),
                invert_first: bool = False) -> Volume:
    """Resample a CT image with linear interpolation.

    Counterpart of the tool ResampleCT.

    Parameters
    ----------
    ct : image
        CT image to resample

    reference : image
        Image with the size and position of the result

    transforms : transform or list of transforms, optional
        Transforms from the space of the reference to the space of the CT.
        When there are several, the last one is applied first.

    invert_first : bool, optional
        Use the inverse of the first transform of the list

    Returns
    -------
    ct : Volume
        The resampled image. The voxels outside the original one are 0.
    """
    return _resample(load_ct(ct), reference, transforms, invert_first,
                     sitk.sitkLinear)


def resample_label_map(label_map: ImageLike, reference: ImageLike,
                       transforms: TransformLike | Sequence[TransformLike] = (),
                       invert_first: bool = False) -> Volume:
    """Resample a label map with the value of the nearest voxel.

    Counterpart of the tool ResampleLabelMap. The parameters are the same as
    in `resample_ct`.
    """
    return _resample(load_label_map(label_map), reference, transforms,
                     invert_first, sitk.sitkNearestNeighbor)


def _resample(volume, reference, transforms, invert_first, interpolator):
    reference = load_image(reference)
    if isinstance(transforms, (sitk.Transform, str, os.PathLike)):
        transforms = [transforms]
    transforms = [t if isinstance(t, sitk.Transform) else
                  sitk.ReadTransform(os.fspath(t)) for t in transforms]
    if invert_first:
        if not transforms:
            raise ValueError("There is no transform to invert")
        transforms[0] = transforms[0].GetInverse()
    transform = sitk.CompositeTransform(len(reference.shape))
    for t in transforms:
        transform.AddTransform(t)
    return Volume.from_sitk(sitk.Resample(
        volume.to_sitk(), reference.shape, transform, interpolator,
        reference.origin, reference.spacing, reference.direction, 0))
