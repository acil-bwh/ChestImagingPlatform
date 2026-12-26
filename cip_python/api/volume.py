"""Images of the CIP interface.

Every array of `cip_python.api` is indexed as array[x, y, z], the order of
`ImageReaderWriter` and of the C++ code. SimpleITK arrays use [z, y, x], and
the conversion is done only in this module.
"""
import os
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import SimpleITK as sitk

CT_DTYPE = np.dtype(np.int16)
LABEL_MAP_DTYPE = np.dtype(np.uint16)

_SITK_TYPES = {CT_DTYPE: sitk.sitkInt16, LABEL_MAP_DTYPE: sitk.sitkUInt16}


@dataclass(eq=False)
class Volume:
    """Image with its position in space.

    Attributes
    ----------
    array : array, shape ( X, Y, Z )
        Values of the voxels

    spacing : tuple of floats
        Size of the voxels in mm, for x, y and z

    origin : tuple of floats
        Position of the first voxel in mm (LPS coordinates)

    direction : tuple of floats
        Matrix with the directions of the axes in its columns, row by row as in
        SimpleITK. By default, the axes of the image are those of the space.
    """
    array: np.ndarray
    spacing: tuple[float, ...] | None = None
    origin: tuple[float, ...] | None = None
    direction: tuple[float, ...] | None = None

    def __post_init__(self):
        n = self.array.ndim
        self.spacing = _vector(self.spacing, np.ones(n), "spacing")
        self.origin = _vector(self.origin, np.zeros(n), "origin")
        self.direction = _vector(self.direction, np.eye(n), "direction")

    @property
    def shape(self):
        return self.array.shape

    def with_array(self, array):
        """Get an image in the same position with other values."""
        if array.shape != self.shape:
            raise ValueError("The new array has the shape %s instead of %s" %
                             (array.shape, self.shape))
        return Volume(array, self.spacing, self.origin, self.direction)

    @classmethod
    def from_sitk(cls, image):
        """Create a volume from a SimpleITK image."""
        return cls(sitk.GetArrayFromImage(image).T, image.GetSpacing(),
                   image.GetOrigin(), image.GetDirection())

    def to_sitk(self):
        """Get the volume as a SimpleITK image."""
        image = sitk.GetImageFromArray(self.array.T)
        image.SetSpacing(self.spacing)
        image.SetOrigin(self.origin)
        image.SetDirection(self.direction)
        return image

    @classmethod
    def read(cls, file_name):
        """Read an image with the type of values that it has in the file."""
        return cls.from_sitk(sitk.ReadImage(os.fspath(file_name)))

    def write(self, file_name):
        """Write the image, with compression."""
        sitk.WriteImage(self.to_sitk(), os.fspath(file_name), True)


# All the functions accept any of these as an image
ImageLike: TypeAlias = Volume | sitk.Image | str | os.PathLike


def _vector(values, default, name):
    values = tuple(float(v) for v in np.ravel(
        default if values is None else values))
    if len(values) != default.size:
        raise ValueError("The %s has %d values instead of %d" %
                         (name, len(values), default.size))
    return values


def load_image(image: ImageLike) -> Volume:
    """Get an image with the type of values that it has."""
    if isinstance(image, Volume):
        return image
    if isinstance(image, sitk.Image):
        return Volume.from_sitk(image)
    if isinstance(image, (str, os.PathLike)):
        return Volume.read(image)
    raise TypeError("The images must be a Volume, a SimpleITK image or a file "
                    "name, not %s" % type(image).__name__)


def _load(image, dtype, description):
    if isinstance(image, (str, os.PathLike)):
        # The conversion of the values is the one of the C++ tools
        return Volume.from_sitk(
            sitk.ReadImage(os.fspath(image), _SITK_TYPES[dtype]))
    image = load_image(image)
    if image.array.dtype == dtype:
        return image

    limits = np.iinfo(dtype)
    array = image.array
    if array.size and not (array.min() >= limits.min and
                           array.max() <= limits.max):
        raise ValueError("The %s has values out of the range [%d, %d]" %
                         (description, limits.min, limits.max))
    converted = array.astype(dtype)
    if not np.array_equal(converted, array):
        raise ValueError("The %s must have whole numbers" % description)
    return image.with_array(converted)


def load_ct(image: ImageLike) -> Volume:
    """Get a CT image with 16-bit signed values, reading it if needed."""
    return _load(image, CT_DTYPE, "CT image")


def load_label_map(image: ImageLike) -> Volume:
    """Get a label map with 16-bit unsigned values, reading it if needed."""
    return _load(image, LABEL_MAP_DTYPE, "label map")


def check_same_shape(first, second):
    """Raise an error if two images can't be compared voxel by voxel."""
    if first.shape != second.shape:
        raise ValueError("The images have different sizes: %s and %s" %
                         (first.shape, second.shape))
