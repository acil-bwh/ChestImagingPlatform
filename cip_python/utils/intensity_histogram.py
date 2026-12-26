"""Statistics of the intensity of many structures, reading the images once."""
import numpy as np

# Voxels that are read each time. The temporary arrays have this size, and not
# the one of the image.
_CHUNK = 1 << 22
# Largest table of labels and intensities, with 8 bytes for each element
_MAX_TABLE_SIZE = 1 << 24


def chunks(*arrays):
    """Divide arrays of the same shape in parts, without copying them if they
    are contiguous in memory."""
    order = "F" if arrays[0].flags.f_contiguous else "C"
    arrays = [array.reshape(-1, order=order) for array in arrays]
    for start in range(0, arrays[0].size, _CHUNK):
        yield tuple(array[start:start + _CHUNK] for array in arrays)


class IntensityHistogram:
    """Different intensities of a structure, and voxels with each of them.

    The statistics are the same as those of NumPy and SciPy for the array with
    all the voxels.

    Parameters
    ----------
    values : array, shape ( N )
        Different intensities, in ascending order

    counts : array, shape ( N )
        Number of voxels with each intensity
    """
    def __init__(self, values, counts):
        self.values = values
        self.counts = counts
        self.count = int(counts.sum())

    @classmethod
    def from_voxels(cls, voxels):
        """Create the histogram from the intensity of each voxel."""
        return cls(*np.unique(voxels, return_counts=True))

    def select(self, selected):
        """Get the histogram with only some of its values.

        Parameters
        ----------
        selected : boolean array, shape ( N )
            For example, `histogram.values < -950`
        """
        return IntensityHistogram(self.values[selected], self.counts[selected])

    def sum(self, values):
        """Add a quantity for all the voxels, given for each intensity."""
        return np.sum(values * self.counts)

    def fraction(self, selected):
        """Get the fraction of voxels with some of the values."""
        return float(self.counts[selected].sum()) / self.count

    def mean(self):
        return self.sum(self.values.astype(np.float64)) / self.count

    def std(self):
        return np.sqrt(self._moment(2))

    def _moment(self, order):
        return self.sum((self.values - self.mean()) ** order) / self.count

    def _is_constant(self):
        # The same criterion as SciPy
        return self._moment(2) <= (np.finfo(np.float64).eps *
                                   self.mean()) ** 2

    def skewness(self):
        """Get the skewness, corrected for statistical bias."""
        if self._is_constant():
            return np.nan
        n = float(self.count)
        skewness = self._moment(3) / self._moment(2) ** 1.5
        if n > 2:
            skewness *= np.sqrt((n - 1) * n) / (n - 2)
        return skewness

    def kurtosis(self):
        """Get the excess kurtosis, corrected for statistical bias."""
        if self._is_constant():
            return np.nan
        n = float(self.count)
        kurtosis = self._moment(4) / self._moment(2) ** 2
        if n > 3:
            return ((n ** 2 - 1) * kurtosis - 3 * (n - 1) ** 2) / \
                ((n - 2) * (n - 3))
        return kurtosis - 3

    def voxel(self, position):
        """Get the intensity in this position of the sorted voxels."""
        return float(self.values[np.searchsorted(np.cumsum(self.counts),
                                                 position, side="right")])

    def percentile(self, percentage):
        """Get a percentile, with linear interpolation."""
        position = percentage / 100 * (self.count - 1)
        lower = int(position)
        weight = position - lower
        first = self.voxel(lower)
        last = self.voxel(min(lower + 1, self.count - 1))
        # In this order, like NumPy, to get the same digits
        if weight >= 0.5:
            return last - (last - first) * (1 - weight)
        return first + (last - first) * weight

    def median(self):
        n = self.count
        return (self.voxel((n - 1) // 2) + self.voxel(n // 2)) / 2

    def mode(self, minimum=None):
        """Get the most frequent intensity, or the lowest one of them.

        Parameters
        ----------
        minimum : int, optional
            Count the lower intensities as this one

        Returns
        -------
        mode : int
            None if the intensities aren't whole numbers, because each voxel
            can have a different one
        """
        if not np.issubdtype(self.values.dtype, np.integer):
            return None
        values, counts = self.values, self.counts
        if minimum is not None and values[0] < minimum:
            low = values <= minimum
            values = np.concatenate(([minimum], values[~low]))
            counts = np.concatenate(([counts[low].sum()], counts[~low]))
        return int(values[np.argmax(counts)])

    def min(self):
        return self.values[0]

    def max(self):
        return self.values[-1]


class LabelHistograms:
    """Histogram of the intensity for each value of a label map.

    Parameters
    ----------
    labels : array
        Label map, with whole numbers in the interval [0, 65535]. The voxels
        with 0 have no structure.

    image : array, optional
        Image of the same shape. Without it, only the voxels are counted.
    """
    def __init__(self, labels, image=None):
        if labels.dtype != np.uint16:
            converted = labels.astype(np.uint16)
            if not np.array_equal(converted, labels):
                raise ValueError("The label map must have whole numbers "
                                 "between 0 and 65535")
            labels = converted
        self._labels = labels
        self._image = image
        self._counts = np.zeros(1 << 16, np.int64)
        for part, in chunks(labels):
            self._counts += np.bincount(part, minlength=1 << 16)
        self._table = None
        #: Values of the label map other than 0, in ascending order
        self.labels = np.flatnonzero(self._counts[1:]) + 1
        if image is not None and image.dtype != bool and \
                np.can_cast(image.dtype, np.int64) and self.labels.size:
            self._count_intensities()

    def _count_intensities(self):
        present = self.labels
        rows = np.zeros(1 << 16, np.int64)
        rows[present] = np.arange(present.size)
        lowest, highest = int(self._image.min()), int(self._image.max())
        width = highest - lowest + 1
        if width * present.size > _MAX_TABLE_SIZE:
            return
        table = np.zeros(width * present.size, np.int64)
        for labels, image in chunks(self._labels, self._image):
            inside = labels != 0
            positions = rows[labels[inside]] * width
            positions += image[inside]
            positions -= lowest
            table += np.bincount(positions, minlength=table.size)
        self._table = table.reshape(present.size, width)
        self._rows = rows
        self._values = np.arange(
            lowest, highest + 1).astype(self._image.dtype)

    @property
    def has_image(self):
        return self._image is not None

    def count(self, labels):
        """Get the number of voxels with some values of the label map."""
        return int(self._counts[self._present(labels)].sum())

    def select(self, labels):
        """Get the histogram of the voxels with some values of the label map,
        which can't be 0."""
        labels = self._present(labels)
        if self._table is None:
            # Images without whole numbers
            table = np.zeros(1 << 16, dtype=bool)
            table[labels] = True
            return IntensityHistogram.from_voxels(
                self._image[table[self._labels]])
        counts = self._table[self._rows[labels]].sum(axis=0)
        present = np.flatnonzero(counts)
        return IntensityHistogram(self._values[present], counts[present])

    def _present(self, labels):
        labels = np.unique(np.asarray(labels, dtype=np.int64))
        return labels[self._counts[labels] > 0]
