"""Statistics of the intensity of the structures of a label map."""
from dataclasses import dataclass

from cip_python.common.chest_conventions import ChestConventions
from cip_python.utils import LabelHistograms

from .regions import region_of, type_of
from .volume import ImageLike, check_same_shape, load_ct, load_label_map


@dataclass(frozen=True)
class IntensityStatistics:
    """Statistics of the voxels with one value of the label map, in HU.

    The standard deviation is the one of the population. With an even number
    of voxels, the median is the higher one of the two central values.
    """
    region: str
    type: str
    mean: float
    std: float
    min: int
    max: int
    median: int


def compute_intensity_statistics(ct: ImageLike, label_map: ImageLike
                                 ) -> list[IntensityStatistics]:
    """Compute the statistics of the CT for each region and type.

    Counterpart of the tool ComputeIntensityStatistics. Each voxel is counted
    only for its own region: the voxels of the lobes aren't in the lungs.

    Parameters
    ----------
    ct : image
        CT image

    label_map : image
        Label map of the same size

    Returns
    -------
    statistics : list of IntensityStatistics
        One element for each value of the label map other than 0, from the
        lowest to the highest. `pandas.DataFrame` accepts this list.
    """
    ct, label_map = load_ct(ct), load_label_map(label_map)
    check_same_shape(ct, label_map)
    histograms = LabelHistograms(label_map.array, ct.array)
    result = []
    for label in histograms.labels:
        histogram = histograms.select([label])
        result.append(IntensityStatistics(
            ChestConventions.GetChestRegionName(int(region_of(label))),
            ChestConventions.GetChestTypeName(int(type_of(label))),
            float(histogram.mean()), float(histogram.std()),
            int(histogram.min()), int(histogram.max()),
            int(histogram.voxel(histogram.count // 2))))
    return result
