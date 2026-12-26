import numpy as np
import pytest
from scipy import stats

from cip_python.utils import IntensityHistogram, LabelHistograms
from cip_python.utils import intensity_histogram

random = np.random.default_rng(0)
VOXELS = {
    "normal": random.normal(-850, 60, 10001).astype(np.int16),
    "even number": random.integers(-1000, -900, 1000).astype(np.int16),
    "outliers": np.array([-32768, 32767, 0, 0, 5], dtype=np.int16),
    "positive": np.array([7, 9, 9, 30], dtype=np.int16),
    "constant": np.full(20, -950, dtype=np.int16),
    "one voxel": np.array([-870], dtype=np.int16),
    "two voxels": np.array([-870, -860], dtype=np.int16),
    "three voxels": np.array([-870, -860, -700], dtype=np.int16),
    "real numbers": random.normal(-850, 60, 1001),
}


@pytest.mark.filterwarnings("ignore:Precision loss")
@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.filterwarnings("ignore:One or more sample")
@pytest.mark.parametrize("name", VOXELS)
def test_statistics(name):
    histogram = IntensityHistogram.from_voxels(VOXELS[name])
    # The percentiles of NumPy can overflow with integers
    voxels = VOXELS[name].astype(np.float64)
    assert histogram.count == voxels.size
    computed = [histogram.mean(), histogram.std(), histogram.median(),
                histogram.min(), histogram.max(), histogram.percentile(10),
                histogram.percentile(15), histogram.skewness(),
                histogram.kurtosis()]
    expected = [voxels.mean(), voxels.std(), np.median(voxels), voxels.min(),
                voxels.max(), np.percentile(voxels, 10),
                np.percentile(voxels, 15), stats.skew(voxels, bias=False),
                stats.kurtosis(voxels, bias=False)]
    np.testing.assert_allclose(computed, expected, rtol=1e-9, atol=1e-9)
    assert histogram.fraction(histogram.values < -870) == \
        np.sum(voxels < -870) / voxels.size


def test_mode():
    voxels = VOXELS["normal"]
    assert IntensityHistogram.from_voxels(voxels).mode() == \
        np.bincount(voxels + 5000).argmax() - 5000
    # The lowest one of those with the same frequency
    histogram = IntensityHistogram.from_voxels(
        np.array([4, 4, 1, 1, 9, -4000, -3500, -3000], dtype=np.int16))
    assert histogram.mode() == 1
    assert histogram.mode(minimum=-3000) == -3000
    assert IntensityHistogram.from_voxels(VOXELS["real numbers"]).mode() is \
        None


@pytest.mark.parametrize("image_type", [np.int16, np.int32, np.uint8,
                                        np.uint64, np.float32])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("table_size", [0, 1 << 24])
def test_label_histograms(monkeypatch, image_type, order, table_size):
    # With a small part, the images are read in several ones
    monkeypatch.setattr(intensity_histogram, "_CHUNK", 1000)
    monkeypatch.setattr(intensity_histogram, "_MAX_TABLE_SIZE", table_size)
    shape = (20, 21, 22)
    labels = random.choice([0, 1, 9, 770, 65535], shape).astype(np.uint16)
    image = random.normal(100, 20, shape).astype(image_type)
    histograms = LabelHistograms(labels.copy(order), image)
    for selected in ([1], [9, 770], [1, 65535, 5], [5], []):
        mask = np.isin(labels, selected)
        histogram = histograms.select(selected)
        values, counts = np.unique(image[mask], return_counts=True)
        np.testing.assert_array_equal(histogram.values, values)
        np.testing.assert_array_equal(histogram.counts, counts)
        assert histogram.values.dtype == image.dtype
        assert histograms.count(selected) == histogram.count == mask.sum()


def test_labels_of_other_types():
    image = np.array([1, 2, 3], dtype=np.int16)
    for data_type in (np.int64, np.uint8, np.float64):
        histograms = LabelHistograms(np.array([1, 0, 1], data_type), image)
        assert histograms.select([1]).mean() == 2
    for wrong in ([1.5, 0, 1], [-1, 0, 1], [70000, 0, 1]):
        with pytest.raises(ValueError, match="whole numbers"):
            LabelHistograms(np.array(wrong), image)


def test_empty_label_map():
    labels = np.zeros((3, 3), np.uint16)
    histograms = LabelHistograms(labels, np.ones((3, 3), np.int16))
    assert histograms.count([1]) == histograms.select([1]).count == 0
