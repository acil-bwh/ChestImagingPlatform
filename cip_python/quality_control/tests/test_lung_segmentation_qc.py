import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')

from cip_python.common import ChestConventions
from cip_python.quality_control.lung_segmentation_qc import LungSegmentationQC


def test_partial_lung_montage(tmp_path):
    """The montage shows the CT in gray and the label map in color"""
    ct = np.full((40, 30, 20), 50, np.int16)
    label_map = np.zeros(ct.shape, np.uint16)
    for i, side in enumerate(('Right', 'Left')):
        for j, third in enumerate(('Lower', 'Middle', 'Upper')):
            lung = slice(4 + 18 * i, 18 + 18 * i), slice(5, 25), slice(
                2 + 5 * j, 7 + 5 * j)
            ct[lung] = -850
            label_map[lung] = ChestConventions.GetChestRegionValueFromName(
                side + third + 'Third')

    output = tmp_path / 'montage.png'
    LungSegmentationQC().execute(
        ct, str(output), qc_requested=['leftLung', 'rightLung'],
        num_images_per_region=2, in_partial=label_map, resolution=50,
        spacing=[1.0, 1.0, 1.0])
    matplotlib.pyplot.close('all')

    red, green, blue = np.moveaxis(
        matplotlib.image.imread(output)[..., :3], -1, 0)
    assert ((abs(red - green) > 0.1) | (abs(green - blue) > 0.1)).mean() > 0.01
