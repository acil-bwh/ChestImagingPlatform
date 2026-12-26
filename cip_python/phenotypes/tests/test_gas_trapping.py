import numpy as np

from cip_python.common import ChestConventions
from cip_python.phenotypes.gas_trapping import get_region_masks


def test_region_masks():
    """Global is the whole lung, and the others are its thirds"""
    names = ['UndefinedRegion', 'LeftUpperThird', 'LeftMiddleThird',
             'LeftLowerThird', 'RightUpperThird', 'RightMiddleThird',
             'RightLowerThird', 'UpperThird', 'MiddleThird', 'LowerThird']
    label_map = np.array(
        [ChestConventions.GetChestRegionValueFromName(name) for name in names],
        np.uint16)
    # The voxels with a chest type are part of the regions too
    label_map = np.append(
        label_map, ChestConventions.GetValueFromChestRegionAndType(
            label_map[1], ChestConventions.GetChestTypeValueFromName('Airway')))

    whole, upper, middle, lower = get_region_masks(label_map)

    assert np.flatnonzero(upper).tolist() == [1, 4, 7, 10]
    assert np.flatnonzero(middle).tolist() == [2, 5, 8]
    assert np.flatnonzero(lower).tolist() == [3, 6, 9]
    assert np.array_equal(whole, upper | middle | lower)
