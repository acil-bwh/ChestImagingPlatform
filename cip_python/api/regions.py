"""Chest regions and types of a label map.

The value of a label map is type * 256 + region. The regions have a hierarchy:
a voxel of the left upper lobe belongs to the left lung and to the whole lung
as well. `region_is_within` is the only place of `cip_python.api` where this
is decided, with the same function as `RegionTypeParser`.
"""
from collections.abc import Sequence
from functools import lru_cache
from typing import TypeAlias

import numpy as np

from cip_python.common.chest_conventions import ChestConventions

# Name, such as "LeftLung", or value, such as ChestRegion.LEFTLUNG
RegionLike: TypeAlias = str | int
TypeLike: TypeAlias = str | int

NUMBER_OF_LABELS = 1 << 16
ALL_LABELS = np.arange(NUMBER_OF_LABELS, dtype=np.uint16)


def _parse(value, value_from_name, description):
    if isinstance(value, str):
        try:
            return int(value_from_name(value))
        except KeyError:
            raise ValueError("'%s' is not a chest %s" %
                             (value, description)) from None
    if isinstance(value, (int, np.integer)) and 0 <= value <= 255:
        return int(value)
    raise ValueError("%r is not a chest %s: use its name or a number between "
                     "0 and 255" % (value, description))


def parse_region(region: RegionLike) -> int:
    """Get the value of a chest region from its name or its value."""
    return _parse(region, ChestConventions.GetChestRegionValueFromName,
                  "region")


def parse_type(chest_type: TypeLike) -> int:
    """Get the value of a chest type from its name or its value."""
    return _parse(chest_type, ChestConventions.GetChestTypeValueFromName,
                  "type")


def parse_regions(regions: Sequence[RegionLike]) -> list[int]:
    """Get the values of several chest regions."""
    return [parse_region(r) for r in _sequence(regions)]


def parse_types(chest_types: Sequence[TypeLike]) -> list[int]:
    """Get the values of several chest types."""
    return [parse_type(t) for t in _sequence(chest_types)]


def parse_pairs(pairs: Sequence[tuple[RegionLike, TypeLike]]
                ) -> list[tuple[int, int]]:
    """Get the values of several (region, type) pairs."""
    result = []
    for pair in _sequence(pairs):
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError("%r is not a (region, type) pair" % (pair,))
        result.append((parse_region(pair[0]), parse_type(pair[1])))
    return result


def _sequence(values):
    # Without this check, a name would be read letter by letter
    if isinstance(values, str):
        raise ValueError("Write several names as a list, as in ['%s']" %
                         values)
    return values


def region_is_within(region: RegionLike, superior: RegionLike) -> bool:
    """Check if a region is the same as another one or a part of it."""
    return bool(_hierarchy()[parse_region(region), parse_region(superior)])


@lru_cache(maxsize=None)
def _hierarchy():
    # Table with the answers for [region, superior]
    check = ChestConventions.CheckSubordinateSuperiorChestRegionRelationship
    table = np.array([[check(region, superior) for superior in range(256)]
                      for region in range(256)])
    table.flags.writeable = False
    return table


def regions_within(superior: RegionLike) -> np.ndarray:
    """Get a table that is True for the regions that belong to another one."""
    return _hierarchy()[:, parse_region(superior)]


def label_from(region: RegionLike, chest_type: TypeLike) -> int:
    """Get the value of a label map for a region and a type."""
    return parse_type(chest_type) * 256 + parse_region(region)


def region_of(labels):
    """Get the region of one or several values of a label map."""
    return labels & 255


def type_of(labels):
    """Get the type of one or several values of a label map."""
    return labels >> 8
