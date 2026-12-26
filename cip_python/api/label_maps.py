"""Operations on label maps.

All of them give each voxel a new value that depends only on the old ones.
They calculate the result for the 65536 possible values, and use it as a table.
"""
from collections.abc import Mapping, Sequence

import numpy as np

from .regions import (ALL_LABELS, RegionLike, TypeLike, label_from,
                      parse_pairs, parse_regions, parse_types, region_of,
                      regions_within, type_of)
from .volume import (LABEL_MAP_DTYPE, ImageLike, Volume, check_same_shape,
                     load_label_map)


def extraction_table(regions: Sequence[RegionLike] = (),
                     types: Sequence[TypeLike] = (),
                     pairs: Sequence[tuple[RegionLike, TypeLike]] = ()
                     ) -> np.ndarray:
    """Get the value that `extract_chest_label_map` gives to each label."""
    label_regions, label_types = region_of(ALL_LABELS), type_of(ALL_LABELS)
    table = np.zeros_like(ALL_LABELS)
    # A pair has priority over a region, and a region over a type. Among the
    # regions, or among the pairs, the first one has priority.
    for t in parse_types(types):
        table[label_types == t] = label_from(0, t)
    for r in reversed(parse_regions(regions)):
        table[regions_within(r)[label_regions]] = r
    for r, t in reversed(parse_pairs(pairs)):
        table[regions_within(r)[label_regions] & (label_types == t)] = \
            label_from(r, t)
    table[0] = 0
    return table


def extract_chest_label_map(label_map: ImageLike,
                            regions: Sequence[RegionLike] = (),
                            types: Sequence[TypeLike] = (),
                            pairs: Sequence[tuple[RegionLike, TypeLike]] = ()
                            ) -> Volume:
    """Keep only some regions and types of a label map.

    Counterpart of the tool ExtractChestLabelMap.

    Parameters
    ----------
    label_map : image
        Input label map

    regions : list, optional
        Regions to keep, with all their parts and any type. The parts get the
        value of the region, without type.

    types : list, optional
        Types to keep, in any region. They are written without region.

    pairs : list of (region, type), optional
        Types to keep only in a region and its parts

    Returns
    -------
    label_map : Volume
        The extracted label map. The rest of the voxels are 0.
    """
    label_map = load_label_map(label_map)
    table = extraction_table(regions, types, pairs)
    return label_map.with_array(table[label_map.array])


def merge_chest_label_maps(
        base: ImageLike, overlay: ImageLike, union: bool = False,
        override_types: Sequence[TypeLike] = (),
        override_regions: Sequence[RegionLike] = (),
        override_pairs: Sequence[tuple[RegionLike, TypeLike]] = (),
        merge_types: Sequence[TypeLike] = (),
        merge_regions: Sequence[RegionLike] = (),
        merge_pairs: Sequence[tuple[RegionLike, TypeLike]] = ()) -> Volume:
    """Merge a label map into another one.

    Counterpart of the tool MergeChestLabelMaps. The rules use the exact
    region of each voxel, without the region hierarchy.

    Parameters
    ----------
    base : image
        Label map to modify

    overlay : image
        Label map with the new labels, of the same size

    union : bool, optional
        Take the labels of both images. Where both have a region, or both have
        a type, the base has priority, but the most specific region is taken if
        one is a part of the other. It can't be used with the other rules.

    override_types, override_regions, override_pairs : list, optional
        They are removed from the base, and then taken from the overlay

    merge_types, merge_regions, merge_pairs : list, optional
        They are taken from the overlay, without removing them from the base

    Returns
    -------
    label_map : Volume
        The merged label map
    """
    base, overlay = load_label_map(base), load_label_map(overlay)
    check_same_shape(base, overlay)
    override_types = parse_types(override_types)
    override_regions = parse_regions(override_regions)
    override_pairs = [label_from(*p) for p in parse_pairs(override_pairs)]
    merge_types = parse_types(merge_types)
    merge_regions = parse_regions(merge_regions)
    merge_pairs = [label_from(*p) for p in parse_pairs(merge_pairs)]
    if union:
        if any((override_types, override_regions, override_pairs, merge_types,
                merge_regions, merge_pairs)):
            raise ValueError("The union can't be combined with other rules")
        return base.with_array(_union(base.array, overlay.array))

    label_regions, label_types = region_of(ALL_LABELS), type_of(ALL_LABELS)

    # Labels to remove from the base. The last rule has priority.
    removal = ALL_LABELS.copy()
    has_type = np.isin(label_types, override_types) & (label_types != 0)
    removal[has_type] = label_regions[has_type]
    has_region = np.isin(label_regions, override_regions)
    removal[has_region] = ALL_LABELS[has_region] & 0xff00
    removal[override_pairs] = label_regions[override_pairs]
    removal[0] = 0

    # Bits to take from the overlay: those of the type, the region or both.
    # The rest are the original ones of the base. The last rule has priority.
    taken = np.zeros_like(ALL_LABELS)
    for types, regions, pairs in (
            (override_types, override_regions, override_pairs),
            (merge_types, merge_regions, merge_pairs)):
        taken[np.isin(label_types, types) & (label_types != 0)] = 0xff00
        taken[np.isin(label_regions, regions)] = 0x00ff
        taken[pairs] = 0xffff
    taken[0] = 0

    taken = taken[overlay.array]
    merged = (base.array & ~taken) | (overlay.array & taken)
    return base.with_array(
        np.where(taken == 0, removal[base.array], merged))


def _union(base, overlay):
    regions = np.arange(256, dtype=LABEL_MAP_DTYPE)
    table = np.repeat(regions[:, np.newaxis], 256, axis=1)
    for r in range(256):
        # The overlay has a part of the region of the base
        table[r, regions_within(r)] = regions[regions_within(r)]
    table[0] = regions
    merged_regions = table[region_of(base), region_of(overlay)]
    base_types = base & 0xff00
    return merged_regions | np.where(base_types != 0, base_types,
                                     overlay & 0xff00)


def remap_label_map(label_map: ImageLike, mapping: Mapping[int, int]
                    ) -> Volume:
    """Change some values of a label map.

    Counterpart of the tool RemapLabelMap.

    Parameters
    ----------
    label_map : image
        Input label map

    mapping : dictionary
        New value of each one of the values to change, as in {515: 15}. The
        values are the complete ones, with region and type (see `label_from`).

    Returns
    -------
    label_map : Volume
        The label map with the new values
    """
    label_map = load_label_map(label_map)
    table = ALL_LABELS.copy()
    for old, new in mapping.items():
        if not (0 <= old < table.size and 0 <= new < table.size):
            raise ValueError("The labels must be between 0 and 65535: %r" %
                             ((old, new),))
        table[old] = new
    return label_map.with_array(table[label_map.array])
