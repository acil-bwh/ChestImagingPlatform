"""Separation of the left and right lungs of a label map."""
import heapq

import numpy as np
from scipy import ndimage

from .volume import ImageLike, Volume, check_same_shape, load_ct, load_label_map

# Voxels to add around the last split to look for the next one
_SEARCH_MARGIN = 10

# Slices without connections after which the last split is not used any more
_MAX_SLICES_SINCE_SPLIT = 10


def split_left_lung_right_lung(ct: ImageLike, label_map: ImageLike,
                               split_radius: int = 1,
                               exponential_coefficient: float = 200.0,
                               exponential_time_constant: float = -700.0
                               ) -> Volume:
    """Separate the lungs in the slices where they touch each other.

    Counterpart of the tool SplitLeftLungRightLung. In each slice, it looks
    for the brightest path between the lungs, from front to back, and removes
    it from the label map.

    Parameters
    ----------
    ct : image
        CT image

    label_map : image
        Label map of the lungs, of the same size

    split_radius : int, optional
        Voxels to remove at each side of the path

    exponential_coefficient, exponential_time_constant : float, optional
        The cost of each voxel of the path is
        coefficient * exp(intensity / time_constant)

    Returns
    -------
    label_map : Volume
        The label map with the lungs separated. Its labels don't change.
    """
    if split_radius < 0:
        raise ValueError("The radius can't be negative")
    ct, label_map = load_ct(ct), load_label_map(label_map)
    check_same_shape(ct, label_map)
    if len(ct.shape) != 3 or min(ct.shape[:2]) < 3:
        raise ValueError("The images must have three dimensions, and at least "
                         "3 voxels in x and y")

    labels = label_map.array.copy()
    whole_slice = _whole_slice_search(ct.shape)
    search, search_z = None, 0
    slices_since_split = _MAX_SLICES_SINCE_SPLIT + 1
    for z in range(ct.shape[2]):
        if not _lungs_touch(labels[:, :, z]):
            slices_since_split += 1
            if slices_since_split > _MAX_SLICES_SINCE_SPLIT + 1:
                search = None
            continue

        while True:
            is_local = search is not None
            if not is_local:
                search, search_z = whole_slice, z
            (x0, x1), (y0, y1), start_x, end_x = search
            costs = _costs(ct.array[x0:x1, y0:y1, search_z],
                           exponential_coefficient, exponential_time_constant)
            path = _minimum_cost_path(costs, (start_x - x0, 0),
                                      (end_x - x0, y1 - y0 - 1))
            removed = _remove_path(labels, [(x + x0, y + y0) for x, y in path],
                                   z, split_radius)
            if not _lungs_touch(labels[:, :, z]):
                # Look near this path in the next slice, which can use the
                # intensities of that slice even if it is not the next one
                # that needs to be split
                search = _search_around(removed, ct.shape, end_x)
                search_z = z + 1
                slices_since_split = 0
                break
            search = None
            if not is_local:
                # It is not possible to split this slice
                break
    return label_map.with_array(labels)


def _lungs_touch(label_slice):
    """Check if a structure crosses the central third of a slice."""
    third = label_slice.shape[0] // 3
    components, _ = ndimage.label(label_slice[third:2 * third] != 0,
                                  structure=np.ones((3, 3)))
    left, right = components[0], components[-1]
    return bool(np.intersect1d(left[left != 0], right[right != 0]).size)


def _whole_slice_search(shape):
    """Get the ranges of x and y of a search, and x for both ends."""
    size_x, size_y = shape[:2]
    first, last = size_x // 3, size_x - size_x // 3
    x0 = max(first - _SEARCH_MARGIN, 0)
    x1 = min(x0 + last - first + 2 * _SEARCH_MARGIN, size_x)
    return (x0, x1), (0, size_y), (first + last) // 2, (first + last) // 2


def _search_around(removed, shape, end_x):
    """Get a search like `_whole_slice_search` around the last path."""
    xs, ys = zip(*removed)
    start_x = xs[ys.index(min(ys))]
    if max(ys) > 0:
        end_x = xs[ys.index(max(ys))]
    ranges = []
    for values, size in ((xs, shape[0]), (ys, shape[1])):
        start = max(min(values) - _SEARCH_MARGIN, 0)
        length = min(max(values) - min(values) + 2 * _SEARCH_MARGIN, size - 1)
        ranges.append((start, min(start + length, size)))
    return ranges[0], ranges[1], start_x, end_x


def _costs(ct_slice, coefficient, time_constant):
    return (coefficient * np.exp(ct_slice / time_constant)).astype(np.uint64)


def _minimum_cost_path(costs, start, end):
    """Get the path between two pixels with the minimum sum of costs.

    There are often several paths with the same cost. As in the C++ code, the
    pixels with the same accumulated cost are visited in the order in which
    they were found.
    """
    size_x, size_y = costs.shape
    # One more pixel at each side, already visited, avoids checking the limits
    stride = size_x + 2
    costs = np.pad(costs, 1).ravel(order="F").tolist()
    visited = np.pad(np.zeros((size_x, size_y), dtype=bool), 1,
                     constant_values=True).ravel(order="F").tolist()
    neighbors = (-stride - 1, -stride, -stride + 1, -1, 1,
                 stride - 1, stride, stride + 1)
    start, end = ((y + 1) * stride + x + 1 for x, y in (start, end))

    accumulated = {start: costs[start]}
    order = {start: 0}
    previous = {}
    queue = [(costs[start], 0, start)]
    while queue:
        cost, _, pixel = heapq.heappop(queue)
        if visited[pixel]:
            continue
        visited[pixel] = True
        if pixel == end:
            break
        for step in neighbors:
            neighbor = pixel + step
            if visited[neighbor]:
                continue
            new_cost = cost + costs[neighbor]
            if neighbor not in accumulated:
                order[neighbor] = len(order)
            elif new_cost >= accumulated[neighbor]:
                continue
            accumulated[neighbor] = new_cost
            previous[neighbor] = pixel
            heapq.heappush(queue, (new_cost, order[neighbor], neighbor))

    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return [(pixel % stride - 1, pixel // stride - 1) for pixel in path]


def _remove_path(labels, path, z, radius):
    """Remove a path from a slice and its two neighbors.

    Returns the pixels of the path where there was something to remove.
    """
    removed = []
    slices = slice(max(z - 1, 0), z + 2)
    for x, y in path:
        block = labels[max(x - radius, 0):x + radius + 1,
                       max(y - radius, 0):y + radius + 1, slices]
        if block.any():
            block[:] = 0
            removed.append((x, y))
    return removed
