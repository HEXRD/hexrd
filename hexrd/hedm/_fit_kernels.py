"""Native kernels with checked exact-arithmetic fast paths for spot extraction."""

import numpy as np
from numba import njit  # type: ignore[attr-defined]


@njit(cache=True, nogil=True)
def _root(parents: np.ndarray, i: int) -> int:
    while i != parents[i]:
        parents[i] = parents[parents[i]]
        i = parents[i]
    return i


@njit(cache=True, nogil=True)
def integer_spot(
    values: np.ndarray, threshold: float
) -> tuple[np.ndarray, float, float]:
    """Join overlapping row runs across the 26-neighborhood in raster order.

    Half-count moments below 2**52 sum exactly. Compute centroids relative to
    the component bounding box to match regionprops' rounding and tie order.
    A negative mass selects the general arithmetic implementation.
    """
    best = np.empty(3)
    if not np.isfinite(threshold) or threshold < 0:
        return best, -1., 0.
    depth, height, width = values.shape
    capacity = depth * height * ((width + 1) // 2)
    starts = np.zeros((depth, height + 1), np.intp)
    parents = np.empty(capacity, np.intp)
    bounds = np.empty((capacity, 2), np.int32)
    # Per-run mass, maximum, first moments and bounding-box origin.
    stats = np.empty((capacity, 8))
    count = 0
    for z in range(depth):
        for y in range(height):
            starts[z, y] = count
            x = 0
            while x < width:
                v = float(values[z, y, x])
                if not np.isfinite(v):
                    return best, -1., 0.
                if v <= threshold:
                    x += 1
                    continue
                left = x
                mass = maximum = moment = 0.
                while x < width and values[z, y, x] > threshold:
                    v = float(values[z, y, x])
                    if v >= 2**51 or v * 2 != np.floor(v * 2):
                        return best, -1., 0.
                    mass += v
                    maximum = max(maximum, v)
                    moment += x * v
                    x += 1
                bounds[count] = left, x
                stats[count] = mass, maximum, z * mass, y * mass, moment, float(z), float(y), float(left)
                parents[count] = count
                root = count
                for zz in range(max(0, z - 1), z + 1):
                    stop = y if zz == z else min(height, y + 2)
                    for yy in range(max(0, y - 1), stop):
                        for other in range(starts[zz, yy], starts[zz, yy + 1]):
                            if bounds[other, 0] > x:
                                break
                            if bounds[other, 1] >= left:
                                parent = _root(parents, other)
                                parents[max(root, parent)] = min(root, parent)
                                root = min(root, parent)
                count += 1
            starts[z, y + 1] = count
    for i in range(count - 1, -1, -1):
        parent = parents[i]
        if parent != i:
            stats[parent, 0] += stats[i, 0]
            stats[parent, 1] = max(stats[parent, 1], stats[i, 1])
            for axis in range(3):
                stats[parent, 2 + axis] += stats[i, 2 + axis]
                stats[parent, 5 + axis] = min(stats[parent, 5 + axis], stats[i, 5 + axis])
    score, best_mass, best_max = np.inf, 0., 0.
    for i in range(count):
        if parents[i] != i:
            continue
        mass = stats[i, 0]
        if mass * max(values.shape) >= 2**52:
            return best, -1., 0.
        center = stats[i, 2:5]
        distance = 0.
        for axis in range(3):
            lo = stats[i, 5 + axis]
            center[axis] = (center[axis] - lo * mass) / mass + lo
            distance += (center[axis] - values.shape[axis] / 2) ** 2
        if distance < score:
            score, best_mass, best_max = distance, mass, stats[i, 1]
            best[:] = center
    return best, best_mass, best_max


@njit(cache=True, nogil=True)
def sample_patch(
    data: np.ndarray,
    columns: np.ndarray,
    pointers: np.ndarray,
    offsets: np.ndarray,
    frames: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    output = np.zeros((len(frames), rows.size))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    width = c1 - c0
    last = (r1 - r0) * width
    indices = np.empty(rows.size, np.intp)
    for j in range(rows.size):
        r, c = rows.flat[j], cols.flat[j]
        indices[j] = (r - r0)*width + c - c0 if valid is None or valid[r, c] else last
    dense = np.zeros(last + 1)
    for k, frame in enumerate(frames):
        offset = offsets[frame]
        indptr = pointers[frame]
        present = False
        for row in range(r0, r1):
            for j in range(indptr[row], indptr[row + 1]):
                col = columns[offset + j]
                if c0 <= col < c1:
                    dense[(row-r0)*width + col-c0] = data[offset+j]
                    present = True
        if present:
            for j in range(len(indices)):
                output[k, j] = dense[indices[j]]
            dense[:] = 0
    return output.reshape((len(frames), rows.shape[0], rows.shape[1]))


@njit(cache=True, nogil=True)
def batch_spots(
    data: np.ndarray,
    columns: np.ndarray,
    pointers: np.ndarray,
    offsets: np.ndarray,
    frames: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shapes: np.ndarray,
    starts: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    first: int,
    last: int,
) -> np.ndarray:
    results = np.zeros((last - first, 6))
    for i in range(first, last):
        if np.any(frames[i] < 0):
            continue
        r = rows[starts[i] : starts[i + 1]].reshape((shapes[i, 0], shapes[i, 1]))
        c = cols[starts[i] : starts[i + 1]].reshape(r.shape)
        values = sample_patch(data, columns, pointers, offsets, frames[i], r, c, valid)
        center, mass, maximum = integer_spot(values, threshold)
        if mass > 0:
            results[i - first, 0] = 1
            results[i - first, 1:4] = center
            results[i - first, 4], results[i - first, 5] = mass, maximum
        elif mass < 0 and np.any(values > threshold):
            results[i - first, 0] = 2
    return results
