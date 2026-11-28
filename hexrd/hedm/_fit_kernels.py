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
    values: np.ndarray, threshold: float, limits: np.ndarray | None = None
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
    if limits is not None:
        # An occupied span of n cells contains at most ceil(n / 2) disjoint runs.
        capacity = np.maximum(0, (limits[:, :, 1] - limits[:, :, 0] + 1) // 2).sum()
    starts = np.empty((depth, height + 1), np.intp)
    parents = np.empty(capacity, np.intp)
    bounds = np.empty((capacity, 2), np.int32)
    # Per-run mass, maximum, first moments and bounding-box origin.
    stats = np.empty((capacity, 8))
    count = 0
    for z in range(depth):
        for y in range(height):
            starts[z, y] = count
            x, end = (0, width) if limits is None else (limits[z, y, 0], limits[z, y, 1])
            while x < end:
                v = float(values[z, y, x])
                if not np.isfinite(v):
                    return best, -1., 0.
                if v <= threshold:
                    x += 1
                    continue
                left = x
                mass = maximum = moment = 0.
                while x < end and values[z, y, x] > threshold:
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
    limits: np.ndarray | None = None,
) -> np.ndarray:
    """Scatter CSR counts to every subpixel that samples them, in every exposure.

    When requested, record the occupied span of each subpixel row for labeling.
    """
    output = np.zeros((len(frames), rows.size))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    width = c1 - c0
    head = np.full((r1 - r0) * width, -1, np.intp)
    following = np.empty(rows.size, np.intp)
    for cell in range(rows.size):
        r, c = rows.flat[cell], cols.flat[cell]
        if valid is None or valid[r, c]:
            pixel = (r - r0) * width + c - c0
            following[cell], head[pixel] = head[pixel], cell
    for k, frame in enumerate(frames):
        base = offsets[frame]
        for row in range(r0, r1):
            lo = base + pointers[frame, row]
            hi = base + pointers[frame, row + 1]
            for j in range(lo, hi):
                col = columns[j]
                if c0 <= col < c1:
                    cell = head[(row - r0) * width + col - c0]
                    while cell >= 0:
                        output[k, cell] = data[j]
                        if limits is not None:
                            y, x = divmod(cell, rows.shape[1])
                            limits[k, y, 0] = min(limits[k, y, 0], x)
                            limits[k, y, 1] = max(limits[k, y, 1], x + 1)
                        cell = following[cell]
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
        limits = np.empty((frames.shape[1], r.shape[0], 2), np.intp)
        limits[:, :, 0], limits[:, :, 1] = r.shape[1], 0
        values = sample_patch(data, columns, pointers, offsets, frames[i], r, c, valid, limits)
        center, mass, maximum = integer_spot(values, threshold, limits)
        if mass > 0:
            results[i - first, 0] = 1
            results[i - first, 1:4] = center
            results[i - first, 4], results[i - first, 5] = mass, maximum
        elif mass < 0 and np.any(values > threshold):
            results[i - first, 0] = 2
    return results
