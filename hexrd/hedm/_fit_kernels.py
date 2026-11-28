"""Native kernels with checked exact-arithmetic fast paths for spot extraction."""

import numpy as np
from numba import njit  # type: ignore[attr-defined]


@njit(cache=True, nogil=True)
def integer_spot(
    values: np.ndarray, threshold: float
) -> tuple[np.ndarray, float, float]:
    """Label 26-connected positive half-count peaks and select the nearest one.

    A negative mass requests the general-arithmetic fallback. Half-integer moments below 2**52
    are exact irrespective of summation order; localize before division to
    retain regionprops' bbox-coordinate rounding convention.
    """
    if not np.isfinite(threshold) or threshold < 0:
        return np.empty(3), -1.0, 0.0
    visited = np.zeros(values.shape, dtype=np.uint8)
    queue = np.empty((values.size, 3), dtype=np.int32)
    best = np.empty(3)
    score, best_mass, best_max = np.inf, 0.0, 0.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            for k in range(values.shape[2]):
                if not np.isfinite(values[i, j, k]):
                    return np.empty(3), -1.0, 0.0
                if visited[i, j, k] or values[i, j, k] <= threshold:
                    continue
                visited[i, j, k] = 1
                queue[0] = i, j, k
                first, last = 0, 1
                mass, maximum = 0.0, 0.0
                moments = np.zeros(3)
                lower = np.array([i, j, k])
                while first < last:
                    z, y, x = queue[first]
                    first += 1
                    value = float(values[z, y, x])
                    if value >= 2**51 or value * 2 != np.floor(value * 2):
                        return np.empty(3), -1.0, 0.0
                    mass += value
                    maximum = max(maximum, value)
                    for axis, coordinate in enumerate((z, y, x)):
                        moments[axis] += value * coordinate
                        lower[axis] = min(lower[axis], coordinate)
                    for zz in range(max(0, z - 1), min(values.shape[0], z + 2)):
                        for yy in range(max(0, y - 1), min(values.shape[1], y + 2)):
                            for xx in range(max(0, x - 1), min(values.shape[2], x + 2)):
                                if not visited[zz, yy, xx]:
                                    visited[zz, yy, xx] = 1
                                    if values[zz, yy, xx] > threshold:
                                        queue[last] = zz, yy, xx
                                        last += 1
                if mass * max(values.shape) >= 2**52:
                    return np.empty(3), -1.0, 0.0
                distance = 0.0
                for axis in range(3):
                    moments[axis] = (moments[axis] - lower[axis] * mass) / mass + lower[
                        axis
                    ]
                    distance += (moments[axis] - values.shape[axis] / 2) ** 2
                if distance < score:
                    score, best_mass, best_max = distance, mass, maximum
                    best[:] = moments
    return best, best_mass, best_max


@njit(cache=True, nogil=True)
def compact_frame(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    height: int,
    width: int,
    threshold: float,
) -> tuple | None:
    count, previous_row, previous_col = 0, -1, -1
    for i in range(len(data)):
        row, col = int(rows[i]), int(cols[i])
        if (
            not np.isfinite(data[i])
            or row < previous_row
            or row >= height
            or row < 0
            or col < 0
            or col >= width
            or (row == previous_row and col <= previous_col)
        ):
            return None
        previous_row, previous_col = row, col
        count += data[i] > threshold
    values, columns = np.empty(count), np.empty(count, dtype=np.int32)
    pointers = np.zeros(height + 1, dtype=np.int32)
    count = 0
    for i in range(len(data)):
        if data[i] > threshold:
            values[count], columns[count] = data[i], cols[i]
            pointers[int(rows[i]) + 1] += 1
            count += 1
    for i in range(height):
        pointers[i + 1] += pointers[i]
    return values, columns, pointers


@njit(cache=True, nogil=True)
def sample_patch(
    data: np.ndarray,
    columns: np.ndarray,
    pointers: np.ndarray,
    offsets: np.ndarray,
    frames: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    output = np.zeros((len(frames), rows.size))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    dense = np.zeros((r1 - r0, c1 - c0))
    for k, frame in enumerate(frames):
        offset = offsets[frame]
        indptr = pointers[frame]
        dense[:] = 0
        for row in range(r0, r1):
            for j in range(indptr[row], indptr[row + 1]):
                col = columns[offset + j]
                if c0 <= col < c1:
                    dense[row - r0, col - c0] = data[offset + j]
        for j in range(rows.size):
            output[k, j] = dense[rows.flat[j] - r0, cols.flat[j] - c0]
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
        values = sample_patch(data, columns, pointers, offsets, frames[i], r, c)
        for j in range(r.size):
            if not valid[r.flat[j], c.flat[j]]:
                for k in range(len(values)):
                    values[k].flat[j] = 0
        if np.any(values > threshold):
            results[i - first, 0] = 2
            peak = integer_spot(values, threshold)
            if peak[1] > 0:
                results[i - first, 0] = 1
                results[i - first, 1:4] = peak[0]
                results[i - first, 4], results[i - first, 5] = peak[1], peak[2]
    return results
