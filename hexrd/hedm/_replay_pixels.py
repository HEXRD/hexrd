"""Lossless conversion from sparse, corrected counts to detector wire integers."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def encode_counts(
    values: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
    scale: int,
) -> np.ndarray:
    image = np.zeros(shape, dtype=np.uint32)
    previous = -1
    for i in range(len(values)):
        row, col = int(rows[i]), int(cols[i])
        value = values[i] * float(scale)
        if not (
            0 <= row < shape[0]
            and 0 <= col < shape[1]
            and row * shape[1] + col > previous
        ):
            raise ValueError('Expected canonical sparse detector coordinates')
        if not (0 <= value <= 4294967295 and value == np.floor(value)):
            raise ValueError(
                'Counts are not exactly representable with the selected scale'
            )
        image[row, col] = value
        previous = row * shape[1] + col
    return image
