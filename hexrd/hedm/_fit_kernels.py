"""Native sampling and exact half-count centroid measurements for grain fitting."""

import numpy as np

from hexrd.core.extensions.transforms import _batchSpots as batch_spots, _integerSpot, _sampleSpot

_EMPTY = np.empty(0, dtype=np.intp)


def integer_spot(
    values: np.ndarray, threshold: float, limits: np.ndarray | None = None
) -> tuple[np.ndarray, float, float]:
    """Return centroid, mass and maximum, with negative mass requesting general arithmetic."""
    return _integerSpot(values, threshold, _EMPTY if limits is None else limits)


def sample_patch(
    data: np.ndarray, columns: np.ndarray, pointers: np.ndarray, offsets: np.ndarray,
    frames: np.ndarray, rows: np.ndarray, cols: np.ndarray, valid: np.ndarray | None = None,
    limits: np.ndarray | None = None,
) -> np.ndarray:
    """Sample each subpixel in each exposure and optionally update its row's occupied span."""
    values, spans = _sampleSpot(
        data, columns, pointers, offsets, frames, rows, cols, _EMPTY if valid is None else valid
    )
    if limits is not None:
        occupied = spans[:, :, 1] != 0
        np.minimum(limits[:, :, 0], spans[:, :, 0], out=limits[:, :, 0], where=occupied, casting="unsafe")
        np.maximum(limits[:, :, 1], spans[:, :, 1], out=limits[:, :, 1], where=occupied, casting="unsafe")
    return values
