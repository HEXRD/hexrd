"""Read independent FCH5 columns and compact finite, canonical sparse frames."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numba import njit  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def _blosc() -> Any:
    """Use the installed HDF5 codec outside HDF5's global interpreter lock."""
    import hdf5plugin

    for path in Path(hdf5plugin.PLUGINS_PATH).glob('*blosc.*'):
        try:
            library = ctypes.CDLL(str(path))
            library.blosc_cbuffer_validate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            library.blosc_decompress_ctx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
            ]
            library.blosc_getitem.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            return library
        except (OSError, AttributeError):
            pass
    return None


def _column_reader(dataset: Any) -> Callable[[int, int, int], np.ndarray]:
    """Read independent compressed chunks concurrently when HDF5 exposes file offsets."""

    def ordinary(first: int, last: int, column: int) -> np.ndarray:
        return dataset[first:last, column]

    codec, filters = _blosc(), dataset.id.get_create_plist()
    if (
        codec is None
        or not dataset.chunks
        or dataset.chunks[1] != 1
        or filters.get_nfilters() != 1
        or filters.get_filter(0)[0] != 32001
    ):
        return ordinary
    size, dtype = dataset.chunks[0], dataset.dtype
    nbytes = size * dtype.itemsize
    if nbytes > 8 * 1024**2:
        return ordinary
    chunks: dict[tuple[int, int], tuple[int, int]] = {}
    if (
        hasattr(os, 'pread')
        and dataset.file.driver == 'sec2'
        and hasattr(dataset.id, 'chunk_iter')
        and not dataset.file.userblock_size
    ):
        fd = dataset.file.id.get_vfd_handle()

        def record(chunk: Any) -> None:
            if not chunk.filter_mask:
                chunks[chunk.chunk_offset] = chunk.byte_offset, chunk.size

        dataset.id.chunk_iter(record)

    def read(first: int, last: int, column: int) -> np.ndarray:
        output = np.empty(last - first, dtype=dtype)
        for start in range(first // size * size, last, size):
            key = (start, column)
            if key in chunks:
                offset, length = chunks[key]
                blob = os.pread(fd, length, offset)
            else:
                try:
                    mask, blob = dataset.id.read_direct_chunk(key)
                except (RuntimeError, OSError, MemoryError):
                    return ordinary(first, last, column)
                if mask:
                    return ordinary(first, last, column)
            decoded = ctypes.c_size_t()
            if (
                codec.blosc_cbuffer_validate(blob, len(blob), ctypes.byref(decoded))
                or decoded.value != nbytes
                or blob[3] != dtype.itemsize
            ):
                return ordinary(first, last, column)
            lo, hi = max(first, start), min(last, start + size)
            destination = output[lo - first : hi - first]
            if destination.nbytes == nbytes:
                written = codec.blosc_decompress_ctx(blob, destination.ctypes.data, nbytes, 1)
            else:
                written = codec.blosc_getitem(blob, lo - start, hi - lo, destination.ctypes.data)
            if written != destination.nbytes:
                raise OSError('Unable to decode FCH5 chunk')
        return output

    return read


@njit(cache=True, nogil=True)
def compact_frame(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    height: int,
    width: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    # Separate reductions let the compiler check several pixel coordinates at once.
    if len(rows) != len(data) or len(cols) != len(data):
        return None
    count, valid = 0, True
    for i in range(len(data)):
        r, c = int(rows[i]), int(cols[i])
        valid &= np.isfinite(data[i]) & (r >= 0) & (r < height) & (c >= 0) & (c < width)
        count += data[i] > threshold
    for i in range(1, len(data)):
        r, prev = int(rows[i]), int(rows[i - 1])
        valid &= (r > prev) | ((r == prev) & (int(cols[i]) > int(cols[i - 1])))
    if not valid:
        return None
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
