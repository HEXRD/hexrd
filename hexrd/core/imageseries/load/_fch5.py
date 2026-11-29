"""Read independent FCH5 columns and compact finite, canonical sparse frames."""
from ctypes import CDLL, c_void_p, c_size_t, c_int
from functools import lru_cache
import mmap
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
from numba import njit  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def _blosc() -> Any:
    """Use the installed HDF5 codec outside HDF5's global interpreter lock."""
    import hdf5plugin

    for path in Path(hdf5plugin.PLUGINS_PATH).glob('*blosc.*'):
        try:
            library = CDLL(str(path))
            library.blosc_cbuffer_validate.argtypes = (c_void_p, c_size_t, c_void_p)
            library.blosc_decompress_ctx.argtypes = (c_void_p, c_void_p, c_size_t, c_int)
            library.blosc_getitem.argtypes = (c_void_p, c_int, c_int, c_void_p)
            return library
        except (OSError, AttributeError):
            pass
    return None


@njit(cache=True, nogil=True)
def _inflate(
    source: np.ndarray, locations: np.ndarray, skip: int, target: np.ndarray,
    size: int, itemsize: int, validate: Callable, decompress: Callable, getitems: Callable,
) -> bool:
    """Decode full or partial Blosc chunks into a contiguous byte view."""
    decoded = np.empty(1, dtype=np.uintp)
    written = 0
    for offset, length in locations:
        if length < 16 or source[offset + 3] != itemsize:
            return False
        src = source.ctypes.data + int(offset)
        if validate(src, int(length), decoded.ctypes.data) or decoded[0] != size * itemsize:
            return False
        count = min(size - skip, (target.size - written) // itemsize)
        dest = target.ctypes.data + written
        if count == size:
            result = decompress(src, dest, size * itemsize, 1)
        else:
            result = getitems(src, skip, count, dest)
        if result != count * itemsize:
            raise OSError('Unable to decode FCH5 chunk')
        written += result
        skip = 0
    return written == target.size


def _column_reader(dataset: Any) -> Callable[[int, int, int], np.ndarray]:
    """Read compressed columns concurrently, with HDF5 handling other layouts."""
    def ordinary(first: int, last: int, column: int) -> np.ndarray:
        return dataset[first:last, column]

    codec, filters = _blosc(), dataset.id.get_create_plist()
    if (codec is None or dataset.ndim != 2 or not dataset.chunks or dataset.chunks[1] != 1
            or filters.get_nfilters() != 1 or filters.get_filter(0)[0] != 32001
            or dataset.dtype.kind not in 'iuf'
            or dataset.id.get_type() != h5py.h5t.py_create(dataset.dtype)):
        return ordinary
    size, dtype = dataset.chunks[0], dataset.dtype
    if size * dtype.itemsize > 8 * 1024**2:
        return ordinary
    decode = codec.blosc_cbuffer_validate, codec.blosc_decompress_ctx, codec.blosc_getitem
    nrows, ncols = dataset.shape
    nchunks = (nrows + size - 1) // size
    mapped = locations = None
    file = dataset.file
    if (file.driver == 'sec2' and file.mode == 'r' and not file.swmr_mode
            and not file.userblock_size and hasattr(dataset.id, 'chunk_iter')
            and nchunks * ncols <= 2 * dataset.id.get_num_chunks()):
        try:
            mapped = np.frombuffer(mmap.mmap(file.id.get_vfd_handle(), 0, access=mmap.ACCESS_READ), np.uint8)
        except (OSError, ValueError, OverflowError):
            pass
        else:
            locations = np.zeros((nchunks, ncols, 2), dtype=np.int64)

            def record(chunk: Any) -> None:
                if not chunk.filter_mask and 0 <= chunk.byte_offset <= mapped.size - chunk.size:
                    row, col = chunk.chunk_offset
                    locations[row // size, col] = chunk.byte_offset, chunk.size

            dataset.id.chunk_iter(record)

    def read(first: int, last: int, column: int) -> np.ndarray:
        if not (0 <= first < last <= nrows and 0 <= column < ncols):
            return ordinary(first, last, column)
        output = np.empty(last - first, dtype=dtype)
        block = first // size
        stop = (last - 1) // size + 1
        if mapped is not None and locations is not None:
            if _inflate(mapped, locations[block:stop, column], first % size,
                        output.view(np.uint8), size, dtype.itemsize, *decode):
                return output
        else:
            for i in range(block, stop):
                start = i * size
                try:
                    mask, blob = dataset.id.read_direct_chunk((start, column))
                except (RuntimeError, OSError, MemoryError):
                    break
                lo, hi = max(start, first), min(start + size, last)
                part = output[lo - first:hi - first].view(np.uint8)
                if mask or not _inflate(np.frombuffer(blob, np.uint8), np.array([[0, len(blob)]]),
                                        lo - start, part, size, dtype.itemsize, *decode):
                    break
            else:
                return output
        return ordinary(first, last, column)

    return read


def frame_reader(group: Any) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read values, row indices, and column indices for one FCH5 frame interval."""
    data, indices = _column_reader(group['data']), _column_reader(group['indices'])

    def read(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        first, last = map(int, bounds)
        return data(first, last, 0), indices(first, last, 0), indices(first, last, 1)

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
    if len(rows) != len(data) or len(cols) != len(data):
        return None
    count, valid = 0, True
    for i in range(len(data)):
        r, c = int(rows[i]), int(cols[i])
        valid &= np.isfinite(data[i]) & (r >= 0) & (r < height) & (c >= 0) & (c < width)
        if i:
            prev = int(rows[i - 1])
            valid &= (r > prev) | ((r == prev) & (c > int(cols[i - 1])))
        count += data[i] > threshold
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
