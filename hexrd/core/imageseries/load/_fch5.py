"""Read independent FCH5 columns and compact finite, canonical sparse frames."""
from ctypes import CDLL, c_void_p, c_size_t, c_int
from functools import lru_cache, partial
import mmap
import os
from pathlib import Path
import sys
from typing import Any, Callable, NamedTuple

import h5py
import numpy as np
from numba import njit  # type: ignore[attr-defined]


ColumnReader = Callable[[int, int, int], np.ndarray]
Decode = tuple[Callable, Callable, Callable]
CSRFrame = tuple[np.ndarray, np.ndarray, np.ndarray]


@lru_cache(maxsize=1)
def _blosc() -> Decode | None:
    """Use the installed HDF5 codec outside HDF5's global interpreter lock."""
    import hdf5plugin

    for path in Path(hdf5plugin.PLUGINS_PATH).glob('*blosc.*'):
        try:
            library = CDLL(str(path))
            library.blosc_cbuffer_validate.argtypes = (c_void_p, c_size_t, c_void_p)
            library.blosc_decompress_ctx.argtypes = (c_void_p, c_void_p, c_size_t, c_int)
            library.blosc_getitem.argtypes = (c_void_p, c_int, c_int, c_void_p)
            return library.blosc_cbuffer_validate, library.blosc_decompress_ctx, library.blosc_getitem
        except (OSError, AttributeError):
            pass
    return None


@njit(cache=True, nogil=True)
def _inflate(
    source: np.ndarray, locations: np.ndarray, skip: int, target: np.ndarray,
    size: int, itemsize: int, decode: Decode,
) -> bool:
    """Decode full or partial Blosc chunks into a contiguous byte view."""
    validate, decompress, getitems = decode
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


class _ChunkMap(NamedTuple):
    source: np.ndarray
    locations: np.ndarray
    size: int


def _can_map_chunks(file: h5py.File) -> bool:
    """Use whole-file chunk maps only on suitable read-only files."""
    if file.driver != 'sec2' or file.mode != 'r' or file.swmr_mode or file.userblock_size:
        return False
    if sys.platform != 'linux':
        return True
    # NFS and other network mounts have no block device in sysfs. Stream
    # those files through HDF5 without faulting in a giant mapping over NFS.
    try:
        device = os.fstat(file.id.get_vfd_handle()).st_dev
        return Path(f'/sys/dev/block/{os.major(device)}:{os.minor(device)}').exists()
    except (OSError, ValueError):
        return False


def _column(dataset: Any) -> tuple[ColumnReader, _ChunkMap | None]:
    """Read compressed columns concurrently, with HDF5 handling other layouts."""
    def ordinary(first: int, last: int, column: int) -> np.ndarray:
        return dataset[first:last, column]

    codec, filters = _blosc(), dataset.id.get_create_plist()
    if (codec is None or dataset.ndim != 2 or not dataset.chunks or dataset.chunks[1] != 1
            or filters.get_nfilters() != 1 or filters.get_filter(0)[0] != 32001
            or dataset.dtype.kind not in 'iuf'
            or dataset.id.get_type() != h5py.h5t.py_create(dataset.dtype)):
        return ordinary, None
    size, dtype = dataset.chunks[0], dataset.dtype
    if size * dtype.itemsize > 8 * 1024**2:
        return ordinary, None
    nrows, ncols = dataset.shape
    nchunks = (nrows + size - 1) // size
    mapped = locations = None
    file = dataset.file
    if (_can_map_chunks(file) and hasattr(dataset.id, 'chunk_iter')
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
                        output.view(np.uint8), size, dtype.itemsize, codec):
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
                                        lo - start, part, size, dtype.itemsize, codec):
                    break
            else:
                return output
        return ordinary(first, last, column)

    return read, _ChunkMap(mapped, locations, size) if mapped is not None and locations is not None else None


def _column_reader(dataset: Any) -> ColumnReader:
    return _column(dataset)[0]


def _read_frame(data: ColumnReader, indices: ColumnReader, bounds: np.ndarray) -> CSRFrame:
    first, last = map(int, bounds)
    return data(first, last, 0), indices(first, last, 0), indices(first, last, 1)


def frame_reader(group: Any) -> Callable[[np.ndarray], CSRFrame]:
    """Read the three stored columns for a frame interval."""
    return partial(_read_frame, _column_reader(group['data']), _column_reader(group['indices']))


def foreground_reader(
    group: Any, nframes: int, shape: tuple[int, int], threshold: float,
) -> tuple[Callable[[int], CSRFrame | None], np.ndarray] | None:
    """Return a compacting reader and the number of stored pixels in each frame."""
    data, indices, frames = (group[k] for k in ('data', 'indices', 'frame_ids'))
    if (data.dtype != np.float64 or data.ndim != 2 or data.shape[1] < 1 or
            indices.dtype.kind not in 'iu' or not indices.dtype.isnative or
            indices.ndim != 2 or indices.shape[1] < 2 or len(data) != len(indices) or
            frames.dtype.kind not in 'iu' or frames.shape != (2 * nframes,) or not nframes):
        return None
    bounds = frames[()].reshape(-1, 2)
    lengths = bounds[:, 1] - bounds[:, 0]
    if (np.any(bounds[:, 1] < bounds[:, 0]) or bounds.min() < 0 or bounds.max() > len(data)
            or np.any(lengths > np.iinfo(np.int32).max)):
        return None
    read_data, values = _column(data)
    read_indices, coordinates = _column(indices)
    index_dtype, decode = indices.dtype, _blosc()

    def read(index: int) -> CSRFrame | None:
        interval = bounds[index]
        if values is not None and coordinates is not None and decode is not None:
            result = _compact_chunks(values, coordinates, index_dtype, int(interval[0]), int(interval[1]),
                                     *shape, threshold, decode)
            if result is not None:
                return result
        return compact_frame(*_read_frame(read_data, read_indices, interval), *shape, threshold)

    return read, lengths


@njit(cache=True, nogil=True)
def _gather(
    data: np.ndarray, rows: np.ndarray, cols: np.ndarray, width: int, threshold: float,
    values: np.ndarray, columns: np.ndarray, pointers: np.ndarray, count: int,
) -> int:
    """Append above-threshold pixels while checking every source coordinate and value."""
    height = len(pointers) - 1
    valid = True
    for i in range(len(data)):
        r, c, value = int(rows[i]), int(cols[i]), data[i]
        valid &= np.isfinite(value) & (r >= 0) & (r < height) & (c >= 0) & (c < width)
        if i:
            valid &= (r > int(rows[i - 1])) | ((r == int(rows[i - 1])) & (c > int(cols[i - 1])))
        if value > threshold:
            if r < 0 or r >= height:
                return -1
            values[count], columns[count] = value, c
            pointers[r + 1] += 1
            count += 1
    return count if valid else -1


@njit(cache=True, nogil=True)
def _compact_chunks(
    data: _ChunkMap, indices: _ChunkMap, index_dtype: np.dtype, first: int, last: int,
    height: int, width: int, threshold: float, decode: Decode,
) -> CSRFrame | None:
    """Merge differently chunked HDF5 columns without materializing a full frame."""
    pixels = np.empty(data.size)
    rows = np.empty(indices.size, index_dtype)
    cols = np.empty_like(rows)
    total = last - first
    capacity = min(total, max(data.size, total // 64))
    values, columns = np.empty(capacity), np.empty(capacity, np.int32)
    pointers = np.zeros(height + 1, np.int32)
    count = 0
    prev_r = prev_c = np.int64(-1)
    pos = first
    while pos < last:
        vchunk, vi = divmod(pos, data.size)
        ichunk, ri = divmod(pos, indices.size)
        if pos == first or vi == 0:
            if not _inflate(data.source, data.locations[vchunk:vchunk+1, 0], 0,
                            pixels.view(np.uint8), data.size, pixels.itemsize, decode):
                return None
        if pos == first or ri == 0:
            for col, buffer in enumerate((rows, cols)):
                if not _inflate(indices.source, indices.locations[ichunk:ichunk+1, col], 0,
                                buffer.view(np.uint8), indices.size, buffer.itemsize, decode):
                    return None
        n = min(last - pos, data.size - vi, indices.size - ri)
        if rows[ri] < prev_r or (rows[ri] == prev_r and cols[ri] <= prev_c):
            return None
        prev_r, prev_c = np.int64(rows[ri+n-1]), np.int64(cols[ri+n-1])
        if count + n > len(values):
            capacity = min(total, max(count + n, 2 * len(values)))
            new_values, new_columns = np.empty(capacity), np.empty(capacity, np.int32)
            new_values[:count], new_columns[:count] = values[:count], columns[:count]
            values, columns = new_values, new_columns
        count = _gather(pixels[vi:vi+n], rows[ri:ri+n], cols[ri:ri+n], width, threshold,
                        values, columns, pointers, count)
        if count < 0:
            return None
        pos += n
    return values[:count], columns[:count], np.cumsum(pointers).astype(np.int32)


@njit(cache=True, nogil=True)
def compact_frame(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    height: int,
    width: int,
    threshold: float,
) -> CSRFrame | None:
    if len(rows) != len(data) or len(cols) != len(data):
        return None
    capacity = 0
    for value in data:
        capacity += value > threshold
    values, columns = np.empty(capacity), np.empty(capacity, np.int32)
    pointers = np.zeros(height + 1, np.int32)
    if _gather(data, rows, cols, width, threshold, values, columns, pointers, 0) < 0:
        return None
    return values, columns, np.cumsum(pointers).astype(np.int32)
