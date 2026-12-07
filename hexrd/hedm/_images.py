"""Read detector images on demand with a private cache in each fit worker."""
import os
from collections import OrderedDict
from collections.abc import Callable
from copy import copy
from functools import cached_property, lru_cache, partial
from math import prod
from threading import Lock
from types import MethodType
from typing import Any, TypeAlias, overload

import h5py
import numpy as np
from scipy.sparse import csr_array, csr_matrix, issparse

from hexrd.core import imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.experiment import _cache_frame, _dense, _npz_frame, _supports_csr
from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC, RegionType
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter, _fch5_frame_bounds
from hexrd.core.imageseries.load.hdf5 import HDF5ImageSeriesAdapter
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.core.utils.npz import _NpzReader

Series = ImageSeriesABC | NpzImages | RoiImageSeries
Frame: TypeAlias = csr_array | np.ndarray
FrameReader = Callable[[int, tuple], Frame]


def _hdf5_window(pixels: tuple, shape: tuple[int, int]) -> tuple[tuple, tuple] | None:
    """Return the disk rectangle and the indices within it for a detector spot."""
    if len(pixels) == 2:
        if all(isinstance(p, slice) and p.step in (None, 1) for p in pixels):
            return pixels, ()
        if all(isinstance(p, np.ndarray) and p.dtype.kind in 'iu' and p.size for p in pixels):
            box = tuple(slice(int(p.min()), int(p.max()) + 1) for p in pixels)
            if all(0 <= s.start and s.stop <= n for s, n in zip(box, shape)):
                return box, tuple(p - s.start for p, s in zip(pixels, box))
    return None


def _fch5_reader(source: FrameCacheImageSeriesAdapter, budget: int, roi: tuple | None,
                 prepare: Callable[[Frame, bool], Frame], sparse: bool) -> FrameReader:
    """Read spot rows from disk. Unsorted frames and duplicate pixels use whole-frame sums."""
    if isinstance(source._fname, h5py.Group):
        group = source._fname[source._path] if source._path else source._fname
    else:
        # Each of the two HDF5 datasets has its own chunk cache.
        group = h5py.File(source._fname, 'r', rdcc_nbytes=budget // 4)
    indices, values = group['indices'], group['data']
    bounds = _fch5_frame_bounds(group, len(source))
    shape, dtype = tuple(source.shape), source.dtype
    height = int(shape[0])
    edges = np.arange(height + 1, dtype=np.min_scalar_type(height))
    panel_rows = edges[:-1] if roi is None else edges[:-1][roi[0]]
    table_bytes = len(edges) * np.dtype(np.intp).itemsize

    @lru_cache(maxsize=budget // 2 // table_bytes)
    def offsets(start: int, stop: int) -> np.ndarray | None:
        rows = indices[start:stop, 0]
        if rows.dtype.kind not in 'iu' or np.any(rows[1:] < rows[:-1]):
            return None
        if rows.size and (rows[0] < 0 or rows[-1] >= height):
            return None
        return start + np.searchsorted(rows, edges)

    def read(start: int, stop: int) -> Frame:
        row, col = indices[start:stop].T
        return _cache_frame(values[start:stop, 0], row, col, shape, dtype)

    def frame(index: int, pixels: tuple) -> Frame:
        start, stop = map(int, bounds[index])
        axis = pixels[0] if pixels else slice(None)
        full_mask = isinstance(axis, np.ndarray) and axis.ndim == 2 and axis.dtype == bool
        if (not pixels and roi is None) or full_mask:
            return read(start, stop)
        rows = panel_rows[axis]
        if not rows.size:
            return read(start, start)
        table = offsets(start, stop)
        if table is not None:
            lo, hi = table[rows.min()], table[rows.max() + 1]
            if hi - lo < stop - start:
                patch = read(lo, hi)
                # SciPy can reorder duplicate sums when sorting the whole frame.
                if isinstance(patch, np.ndarray) or patch.nnz == hi - lo:
                    return patch
        return read(start, stop)

    def sample(i: int, pixels: tuple) -> Frame:
        return _sample(prepare(frame(i, pixels), not pixels), pixels, not sparse)

    # Reserve space for HDF5 chunks and one row-offset table per frame.
    available = max(0, budget // 2 - len(source) * table_bytes)
    if (not sparse or roi or not isinstance(source._fname, (str, os.PathLike))
            or not _supports_csr(dtype) or indices.dtype.kind not in 'iu'):
        return sample

    def crop(i: int, rows: slice, cols: slice) -> np.ndarray:
        start, stop = map(int, bounds[i])
        table = offsets(start, stop)
        if table is not None:
            pointers = table[rows.start:rows.stop + 1]
            lo, hi = pointers[0], pointers[-1]
            columns = indices[lo:hi, 1]
            if not columns.size or (columns.min() >= 0 and columns.max() < shape[1]):
                strip = csr_array(
                    (values[lo:hi, 0], columns, pointers - lo),
                    shape=(rows.stop - rows.start, shape[1]), dtype=dtype,
                )
                strip.sum_duplicates()
                if strip.nnz == hi - lo:
                    return strip[:, cols].toarray()
        return _dense(prepare(read(start, stop), False)[rows, cols])

    return _spot_windows(sample, crop, shape, dtype.itemsize, available)


def _spot_windows(sample: FrameReader, crop: Callable[[int, slice, slice], np.ndarray],
                  shape: tuple[int, int], itemsize: int, budget: int) -> FrameReader:
    """Reuse the measured detector rectangle when a refinement narrows its search."""
    windows: OrderedDict[tuple[int, int, int], tuple[int, int, np.ndarray]] = OrderedDict()
    used = 0
    lock = Lock()
    # Allow for the array header, bounds, and cache entry.
    entry_overhead = 512

    def read(i: int, pixels: tuple) -> Frame:
        nonlocal used
        if (len(pixels) != 2
                or not all(type(p) is np.ndarray and p.ndim == 2 for p in pixels)
                or pixels[0].shape != pixels[1].shape):
            return sample(i, pixels)
        window = _hdf5_window(pixels, shape)
        if window is None:
            return sample(i, pixels)
        (rows, cols), local = window
        height, width = rows.stop - rows.start, cols.stop - cols.start
        area = height * width
        # Widely separated indices can enclose most of the detector.
        if area > 4 * pixels[0].size:
            return sample(i, pixels)
        charge = area * itemsize + entry_overhead
        if charge > budget:
            return crop(i, rows, cols)[local]

        # Index window centers on a 64-pixel grid.
        key = (i, (rows.start + rows.stop) // 128, (cols.start + cols.stop) // 128)
        with lock:
            previous = windows.get(key)
            if previous is not None:
                r, c, block = previous
                y, x = rows.start - r, cols.start - c
                if 0 <= y <= block.shape[0] - height and 0 <= x <= block.shape[1] - width:
                    windows.move_to_end(key)
                    region = block[y:y + height, x:x + width]
                    return region[local]
        block = crop(i, rows, cols)
        with lock:
            previous = windows.pop(key, None)
            if previous is not None:
                used -= previous[2].nbytes + entry_overhead
            while used + charge > budget:
                _, (_, _, evicted) = windows.popitem(last=False)
                used -= evicted.nbytes + entry_overhead
            windows[key] = rows.start, cols.start, block
            used += charge
        return block[local]

    return read


def _cached_frames(load: Callable[[int], Frame], budget: int) -> Callable[[int], Frame]:
    """Retain the most recently used frames that fit in the worker's byte budget."""
    frames: OrderedDict[int, tuple[Frame, int]] = OrderedDict()
    free = budget

    def read(index: int) -> Frame:
        nonlocal free
        if index in frames:
            frames.move_to_end(index)
            return frames[index][0]
        frame = load(index)
        size = (frame.nbytes if isinstance(frame, np.ndarray)
                else frame.data.nbytes + frame.indices.nbytes + frame.indptr.nbytes)
        if 0 < size <= budget:
            while free < size:
                _, (_, released) = frames.popitem(last=False)
                free += released
            frames[index] = frame, size
            free -= size
        return frame

    return read if budget else load


class LazyImages(ImageSeriesABC):
    """An image series backed by one frame reader, opened on first use."""

    def __init__(self, source: Any, budget: int, *, sparse: bool, roi: tuple | None,
                 reopen: Callable[[], imageseries.ImageSeries] | None) -> None:
        self.metadata, self._length = source.metadata, len(source)
        self._source, self._reopen, self._pid = source, reopen, os.getpid()
        self._reader: FrameReader | None = None
        self._roi, self._budget, self._sparse = roi, budget, sparse

    def __len__(self) -> int:
        return self._length

    @property
    def _adapter(self) -> Any:
        pid = os.getpid()
        if self._pid != pid:
            if self._reopen:
                self._source = self._reopen()._adapter
            elif self._pid is not None and hasattr(self._source, '__setstate__'):
                # File-backed adapters reopen their handles when copied after fork.
                self._source = copy(self._source)
            self._reader = None
            self._pid = pid
        return self._source

    @cached_property
    def shape(self) -> tuple[int, int]:
        return (tuple(s.stop - s.start for s in self._roi) if self._roi
                else tuple(self._adapter.shape))

    @cached_property
    def dtype(self) -> np.dtype:
        return np.dtype(self._adapter.dtype)

    def _make_reader(self, source: Any) -> FrameReader:
        roi, sparse, budget = self._roi, self._sparse, self._budget
        style = source._style if type(source) is FrameCacheImageSeriesAdapter else None
        borrowed = not style and type(source) not in (NpzImages, HDF5ImageSeriesAdapter)

        def prepare(frame: Any, full_frame: bool = True) -> Frame:
            if not isinstance(frame, np.ndarray):
                frame = frame.tocsr(copy=borrowed) if issparse(frame) else np.asarray(frame)
            if roi:
                frame = frame[roi]
            if sparse and style and not isinstance(frame, np.ndarray):
                # Match the registered adapter's accumulation into dense zeros.
                frame.data += frame.dtype.type(0)
                frame.eliminate_zeros()
                if full_frame:
                    # Use the index width SciPy selects when converting a dense detector frame.
                    arrays = frame.data, frame.indices, frame.indptr
                    frame = csr_array(csr_matrix(arrays, shape=frame.shape))
            elif sparse and _supports_csr(frame.dtype):
                frame = csr_array(frame)
            elif (isinstance(frame, np.ndarray) and (roi or borrowed)
                  and (sparse or frame.nbytes <= budget)):
                # Detach streamed detector buffers and cached crops from their parent.
                frame = frame.copy()
            return frame

        if style == 'fch5':
            return _fch5_reader(source, budget, roi, prepare, sparse)
        windows = False
        load: Callable[[int], Frame]
        if style:
            path = (os.path.join(os.path.dirname(source._fname), source._cache)
                    if source._from_yml else source._fname)
            load = partial(_npz_frame, _NpzReader(path), shape=source.shape, dtype=self.dtype)
        elif type(source) is NpzImages:
            load = source._read_npz_frame
        elif type(source) is HDF5ImageSeriesAdapter:
            load = partial(source._read_frame, region=roi or ())
            # A sparse frame may fit even if its dense representation exceeds the budget.
            frame_bytes = prod(source.shape) * source.dtype.itemsize
            dense = not (sparse and _supports_csr(source.dtype))
            windows = roi is None and (not budget or (dense and frame_bytes > budget))
            roi = None  # HDF5 applies the crop before the frame enters the cache.
        else:
            load = source.__getitem__
        cached = _cached_frames(lambda i: prepare(load(i)), budget)

        def read(index: int, pixels: tuple) -> Frame:
            window = _hdf5_window(pixels, source.shape) if windows else None
            if window:
                box, local = window
                patch = prepare(source._read_frame(index, box))
                return _dense(patch[local] if local else patch)
            return _sample(cached(index), pixels, bool(style) and not sparse)

        return read

    def __getstate__(self) -> dict:
        return dict(vars(self), _reader=None, _pid=None,
                    _source=None if self._reopen else self._source)

    def __setstate__(self, state: dict) -> None:
        # Some reader snapshots store a range instead of the frame count.
        if '_indices' in state:
            state['_length'] = len(state.pop('_indices'))
        state.pop('_rows', None)  # Older snapshots could include derived FCH5 row indices.
        self.__dict__.update(state)

    @overload
    def __getitem__(self, key: int | tuple) -> Frame: ...

    @overload
    def __getitem__(self, key: slice) -> list[Frame]: ...

    def __getitem__(self, key: int | tuple | slice) -> Frame | list[Frame]:
        indices = range(len(self))
        if isinstance(key, slice):
            return [self[i] for i in indices[key]]
        index, pixels = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        index = indices[index]
        source = self._adapter
        if self._reader is None:
            self._reader = self._make_reader(source)
        return self._reader(index, pixels)

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        return np.asarray(self[index, slice(*region[0]), slice(*region[1])])


def _sample(frame: Frame, pixels: tuple, dense: bool) -> Frame:
    """Keep the registered frame-cache adapter's paired indexing and dense output."""
    if not pixels:
        return _dense(frame) if dense else frame
    if dense and len(pixels) == 2 and all(isinstance(p, np.ndarray) for p in pixels):
        row, col = pixels
        return _dense(frame[row.ravel(), col.ravel()]).reshape(row.shape)
    return _dense(frame[pixels])


def _open_group(filename: str, path: str, budget: int) -> imageseries.ImageSeries:
    group = h5py.File(filename, 'r', rdcc_nbytes=budget // 4)[path]
    return imageseries.open(group, 'frame-cache', style='fch5')


def lazy_images(series: Series, budget: int = 0) -> Series:
    """Replace the pixel reader of built-in views, preserving their omega and preprocessing."""
    from .experiment import _AdapterImageSeries

    source: Any = series
    if isinstance(series, OmegaImageSeries):
        if type(series) is not OmegaImageSeries:
            return series
        source = lazy_images(series._adapter, budget)
        if source is series._adapter:
            return series
        omega = copy(series)
        omega._adapter = source
        return omega
    roi = reopen = None
    sparse = type(source) in (NpzImages, _AdapterImageSeries, RoiImageSeries)
    if sparse and source._images is not None:
        return series
    if type(source) is RoiImageSeries:
        roi = source._slices
        source = source._parent
    if type(source) is _AdapterImageSeries:
        if source._images is not None:
            return series
        reopen = getattr(source, '_open', None)
        source = source._series
    while type(source) in (imageseries.ImageSeries, OmegaImageSeries):
        source = source._adapter
    if type(source) is NpzImages and source._images is not None:
        return series
    if type(source) is RoiImageSeries:
        source = lazy_images(source)
    if type(source) is ProcessedImageSeries:
        processed = copy(source)
        processed._imser = lazy_images(source._imser)
        # A method bound to the original series would also pickle its open file.
        processed._opdict = source._opdict.copy()
        for key, op in source._opdict.items():
            if isinstance(op, MethodType) and op.__self__ is source:
                processed._opdict[key] = MethodType(op.__func__, processed)
        source = processed
    if type(source) is FrameCacheImageSeriesAdapter:
        if source._framelist_was_loaded:
            return series
        if isinstance(source._fname, h5py.Group):
            with source._fch5_group_cm() as group:
                if group.file.mode == 'r' and group.file.driver in ('sec2', 'stdio', 'windows'):
                    reopen = partial(_open_group, group.file.filename, group.name, budget)
    return LazyImages(source, budget, sparse=sparse, roi=roi, reopen=reopen)
