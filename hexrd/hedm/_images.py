"""Read detector images on demand with a private cache in each fit worker."""
import os
from collections import OrderedDict
from collections.abc import Callable
from copy import copy
from functools import cached_property, lru_cache, partial
from types import MethodType
from typing import Any, TypeAlias, overload

import h5py
import numpy as np
from scipy.sparse import csr_array, issparse

from hexrd.core import imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.experiment import _cache_frame, _npz_frame, _supports_csr
from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC, RegionType
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
from hexrd.core.imageseries.load.hdf5 import HDF5ImageSeriesAdapter
from hexrd.core.imageseries.load.rawimage import RawImageSeriesAdapter
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.core.utils.npz import _NpzReader

Series = ImageSeriesABC | NpzImages | RoiImageSeries
Frame: TypeAlias = csr_array | np.ndarray
FrameReader = Callable[[int, tuple], Frame]


def _dense(frame: Frame) -> np.ndarray:
    return frame.toarray() if hasattr(frame, 'toarray') else np.asarray(frame)


def _hdf5_window(pixels: tuple, shape: tuple[int, int]) -> tuple[tuple, tuple] | None:
    """Return the disk rectangle and the indices within it for a detector spot."""
    if len(pixels) != 2:
        return None
    if all(isinstance(p, slice) and p.step in (None, 1) for p in pixels):
        return pixels, ()
    # fit-grains supplies grids of row and column indices for a spot.
    if not all(isinstance(p, np.ndarray) and p.dtype.kind in 'iu' and p.size for p in pixels):
        return None
    box = tuple(slice(int(p.min()), int(p.max()) + 1) for p in pixels)
    if any(s.start < 0 or s.stop > n for s, n in zip(box, shape)):
        return None
    return box, tuple(p - s.start for p, s in zip(pixels, box))


def _fch5_reader(source: FrameCacheImageSeriesAdapter, budget: int, roi: tuple | None) -> FrameReader:
    """Read spot rows from disk. Unsorted frames and duplicate pixels use whole-frame sums."""
    if isinstance(source._fname, h5py.Group):
        group = source._fname[source._path] if source._path else source._fname
    else:
        # Each of the two HDF5 datasets has its own chunk cache.
        group = h5py.File(source._fname, 'r', rdcc_nbytes=budget // 4)
    indices, values = group['indices'], group['data']
    bounds = group['frame_ids'][()].reshape(-1, 2)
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
        if not pixels and roi is None:
            return read(start, stop)
        rows = panel_rows[pixels[0]] if pixels else panel_rows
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

    return frame


def _cached_frames(load: Callable[[int], Frame], budget: int) -> Callable[[int], Frame]:
    """Retain the most recently used frames that fit in the worker's byte budget."""
    if not budget:
        return load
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

    return read


class LazyImages(ImageSeriesABC):
    """An image series backed by one frame reader, opened on first use."""

    def __init__(self, source: Any, budget: int, *, sparse: bool, roi: tuple | None,
                 reopen: Callable[[], imageseries.ImageSeries] | None) -> None:
        self.metadata, self._length = source.metadata, len(source)
        self._source, self._reopen, self._pid = source, reopen, os.getpid()
        self._reader: FrameReader | None = None
        self._roi, self._budget, self._sparse = roi, budget, sparse
        self._cache_style = source._style if type(source) is FrameCacheImageSeriesAdapter else None

    def __len__(self) -> int:
        return self._length

    @property
    def _adapter(self) -> Any:
        if self._pid != os.getpid():
            if self._reopen:
                self._source = self._reopen()._adapter
            elif self._pid is not None and hasattr(self._source, '__setstate__'):
                # File-backed adapters reopen their handles when copied after fork.
                self._source = copy(self._source)
            self._reader = None
            self._pid = os.getpid()
        return self._source

    @cached_property
    def shape(self) -> tuple[int, int]:
        return (tuple(s.stop - s.start for s in self._roi) if self._roi
                else tuple(self._adapter.shape))

    @cached_property
    def dtype(self) -> np.dtype:
        return np.dtype(self._adapter.dtype)

    def _make_reader(self, source: Any) -> FrameReader:
        roi, sparse, style = self._roi, self._sparse, self._cache_style
        budget = self._budget
        borrowed = not style and type(source) not in (NpzImages, HDF5ImageSeriesAdapter)

        def prepare(frame: Any) -> Frame:
            if not isinstance(frame, np.ndarray):
                # A detector can reuse this buffer before a map batch consumes it.
                frame = frame.tocsr(copy=borrowed) if issparse(frame) else np.asarray(frame)
            if roi:
                frame = frame[roi]
            if sparse and style and not isinstance(frame, np.ndarray):
                # Match the registered adapter's accumulation into dense zeros.
                frame.data += frame.dtype.type(0)
                frame.eliminate_zeros()
            elif sparse and _supports_csr(frame.dtype):
                frame = csr_array(frame)
            elif (isinstance(frame, np.ndarray) and (roi or borrowed)
                  and (sparse or frame.nbytes <= budget)):
                # Detach streamed detector buffers and cached crops from their parent.
                frame = frame.copy()
            return frame

        if style == 'fch5':
            rows = _fch5_reader(source, budget, roi)
            return lambda i, pixels: _sample(prepare(rows(i, pixels)), pixels, not sparse)
        windows = False
        if style:
            path = (os.path.join(os.path.dirname(source._fname), source._cache)
                    if source._from_yml else source._fname)
            load = partial(_npz_frame, _NpzReader(path), shape=source.shape, dtype=self.dtype)
        elif type(source) is NpzImages:
            load = partial(_npz_frame, source._arrs, shape=source.shape, dtype=source.dtype)
        elif type(source) is HDF5ImageSeriesAdapter:
            load = partial(source._read_frame, region=roi or ())
            # A sparse frame may still fit when the dense image exceeds the budget.
            dense = not (sparse and _supports_csr(source.dtype))
            height, width = source.shape
            frame_bytes = height * width * source.dtype.itemsize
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
    if type(source) is RoiImageSeries:
        if source._images is not None:
            return series
        row, col = source._roi
        height, width = source.shape
        roi = slice(row, row + height), slice(col, col + width)
        source = source._parent
    if type(source) in (NpzImages, _AdapterImageSeries) and source._images is not None:
        return series
    if type(source) is _AdapterImageSeries:
        reopen = getattr(source, '_open', None)
        source = source._series
    while type(source) in (imageseries.ImageSeries, OmegaImageSeries):
        source = source._adapter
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
    elif type(source) is RawImageSeriesAdapter and reopen is None:
        # Raw frames use seek/read. Each worker needs a separate file position.
        reopen = partial(imageseries.open, source._descriptor, source.format, **source.kwargs)
    return LazyImages(source, budget, sparse=sparse, roi=roi, reopen=reopen)
