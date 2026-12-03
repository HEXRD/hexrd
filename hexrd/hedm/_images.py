"""Read detector images on demand with a private cache in each fit worker."""
import os
from collections import OrderedDict
from collections.abc import Callable
from copy import copy
from functools import cached_property, partial
from typing import Any

import h5py
import numpy as np
from scipy.sparse import issparse

from hexrd.core import imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC, RegionType
from hexrd.core.imageseries.load.framecache import (
    Frame, FrameCacheImageSeriesAdapter, as_sparse, dense, fch5_reader, npz_frame,
    sample_pixels,
)
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.core.utils.npz import _NpzReader

Series = ImageSeriesABC | NpzImages | RoiImageSeries


def _cached_frames(load: Callable[[int], Frame], budget: int) -> Callable:
    frames: OrderedDict[int, tuple[Frame, int]] = OrderedDict()
    free = budget

    def read(index: int, rows: np.ndarray | None = None) -> Frame:
        nonlocal free
        if index in frames:
            frames.move_to_end(index)
            return frames[index][0]
        frame = load(index)
        size = (frame.data.nbytes + frame.indices.nbytes + frame.indptr.nbytes
                if issparse(frame) else frame.nbytes)
        if 0 < size <= budget:
            while free < size:
                _, (_, released) = frames.popitem(last=False)
                free += released
            if isinstance(frame, np.ndarray):
                frame = frame.copy()
            frames[index] = frame, size
            free -= size
        return frame

    return read


class LazyImages(ImageSeriesABC):
    """An image series backed by one frame reader, opened on first use."""

    def __init__(self, source: Any, budget: int, *, sparse: bool, roi: tuple | None,
                 reopen: Callable | None) -> None:
        self.metadata, self._length = source.metadata, len(source)
        self._source, self._reopen, self._pid = source, reopen, os.getpid()
        self._roi, self._budget, self._sparse = roi, budget, sparse
        self._frame_cache = type(source) is FrameCacheImageSeriesAdapter

    def __len__(self) -> int:
        return self._length

    @cached_property
    def _adapter(self) -> Any:
        if self._reopen and (self._source is None or self._pid != os.getpid()):
            return self._reopen()._adapter
        return self._source

    @cached_property
    def shape(self) -> tuple[int, int]:
        return (tuple(s.stop - s.start for s in self._roi) if self._roi
                else tuple(self._adapter.shape))

    @cached_property
    def dtype(self) -> np.dtype:
        return np.dtype(self._adapter.dtype)

    @cached_property
    def _rows(self) -> np.ndarray:
        rows = np.arange(self._adapter.shape[0])
        return rows[self._roi[0]] if self._roi else rows

    @cached_property
    def _read(self) -> Callable:
        source = self._adapter
        roi, sparse, frame_cache = self._roi, self._sparse, self._frame_cache

        def prepare(frame: Frame) -> Frame:
            if issparse(frame):
                frame = frame.tocsr()
            if roi:
                frame = frame[roi]
            if sparse and frame_cache and issparse(frame):
                # Match the registered adapter's accumulation into dense zeros.
                frame.data += frame.dtype.type(0)
                frame.eliminate_zeros()
            elif sparse:
                frame = as_sparse(frame)
            return frame

        if frame_cache:
            if source._style == 'fch5':
                group = source._fch5_group(rdcc_nbytes=self._budget // 4)
                read = fch5_reader(group, source.shape, self.dtype, self._budget // 2)
                return lambda index, rows: prepare(read(index, rows))
            load = partial(npz_frame, _NpzReader(source.cache_file),
                           shape=source.shape, dtype=self.dtype)
        else:
            load = source.read_frame if type(source) is NpzImages else source.__getitem__
        return _cached_frames(lambda index: prepare(load(index)), self._budget)

    def __getstate__(self) -> dict:
        state = {k: v for k, v in vars(self).items() if k not in ('_read', '_adapter')}
        if self._reopen:
            state['_source'] = None
        return state

    def __getitem__(self, key: int | tuple | slice) -> Frame | list:
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        index, pixels = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        rows = None
        if self._frame_cache and (pixels or self._roi):
            rows = self._rows[pixels[0]] if pixels else self._rows
        frame = self._read(range(len(self))[index], rows)
        if pixels:
            return sample_pixels(frame, pixels, flat=self._frame_cache and not self._sparse)
        return dense(frame) if self._frame_cache and not self._sparse else frame

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        return np.asarray(self[index, slice(*region[0]), slice(*region[1])])


def _open_group(filename: str, path: str, budget: int) -> imageseries.ImageSeries:
    group = h5py.File(filename, 'r', rdcc_nbytes=budget // 4)[path]
    return imageseries.open(group, 'frame-cache', style='fch5')


def lazy_images(series: Series, budget: int = 0) -> Series:
    """Keep ROI coordinates, preprocessing and preloaded pixel edits intact."""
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
        # Built-in operations are bound methods. Keep their reader process-local too.
        processed._opdict = source._opdict.copy()
        for key, op in source._opdict.items():
            if getattr(op, '__self__', None) is source:
                processed._opdict[key] = op.__get__(processed)
        source = processed
    if type(source) is FrameCacheImageSeriesAdapter:
        if source._framelist_was_loaded:
            return series
        if isinstance(source._fname, h5py.Group):
            group = source._fch5_group()
            if group.file.mode == 'r' and group.file.driver in ('sec2', 'stdio', 'windows'):
                reopen = partial(_open_group, group.file.filename, group.name, budget)
    return LazyImages(source, budget, sparse=sparse, roi=roi, reopen=reopen)
