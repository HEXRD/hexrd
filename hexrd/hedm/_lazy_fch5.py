"""Read sparse FCH5 spot windows on demand during grain fitting."""

from collections.abc import Callable
from functools import cached_property, lru_cache, partial
import os
from typing import Any

import h5py
import numpy as np
from scipy.sparse import csr_array, issparse, sparray

from hexrd.core.experiment import RoiImageSeries
from hexrd.core.imageseries import ImageSeries
from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC, RegionType
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm.experiment import _AdapterImageSeries


def _row_offsets(
    indices: h5py.Dataset, height: int, start: int, stop: int
) -> np.ndarray | None:
    """Index a sorted frame by detector row. Unsorted frames use the full CSR read."""
    rows = indices[start:stop, 0]
    if rows.dtype.kind not in 'iu' or np.any(rows[1:] < rows[:-1]):
        return None
    if len(rows) and (rows[0] < 0 or rows[-1] >= height):
        return None
    edges = np.arange(height + 1, dtype=np.min_scalar_type(height))
    return start + np.searchsorted(rows, edges)


class FitFrameCache(ImageSeriesABC):
    """Open the detector file on the first pixel request in each fit worker."""

    def __init__(
        self, source: FrameCacheImageSeriesAdapter, omega: OmegaImageSeries,
        roi: tuple[slice, slice] | None, budget: int, sparse: bool,
    ) -> None:
        self.filename = os.fspath(source._fname)
        self.metadata, self.dtype = omega.metadata, source.dtype
        self.shape, self._full_shape = tuple(omega.shape), tuple(source.shape)
        self._roi, self._budget, self._sparse = roi, budget, sparse
        self._rows = np.arange(self._full_shape[0])
        if roi:
            self._rows = self._rows[roi[0]]

    def __len__(self) -> int:
        return len(self.metadata['omega'])

    @cached_property
    def _datasets(self) -> tuple[h5py.Dataset, h5py.Dataset, np.ndarray]:
        # The two pixel datasets each get a quarter of the budget for decoded chunks.
        file = h5py.File(self.filename, 'r', rdcc_nbytes=self._budget // 4)
        return file['indices'], file['data'], file['frame_ids'][()].reshape(-1, 2)

    @cached_property
    def _offsets(self) -> Callable[[int, int], np.ndarray | None]:
        height = int(self._full_shape[0])
        table_bytes = (height + 1) * np.dtype(np.intp).itemsize
        lookup = partial(_row_offsets, self._datasets[0], height)
        return lru_cache(maxsize=self._budget // (2 * table_bytes))(lookup)

    def __getstate__(self) -> dict[str, Any]:
        # Workers open their own datasets and start with an empty cache.
        return {k: v for k, v in vars(self).items() if k not in ('_datasets', '_offsets')}

    def _read_rows(self, index: int, rows: np.ndarray | None) -> csr_array:
        indices, data, bounds = self._datasets
        start, stop = map(int, bounds[index])
        if rows is not None:
            if rows.size:
                offsets = self._offsets(start, stop)
                if offsets is not None:
                    start, stop = offsets[rows.min()], offsets[rows.max() + 1]
            else:
                stop = start
        ij = indices[start:stop]
        frame = csr_array((data[start:stop, 0], (ij[:, 0], ij[:, 1])),
                          shape=self._full_shape, dtype=self.dtype)
        if frame.nnz < stop - start and (start, stop) != tuple(bounds[index]):
            # SciPy's full-frame sort can change the summation order of duplicates.
            return self._read_rows(index, None)
        if self._sparse:
            # The experiment adapter accumulates sparse values into dense zeros.
            frame.data += self.dtype.type(0)
            frame.eliminate_zeros()
        return frame[self._roi] if self._roi else frame

    def __getitem__(self, key: int | tuple | slice) -> np.ndarray | sparray | list:
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        index, pixels = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        rows = self._rows if self._roi else None
        if pixels:
            rows = self._rows[pixels[0]]
        frame = self._read_rows(range(len(self))[index], rows)
        if not pixels:
            return frame if self._sparse else frame.toarray()
        if (not self._sparse and len(pixels) == 2
                and all(isinstance(p, np.ndarray) for p in pixels)):
            # The registered frame-cache adapter pairs flattened coordinate arrays.
            row, col = pixels
            return frame[row.ravel(), col.ravel()].reshape(row.shape)
        result = frame[pixels]
        return result.toarray() if issparse(result) else np.asarray(result)

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        return self[index, slice(*region[0]), slice(*region[1])]


def lazy_fit_images(omega: OmegaImageSeries, budget: int) -> OmegaImageSeries:
    """Replace plain file-backed FCH5 views, preserving custom frame processing."""
    if type(omega) is not OmegaImageSeries:
        return omega
    source, roi = omega._adapter, None
    sparse = type(source) in (_AdapterImageSeries, RoiImageSeries)
    if type(source) is RoiImageSeries:
        if source._images is not None:
            return omega
        row, col = source._roi
        height, width = source.shape
        roi = slice(row, row + height), slice(col, col + width)
        source = source._parent
    if type(source) is _AdapterImageSeries:
        if source._images is not None:
            return omega
        source = source._series
    if type(source) is ImageSeries:
        source = source._adapter
    if (
        type(source) is FrameCacheImageSeriesAdapter
        and source._style == 'fch5'
        and isinstance(source._fname, (str, os.PathLike))
        and not source._framelist_was_loaded
    ):
        return OmegaImageSeries(FitFrameCache(source, omega, roi, budget, sparse))
    return omega
