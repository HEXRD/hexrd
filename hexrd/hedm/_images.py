"""Sparse image access for HEDM experiments backed by registered image readers."""
from __future__ import annotations
import os
import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from hexrd.core.experiment import ImageSeries, _pixel_chunks

if TYPE_CHECKING:
    from scipy.sparse import csr_array
    from hexrd.core.imageseries.imageseriesabc import RegionType
    from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter

_FCH5_PARALLEL_MIN_PIXELS = 128 * 1024**2


def _fch5_pixels(row: np.ndarray, col: np.ndarray, data: np.ndarray,
                 shape: tuple[int, int], threshold: float | None) -> tuple[np.ndarray, np.ndarray]:
    from scipy.sparse import csr_array

    canonical = row.dtype.kind in 'iu'
    if canonical:
        if (np.any(row < 0) or np.any(col < 0)
                or np.any(row >= shape[0]) or np.any(col >= shape[1])):
            raise ValueError('frame-cache pixel index is out of bounds')
        ids = np.multiply(row, shape[1], dtype=np.int64)
        ids += col
        canonical = bool(np.all(ids[1:] > ids[:-1]))
    if not canonical:
        frame = csr_array((data, (row, col)), shape=shape, dtype=data.dtype).tocoo()
        ids, data = frame.row.astype(np.int64) * shape[1] + frame.col, frame.data
    if threshold is not None:
        data = data.astype(np.float64, copy=False)
        keep = ~(data < threshold)
        ids, data = ids[keep], data[keep]
    return ids, data


def _fch5_chunks(
    adapter: FrameCacheImageSeriesAdapter, row_of_frame: np.ndarray, max_pixels: int,
    threshold: float | None, max_workers: int, panel: str | list[str] | None,
) -> Iterator[tuple[np.ndarray, ...]]:
    from concurrent.futures import ThreadPoolExecutor
    import psutil
    from hexrd.core.extensions import transforms
    from hexrd.core.imageseries.load._fch5 import foreground_reader, frame_reader
    from hexrd.core.utils.concurrent import map_buffered
    from hexrd.hedm._progress import activity, check_cancelled

    with adapter._fch5_group_cm() as group:
        frames = group['frame_ids'][()].reshape(-1, 2)
        shape, dtype = tuple(adapter.shape), adapter.dtype
        compact = None
        if threshold is not None and np.isfinite(threshold) and dtype == np.float64 and max(shape) < 2**31:
            # The compactor uses a strict cut. Map histograms include equality.
            compact = foreground_reader(group, len(adapter), shape, np.nextafter(threshold, -np.inf))
        columns = frame_reader(group) if compact is None else None
        data, indices = group['data'], group['indices']

        def read(index: int) -> tuple[np.ndarray, np.ndarray]:
            bounds = frames[index]
            if columns is not None:
                values, row, col = columns(bounds)
            else:
                assert compact is not None
                frame = compact[0](index)
                if frame is not None:
                    values, cols, ptr = frame
                    ids = np.empty(len(cols), dtype=np.int64)
                    transforms._csrPixelIds(ptr, cols, shape[1], ids)
                    return ids, values
                # Noncanonical coordinates must be coalesced before thresholding.
                first, last = bounds
                values = data[first:last, 0]
                row, col = indices[first:last, :2].T
            return _fch5_pixels(row, col, values.astype(dtype, copy=False), shape, threshold)

        lengths = frames[:, 1] - frames[:, 0]
        if max_workers > 1 and lengths.sum() >= _FCH5_PARALLEL_MIN_PIXELS:
            largest = max(1, int(lengths.max(initial=0)))
            workers = max(1, min(12, max_workers, len(frames), os.cpu_count() or 1,
                                 psutil.virtual_memory().available // (64 * largest)))
            activity(f'Reading {panel} with {workers} FCH5 decoder threads')
            with ThreadPoolExecutor(workers) as pool:
                for i, (ids, vals) in enumerate(map_buffered(pool, read, range(len(frames)), 2 * workers)):
                    check_cancelled()
                    yield ids, vals.astype(np.float64, copy=False), np.array([0, len(ids)]), row_of_frame[i:i+1]
        else:
            def serial() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for i in range(len(frames)):
                    check_cancelled()
                    yield read(i)
            yield from _pixel_chunks(serial(), row_of_frame, max_pixels)


class _AdapterImageSeries(ImageSeries):
    """Expose registered image-series formats as sparse frames for map building."""

    # A registered source can supply several panel ROIs, or omit its panel ID.
    panel: str | list[str] | None  # type: ignore[assignment]

    def __init__(
        self, panel: str | list[str] | None, filename: Any, fmt: str | None = None,
        args: dict[str, Any] | None = None, max_workers: int = 1,
    ) -> None:
        from hexrd.core import imageseries

        series = filename if fmt is None else imageseries.open(filename, fmt, **(args or {}))
        self._initialize(panel, series, max_workers)

    def _initialize(self, panel: str | list[str] | None, series: Any, max_workers: int) -> None:
        from hexrd.core.imageseries.omega import OmegaImageSeries

        while isinstance(series, OmegaImageSeries):
            series = series._adapter
        self._series = series
        self._shape = tuple(self._series.shape)
        self._dtype = self._series.dtype
        self._max_workers = max_workers
        self.panel = panel if panel is not None else self._series.metadata.get('panel')
        self.omega = np.radians(self._series.metadata['omega'])
        self._n_frames = len(self._series)
        self._images = None
        self._frames: dict[int, csr_array] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        del state['_lock']
        state.update(_images=None, _frames={})
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self._frames = {}
        self._lock = threading.Lock()

    def pixel_chunks(self, row_of_frame: np.ndarray, max_pixels: int = 8_000_000,
                     threshold: float | None = None) -> Iterator[tuple[np.ndarray, ...]]:
        from scipy.sparse import csr_array
        from hexrd.core.imageseries.baseclass import unwrap_image_series
        from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC
        from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
        from hexrd.core.imageseries.process import ProcessedImageSeries
        from hexrd.core.extensions import transforms as native
        from hexrd.hedm._progress import check_cancelled

        if isinstance(self._series, ImageSeries):
            yield from self._series.pixel_chunks(row_of_frame, max_pixels, threshold)
            return
        adapter = unwrap_image_series(self._series)
        if isinstance(adapter, FrameCacheImageSeriesAdapter) and adapter._style == 'fch5':
            yield from _fch5_chunks(adapter, row_of_frame, max_pixels, threshold, self._max_workers, self.panel)
            return

        def sparse_frame(series: ImageSeriesABC, i: int) -> csr_array:
            if type(series) is ProcessedImageSeries:
                if any(k != series.RECT or series._opdict[k] != series._rectangle
                       for k, _ in series.oplist):
                    return csr_array(series[i])
                frame = sparse_frame(series._imser, series._get_index(i))
                for _, region in series.oplist:
                    frame = series._rectangle(frame, region)
                return frame
            adapter = unwrap_image_series(series)
            if adapter is not series:
                return sparse_frame(adapter, i)
            read = getattr(series, 'sparse_frame', None)
            return read(i) if callable(read) else csr_array(series[i])

        def pixels() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            for i in range(len(self)):
                check_cancelled()
                frame = sparse_frame(self._series, i)
                ids = np.empty(frame.nnz, dtype=np.int64)
                native._csrPixelIds(frame.indptr, frame.indices, frame.shape[1], ids)
                yield ids, frame.data

        yield from _pixel_chunks(pixels(), row_of_frame, max_pixels)

    def _read_frame(self, i: int) -> csr_array:
        from scipy.sparse import csr_array
        from hexrd.core.imageseries.baseclass import unwrap_image_series
        from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter, read_fch5_frame

        adapter = unwrap_image_series(self._series)
        if (type(adapter) is FrameCacheImageSeriesAdapter and adapter._style == 'fch5'
                and not adapter._framelist_was_loaded):
            with adapter._fch5_group_cm() as group:
                start, stop = group['frame_ids'][2 * i:2 * i + 2]
                frame = read_fch5_frame(group['data'], group['indices'], start, stop, self.shape, self.dtype)
            # This frame belongs to the view. Match CSR conversion of a dense frame.
            frame.data.flags.writeable = True
            frame.eliminate_zeros()
            return frame
        return csr_array(self._series[i])

    def _frame_at(self, index: int, *, retain: bool) -> csr_array:
        i = range(len(self))[index]
        with self._lock:
            if self._images is not None:
                return self._images[i]
            if i in self._frames:
                return self._frames[i]
            if retain:
                self._frames[i] = self._read_frame(i)
                return self._frames[i]
        return self._read_frame(i)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple):
            region = self._frame_at(key[0], retain=False)[key[1:]]
            return region.toarray() if hasattr(region, 'toarray') else region
        if isinstance(key, slice):
            return [self[i] for i in range(len(self))[key]]
        return self._frame_at(key, retain=True)

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        return self[frame_idx, slice(*region[0]), slice(*region[1])]

    @property
    def images(self) -> list[csr_array]:
        with self._lock:
            if self._images is None:
                from scipy.sparse import csr_array

                # Keep edits to individually requested frames when materializing the series.
                self._images = [self._frames[i] if i in self._frames else csr_array(self._series[i])
                                for i in range(len(self))]
                self._frames.clear()
        return self._images

    @property
    def metadata(self) -> dict[str, Any]:
        return self._series.metadata
