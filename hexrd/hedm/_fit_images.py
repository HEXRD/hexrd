"""Fit-only sparse sampling and bounded lazy FCH5 decoding."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from copy import copy
from functools import cached_property, partial
import logging
import multiprocessing as mp
from multiprocessing.connection import Connection
from shutil import disk_usage
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
import os
from threading import Lock
from time import monotonic
import traceback
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence, overload

import numpy as np
from scipy.sparse import csr_array

from hexrd.core.experiment import ImageSeries as ExperimentImages, RoiImageSeries
from hexrd.core.utils.concurrent import map_buffered
from hexrd.hedm._images import _file_identity
from hexrd.core.imageseries.baseclass import ImageSeries, unwrap_image_series
from hexrd.core.imageseries.imageseriesabc import RegionType
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter, _readonly_frame, read_fch5_frame
from hexrd.core.imageseries.load._fch5 import CSRFrame, ColumnReader, _can_map_chunks, _column, foreground_reader
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm._progress import activity, check_cancelled, operation
from hexrd.hedm.experiment import HedmExperiment, ImageCache, _AdapterImageSeries, _FCH5_PARALLEL_MIN_PIXELS


if TYPE_CHECKING:
    from hexrd.hedm.xrdutil.utils import Patch


logger = logging.getLogger(__name__)
_ImageProgress = Callable[[str | int], None]
_Scratch = Callable[[Path | None], Path]
_SMALL_FIT_INDEX_BYTES = 512 * 1024**2


class _FitImageSeries(ImageSeries):
    """Read sparse frames without materializing a registered cache's dense images.

    Lazy FCH5 frames share a byte-bounded LRU. Dataset handles are process-local
    and excluded from pickle state; borrowed groups remain caller-owned.
    Patch reads decode only the requested row span, caching row offsets.
    """

    def __iter__(self) -> Iterator[csr_array]:
        return (self._frame(i) for i in range(len(self)))

    @overload
    def __getitem__(self, key: int) -> csr_array: ...

    @overload
    def __getitem__(self, key: tuple) -> np.ndarray: ...

    @overload
    def __getitem__(self, key: slice) -> list[csr_array]: ...

    def __getitem__(
        self, key: int | tuple | slice
    ) -> csr_array | np.ndarray | list[csr_array]:
        if isinstance(key, slice):
            return [self._frame(i) for i in range(*key.indices(len(self)))]
        if isinstance(key, tuple):
            return self._pixels(key)
        return self._frame(key)

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        return self._frame(index)[slice(*region[0]), slice(*region[1])].toarray()

    def __init__(self, source: Any, cache_size_mb: float | None = None) -> None:
        while isinstance(source, OmegaImageSeries):
            source = source._adapter
        if isinstance(source, _AdapterImageSeries):
            source = source._series
        super().__init__(source)
        self.frame_cache = unwrap_image_series(source)
        lazy = isinstance(self.frame_cache, FrameCacheImageSeriesAdapter) and self.frame_cache._style == 'fch5'
        self._budget = int(cache_size_mb * 1024**2) if lazy and cache_size_mb is not None else None
        self._region_columns: tuple[ColumnReader, ColumnReader] | None = None
        self._frames: OrderedDict[int | tuple, csr_array | np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    @classmethod
    def configured(cls, source: Any, cache: ImageCache, readers: int = 1) -> '_FitImageSeries':
        return cls(source, cache.max_size_mb / readers if cache.mode == 'lazy' else None)

    @property
    def can_index(self) -> bool:
        return bool(self._budget) and self.dtype == np.float64

    @property
    def npz_path(self) -> str | os.PathLike[str] | None:
        source = self.frame_cache
        if type(source) is RoiImageSeries:
            source = source._parent
        if type(source) is ExperimentImages:
            return source._filename
        if (type(source) is FrameCacheImageSeriesAdapter and source._style == 'npz'
                and isinstance(source._fname, (str, os.PathLike))):
            return source._fname
        return None

    def __reduce__(self) -> tuple:
        # Each spawned worker starts with an empty cache and its own HDF5 handle.
        megabytes = None if self._budget is None else self._budget / 1024**2
        return type(self), (self._adapter, megabytes)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Older pickled fit contexts stored the source and budget as a dict.
        self.__dict__.update(state)
        megabytes = None if self._budget is None else self._budget / 1024**2
        _FitImageSeries.__init__(self, self._adapter, megabytes)

    def _datasets(self) -> dict[str, Any]:
        source = getattr(self, '_source', None)
        if source is None or source[0] != os.getpid():
            self._region_columns = None
            if source is not None:
                source[1].__exit__(None, None, None)
            manager = self.frame_cache._fch5_group_cm()
            group = manager.__enter__()
            self._source = (
                os.getpid(),
                manager,
                {name: group[name] for name in ('indices', 'data', 'frame_ids')},
            )
        return self._source[2]

    def close(self) -> None:
        with self._lock:
            self._region_columns = None
            source = self.__dict__.pop('_source', None)
            if source is not None:
                source[1].__exit__(None, None, None)
            self._frames.clear()
            self._bytes = 0

    def __del__(self) -> None:
        if hasattr(self, '_lock'):
            self.close()

    @staticmethod
    def _size(frame: csr_array | np.ndarray) -> int:
        if isinstance(frame, np.ndarray):
            return frame.nbytes
        return frame.data.nbytes + frame.indices.nbytes + frame.indptr.nbytes

    def _remember(self, key: int | tuple, frame: csr_array | np.ndarray) -> None:
        size = self._size(frame)
        assert self._budget is not None
        if size <= self._budget:
            while self._frames and self._bytes + size > self._budget:
                self._bytes -= self._size(self._frames.popitem(last=False)[1])
            self._frames[key] = frame
            self._bytes += size

    def _row_offsets(self, source_rows: np.ndarray, start: int) -> np.ndarray | None:
        height = int(self.shape[0])
        if len(source_rows) and not (0 <= source_rows[0] and source_rows[-1] < height
                                     and np.all(source_rows[:-1] <= source_rows[1:])):
            return None
        dtype = source_rows.dtype
        if dtype.kind not in 'iu' or height > np.iinfo(dtype).max:
            dtype = np.dtype('int64')
        bins = np.arange(height + 1, dtype=dtype.newbyteorder('='))
        return start + np.searchsorted(source_rows, bins)

    def _prefetch_spot_rows(self, frames: np.ndarray) -> None:
        """Read row offsets concurrently for the exposures this tolerance pass will sample."""
        if not self.can_index or type(self.frame_cache) is not FrameCacheImageSeriesAdapter:
            return
        with self._lock:
            missing = [i for i in np.unique(frames) if i not in self._frames and (i, 'rows') not in self._frames]
            available = (self._budget or 0) - self._bytes - len(missing) * (int(self.shape[0]) + 1) * 8
            if len(missing) < 2 or available <= 0:
                return
            try:
                group = self._datasets()
                bounds = group['frame_ids'][()].reshape(-1, 2)[missing]
                sizes = [int(b) - int(a) for a, b in bounds]
                if sum(sizes) < _FCH5_PARALLEL_MIN_PIXELS:
                    return
                indices = group['indices']
                workers = min(8, os.cpu_count() or 1, available // max(1, max(sizes) * (indices.dtype.itemsize + 1)))
                if workers < 2:
                    return
                if self._region_columns is None:
                    read, index_map = _column(indices)
                    if index_map is not None:
                        values, value_map = _column(group['data'])
                        if value_map is not None:
                            self._region_columns = values, read
                else:
                    _, read = self._region_columns

                def offsets(bound: np.ndarray) -> np.ndarray | None:
                    a, b = map(int, bound)
                    return self._row_offsets(read(a, b, 0), a)

                with ThreadPoolExecutor(workers) as pool:
                    for i, result in zip(missing, map_buffered(pool, offsets, bounds, workers * 2)):
                        if result is not None:
                            self._remember((i, 'rows'), result)
            except (IndexError, KeyError, OSError, MemoryError, RuntimeError, TypeError, ValueError):
                return  # The regular read handles failures at the point of use.

    def _frame(self, index: int, row_span: tuple[int, int] | None = None) -> csr_array:
        index = range(len(self))[index]
        source = self.frame_cache
        if self._budget is None:
            read = getattr(source, 'sparse_frame', None)
            return read(index) if callable(read) else csr_array(self._adapter[index])
        with self._lock:
            cached = self._frames.get(index)
            if isinstance(cached, csr_array):
                self._frames.move_to_end(index)
                return cached
            if row_span == (0, 0):
                return csr_array(tuple(self.shape), dtype=self.dtype)
            group = self._datasets()
            key = (index, 'rows')
            offsets = self._frames.get(key) if row_span is not None else None
            if offsets is None:
                start, stop = map(int, group['frame_ids'][2 * index : 2 * index + 2])
                if row_span is not None:
                    offsets = self._row_offsets(group['indices'][start:stop, 0], start)
                if offsets is None:
                    frame = read_fch5_frame(group['data'], group['indices'], start, stop, self.shape, self.dtype)
                    self._remember(index, frame)
                    return frame
                self._remember(key, offsets)
            else:
                self._frames.move_to_end(key)
            assert isinstance(offsets, np.ndarray) and row_span is not None
            start, stop = offsets[row_span[0]], offsets[row_span[1]]
            if self._region_columns is None:
                return read_fch5_frame(group['data'], group['indices'], start, stop, self.shape, self.dtype)
            values, indices = self._region_columns
            return _readonly_frame(values(start, stop, 0), indices(start, stop, 0),
                                   indices(start, stop, 1), self.shape, self.dtype)

    def _pixels(self, key: tuple) -> np.ndarray:
        cached = isinstance(self.frame_cache, FrameCacheImageSeriesAdapter)
        row_span = None
        if len(key) == 3 and isinstance(key[1], np.ndarray) and key[1].dtype.kind in 'iu':
            rows = key[1]
            row_span = (0, 0)
            if rows.size:
                height = int(self.shape[0])
                first, last = int(rows.min()), int(rows.max())
                if first < -height or last >= height:
                    raise IndexError('pixel index out of range')
                if first < 0:
                    rows = rows.astype(np.int64) % height
                    first, last = int(rows.min()), int(rows.max())
                row_span = first, last + 1
        result = sample_pixels(self._frame(key[0], row_span), key[1:], flatten=cached)
        # The historical experiment view accumulates sparse values into dense zeros.
        return result + np.zeros((), dtype=self.dtype) if cached else result


def fit_image_series(experiment: HedmExperiment, workers: int = 1) -> dict[str, OmegaImageSeries]:
    if workers < 1:
        raise ValueError('workers must be positive')
    cache = experiment.fit_grains.image_cache
    sources = experiment.image_series
    return {name: OmegaImageSeries(_FitImageSeries.configured(series, cache, workers * len(sources)))
            for name, series in sources.items()}


def file_backed_images(series: dict[str, OmegaImageSeries], *, lazy_only: bool = False) -> bool:
    """These readers can reopen their files independently in a fresh process."""
    return all(isinstance(view := getattr(omega, '_adapter', None), _FitImageSeries)
               and ((view._budget is not None and isinstance(view.frame_cache._fname, (str, os.PathLike)))
                    or (not lazy_only and view.npz_path is not None))
               for omega in series.values())


def _small_npz_index(view: _FitImageSeries) -> bool:
    """Bound the cost of building an index for just a few grains using ZIP metadata."""
    path = view.npz_path
    if path is None:
        return False
    # Each stored pixel has at least one byte each of row, column and value.
    # The index needs 12 bytes per pixel plus a row pointer table for every frame.
    try:
        with ZipFile(path) as archive:
            unpacked = sum(member.file_size for member in archive.infolist())
        return 4 * (unpacked + len(view) * (int(view.shape[0]) + 1)) <= _SMALL_FIT_INDEX_BYTES
    except (OSError, BadZipFile):
        return False


def sample_pixels(frame: csr_array, key: tuple, *, flatten: bool = False) -> np.ndarray:
    """Read pixels; ``flatten`` retains FrameCache's flat-index convention."""
    shape = None
    if len(key) == 2 and all(isinstance(k, np.ndarray) for k in key):
        rows, cols = key = tuple(
            k.astype(np.int64, copy=False) if k.dtype.kind == 'i' else k for k in key
        )
        if flatten or (rows.shape == cols.shape and rows.ndim == 2 and rows.size
                       and all(k.dtype.kind in 'iu' for k in key)):
            key, shape = (rows.ravel(), cols.ravel()), rows.shape
    result = frame[key]
    dense = result.toarray() if hasattr(result, 'toarray') else np.asarray(result)
    if shape is None:
        return dense
    if not flatten:
        dense += np.zeros((), dtype=dense.dtype)
    return dense.reshape(shape)


class SpotImageSeries(ImageSeries):
    """Nearest-neighbor spot measurement on frame-indexed CSR buffers."""

    # Preserve the public spot record's mass/maximum dtypes for eager integer inputs.
    integer_dtype: np.dtype | None = None

    def __init__(self, source: Any, path: str, offsets: np.ndarray) -> None:
        super().__init__(source)
        self.path, self.offsets = path, offsets

    def __getstate__(self) -> dict[str, Any]:
        # Workers reopen the pixel maps and start their own thread pool on demand.
        return {k: v for k, v in vars(self).items() if k not in ('arrays', 'executor')}

    def close(self) -> None:
        pool = self.__dict__.pop('executor', None)
        if pool is not None:
            pool.shutdown()
        arrays = self.__dict__.pop('arrays', None)
        if arrays is not None:
            for array in arrays[:3]:
                if (mapping := getattr(array, '_mmap', None)) is not None:
                    mapping.close()

    @cached_property
    def arrays(self) -> tuple[np.ndarray, ...]:
        directory = Path(self.path)

        def column(name: str, dtype: type) -> np.ndarray:
            if self.offsets[-1]:
                return np.memmap(directory / name, dtype, mode='r')
            return np.empty(0, dtype)

        return (
            column('values', np.float64),
            column('columns', np.int32),
            np.memmap(directory / 'pointers', np.int32, mode='r', shape=(len(self), self.shape[0] + 1)),
            self.offsets,
        )

    @cached_property
    def executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=4)

    def _make_pixel_patches(self, *args: Any, **kwargs: Any) -> 'Sequence[Patch]':
        from hexrd.hedm.xrdutil.utils import _PixelPatches, make_reflection_patches

        if getattr(self.get_peaks, '__func__', None) is not _native_get_peaks:
            return list(make_reflection_patches(*args, **kwargs))
        return _PixelPatches(partial(make_reflection_patches, *args, **kwargs))

    def get_peaks(
        self, patches: Sequence, frames: np.ndarray, valid: np.ndarray, threshold: float
    ) -> np.ndarray:
        from hexrd.hedm._fit_kernels import batch_spots
        from hexrd.hedm.xrdutil.utils import _PixelPatches, _pixel_ranges

        buffers = patches.buffers if isinstance(patches, _PixelPatches) else None
        if buffers is None:
            row_grids, col_grids = zip(*(p[-1] for p in patches))
            buffers = (
                np.concatenate([r.ravel() for r in row_grids]).clip(0, self.shape[0] - 1),
                np.concatenate([c.ravel() for c in col_grids]).clip(0, self.shape[1] - 1),
                np.asarray([r.shape for r in row_grids]),
                np.r_[0, np.cumsum([r.size for r in row_grids])],
            )
        values, columns, pointers, offsets = self.arrays
        rows, cols, shapes, starts = buffers

        def measure(bounds: tuple[int, int]) -> np.ndarray:
            return batch_spots(values, columns, pointers, offsets, frames, rows, cols,
                               shapes, starts, valid, threshold, *bounds)

        ranges = _pixel_ranges(starts)
        if len(ranges) == 1:
            return measure(ranges[0])
        return np.vstack(list(self.executor.map(measure, ranges)))


_native_get_peaks = SpotImageSeries.get_peaks
_Foreground = SpotImageSeries  # Older pickles refer to this class name.


class _FitCanceled(Exception):
    """Stop foreground construction and let the fit return its cancellation result."""


def _index_reporter(panel: str, total: int) -> _ImageProgress:
    """Report reader phases and completed index writes to the dashboard and analysis log."""
    detail = f'{panel} · Preparing detector pixel index'
    next_log = 0.

    def report(value: str | int) -> None:
        nonlocal detail, next_log
        if isinstance(value, str):
            detail = f'{panel} · {value}'
            activity(detail)
            logger.info('%s', detail)
        else:
            activity(detail, progress=(value, total, 'frames'))
            if value and (value == total or monotonic() >= next_log):
                logger.info('%s · Indexed %s of %s frames', panel, f'{value:,}', f'{total:,}')
                next_log = monotonic() + 30

    return report


def _build_foreground(
    view: _FitImageSeries,
    directory: Path,
    threshold: float,
    canceled: Callable[[], bool | None] | None,
    report: _ImageProgress | None = None,
) -> SpotImageSeries | None:
    if not len(view) or max(view.shape) > np.iinfo(np.int32).max:
        return None
    workers = min(12, os.cpu_count() or 1)
    middle = len(view) // 2
    read_phase = 'Reading frames'
    if view.can_index:
        if report:
            report('Opening the frame cache and reading frame boundaries')
        group = view._datasets()
        map_file = all(_can_map_chunks(group[key].file) for key in ('data', 'indices'))
        if report:
            report('Reading local chunk directories' if map_file else 'Streaming HDF5 chunks by frame')
        reader = foreground_reader(group, len(view), view.shape, threshold)
        if reader is None:
            return None
        read, lengths = reader
        pixels = int(lengths[middle])
        if not map_file:
            import psutil

            # Streaming holds decoded columns for each in-flight frame.
            read_phase = 'Streaming HDF5 frames'
            workers = min(workers, max(1, psutil.virtual_memory().available //
                                       (64 * int(lengths.max(initial=1)))))
    else:
        # Eager integer caches already contain CSR. Every 32-bit count is
        # represented exactly in the shared double-precision measurement kernel.
        pixels = int(view.shape[0]) * int(view.shape[1])

        # Build from a separate view so spawned workers receive the original
        # lazy source for fallback reads, without any cache populated here.
        source = view.frame_cache
        if type(source) is not ExperimentImages:
            source = copy(source)
        frame_at = getattr(source, 'sparse_frame', source.__getitem__)

        def eager(index: int) -> CSRFrame | None:
            frame = frame_at(index)
            if (frame.shape == tuple(view.shape) and frame.dtype == view.dtype
                    and frame.has_canonical_format and frame.nnz <= np.iinfo(np.int32).max):
                return frame.data, frame.indices, frame.indptr
            return None

        read = eager
    if report:
        report(f'Sampling frame {middle + 1:,} of {len(view):,} to size the index')
    probe = read(middle)
    if (probe is None or len(probe[0]) * 8 > pixels
            or (12 * len(probe[0]) + 4 * (int(view.shape[0]) + 1)) * len(view)
            > disk_usage(directory.parent).free // 2):
        return None
    directory.mkdir()
    offsets = [0]
    if report:
        report(f'{read_phase} and indexing detector pixels ({workers} workers)')
        report(0)
    next_report = 0.
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        files = [stack.enter_context((directory / key).open('wb'))
                 for key in ('values', 'columns', 'pointers')]
        frames = map_buffered(pool, lambda i: probe if i == middle else read(i),
                              range(len(view)), limit=2 * workers)
        for i, frame in enumerate(frames):
            if canceled and canceled():
                raise _FitCanceled
            if frame is None:
                return None
            for part, stream, dtype in zip(frame, files, (np.float64, np.int32, np.int32)):
                stream.write(np.ascontiguousarray(part, dtype=dtype).data)
            offsets.append(offsets[-1] + len(frame[0]))
            if report and (monotonic() >= next_report or i + 1 == len(view)):
                report(i + 1)
                next_report = monotonic() + 0.25
    series = SpotImageSeries(view, str(directory), np.asarray(offsets, dtype=np.int64))
    if not view.can_index:
        series.integer_dtype = view.dtype
    return series


def _exchange(adapter: FrameCacheImageSeriesAdapter, threshold: float) -> tuple[Path, str]:
    """One pending index per source file. Only unchanged sources may reuse it."""
    from appdirs import user_cache_dir
    from hashlib import sha256

    path = Path(adapter._fname).resolve()
    slot = Path(user_cache_dir('hexrd')) / 'fit-grains' / sha256(os.fsencode(path)).hexdigest()
    return slot, repr((1, *_file_identity(path.stat()), threshold))


def indexed_frames(experiment: HedmExperiment, series: _AdapterImageSeries, rows: np.ndarray,
                   threshold: float, chunk_size: int) -> Iterator[tuple[np.ndarray, ...]]:
    """Yield map pixels and publish a single-use index for the following fit."""
    settings = experiment.fit_grains
    view = _FitImageSeries.configured(series, settings.image_cache)
    adapter, cut = view.frame_cache, settings.threshold
    if (view.can_index and settings.do_fit and cut is not None and 0 <= cut < threshold
            and isinstance(adapter._fname, (str, os.PathLike))):
        with ExitStack() as stack:
            stack.callback(view.close)
            with operation(f'{series.panel} · Preparing detector pixel index'):
                report = _index_reporter(str(series.panel), len(view))
                report('Checking frame cache for the fit-grains pixel index')
                try:
                    slot, token = _exchange(adapter, cut)
                    slot.parent.mkdir(parents=True, exist_ok=True)
                    work = Path(stack.enter_context(TemporaryDirectory(dir=slot.parent)))
                    path = work / 'pixels'
                    # External/virtual datasets can change independently of the source inode.
                    local = all(not d.is_virtual and not d.external and
                                os.path.samefile(d.file.filename, adapter._fname)
                                for d in view._datasets().values())
                    compact = _build_foreground(view, path, cut, check_cancelled, report) if local else None
                except OSError as exc:
                    logger.info('%s · Using original detector frames: %s', series.panel, exc)
                    compact = None
            if compact is not None:
                stack.callback(compact.close)
                activity(f'{series.panel} · Binning indexed pixels into eta/omega maps')
                values, columns, pointers, offsets = compact.arrays
                for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
                    check_cancelled()
                    keep = np.flatnonzero(values[lo:hi] >= threshold)
                    row = np.searchsorted(pointers[i, 1:], keep, side='right')
                    yield (row * view.shape[1] + columns[lo:hi][keep], values[lo:hi][keep],
                           np.array([0, len(keep)]), rows[i:i+1])
                compact.close()
                try:
                    if _exchange(adapter, cut)[1] == token:
                        np.savez(path / 'index.npz', token=token, offsets=offsets)
                        if slot.exists():
                            slot.rename(work / 'previous')
                        path.rename(slot)
                except OSError:
                    pass  # Publishing this optional handoff never changes the maps.
                return
    yield from series.pixel_chunks(rows, max_pixels=chunk_size, threshold=threshold)


def _claim_index(view: _FitImageSeries, threshold: float, scratch: _Scratch) -> SpotImageSeries | None:
    adapter = view.frame_cache
    if not isinstance(adapter._fname, (str, os.PathLike)):
        return None
    try:
        slot, token = _exchange(adapter, threshold)
        if slot.is_dir():
            path = scratch(slot.parent) / 'pixels'
            slot.rename(path)  # Each fit owns its snapshot until all workers finish.
            with np.load(path / 'index.npz') as stored:
                offsets = stored['offsets']
                if (str(stored['token']) == token and offsets.dtype == np.int64 and offsets.shape == (len(view) + 1,)
                        and offsets[0] == 0 and np.all(offsets[1:] >= offsets[:-1])
                        and (path / 'values').stat().st_size == 8 * int(offsets[-1])
                        and (path / 'columns').stat().st_size == 4 * int(offsets[-1])
                        and (path / 'pointers').stat().st_size == 4 * len(view) * (view.shape[0] + 1)):
                    return SpotImageSeries(view, str(path), offsets)
    except (OSError, ValueError, KeyError, BadZipFile):
        pass
    return None


def _prepare_index(
    view: _FitImageSeries, threshold: float, enabled: bool, scratch: _Scratch,
    report: _ImageProgress, canceled: Callable[[], bool] | None,
) -> SpotImageSeries | None:
    if view.can_index:
        report('Checking for a saved detector index')
        cached = _claim_index(view, threshold, scratch)
        if cached is not None:
            report(len(view))
            report(f'Reused foreground index for {len(view):,} frames')
            return cached
    if enabled:
        report(0)
        path = scratch(None) / 'pixels'
        index = _build_foreground(view, path, threshold, canceled, report)
        if index is not None and view.can_index:
            # Workers that started from scan metadata can now open the complete index.
            np.savez(path / 'index.npz', offsets=index.offsets)
        return index
    return None


def _read_detector(
    filename: str, shape: tuple[int, ...], cache_mb: float, threshold: float,
    enabled: bool, channel: Connection,
) -> None:
    def report(value: str | int) -> None:
        channel.send(('progress', value))

    def scratch(parent: Path | None) -> Path:
        channel.send(('scratch', parent))
        path = channel.recv()
        if isinstance(path, OSError):
            raise path
        return path

    with channel:
        try:
            report(f'Opening detector frame cache (reader PID {os.getpid()})')
            source = FrameCacheImageSeriesAdapter(filename, style='fch5')
            if (len(source), *source.shape) != shape or source.dtype != np.float64:
                raise ValueError(f'Detector shape or dtype changed when reopening {filename}')
            with closing(_FitImageSeries(source, cache_mb)) as view:
                index = _prepare_index(view, threshold, enabled, scratch, report, None)
            channel.send(('ready', (index.path, index.offsets) if index is not None else None))
        except BaseException as exc:
            exc.add_note(traceback.format_exc())
            channel.send(('error', exc))


def _interruptible_index(
    omega: OmegaImageSeries, threshold: float, enabled: bool, scratch: _Scratch,
    report: _ImageProgress, canceled: Callable[[], bool],
) -> SpotImageSeries | None:
    """Keep native HDF5 calls in a stoppable reader. The caller owns its scratch."""
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    view = omega._adapter
    assert isinstance(view, _FitImageSeries) and view._budget is not None
    process = ctx.Process(target=_read_detector, args=(
        os.fspath(view.frame_cache._fname), (len(omega), *omega.shape), view._budget / 1024**2,
        threshold, enabled, child,
    ))
    with parent, child:
        process.start()
        child.close()
        try:
            while not canceled():
                if not parent.poll(0.1):
                    continue
                try:
                    kind, value = parent.recv()
                except EOFError:
                    process.join()
                    raise RuntimeError(f'Detector reader exited with code {process.exitcode}') from None
                if kind == 'progress':
                    report(value)
                elif kind == 'scratch':
                    try:
                        path = scratch(value)
                    except OSError as exc:
                        parent.send(exc)
                    else:
                        parent.send(path)
                elif kind == 'error':
                    raise value
                else:
                    return SpotImageSeries(omega, *value) if value is not None else None
            raise _FitCanceled
        except BaseException:
            if process.is_alive():
                process.kill()
            raise
        finally:
            process.join()
            process.close()


class StudyFrames(ExitStack):
    """Own one immutable NPZ detector index for consecutive studies in a CLI run."""

    def __init__(self) -> None:
        super().__init__()
        self.key: list[tuple] = []
        self.indices: dict[str, tuple[str, np.ndarray]] = {}

    def select(self, series: dict[str, OmegaImageSeries]) -> bool:
        key: list[tuple] = []
        for name, omega in series.items():
            view = omega._adapter
            source = view._adapter if type(view) is _FitImageSeries else None
            roi = None
            if type(source) is RoiImageSeries:
                if source._images is not None:
                    break
                roi, source = (tuple(source._roi), source.shape), source._parent
            if type(source) is not ExperimentImages or source._images is not None or source.dtype.kind not in 'iu':
                break
            try:
                identity = _file_identity(os.stat(source._filename))
            except OSError:
                break
            if identity != _file_identity(source._arrs.file_stat):
                break
            key.append((name, identity, roi))
        if len(key) != len(series):
            key.clear()
        if key != self.key:
            self.close()
            self.key = key
        return bool(key)


@contextmanager
def foreground_cache(
    series: dict[str, OmegaImageSeries],
    threshold: float,
    enabled: bool,
    canceled: Callable[[], bool] | None = None,
    *, on_build: Callable[[], None] | None = None, studies: StudyFrames | None = None,
) -> Iterator[dict[str, OmegaImageSeries] | None]:
    """Share sparse pixels with fit workers. Signal on_build once when a fresh scan starts."""
    with ExitStack() as stack:
        shared = studies if studies is not None and studies.select(series) else None
        files = stack.enter_context(ExitStack())

        def scratch(parent: Path | None) -> Path:
            return Path(files.enter_context(TemporaryDirectory(dir=parent, prefix='hexrd-fit-')))

        result = series.copy()
        for name, omega in series.items():
            activity(f'{name} · {len(omega):,} frames', progress=(0, 0, ''))
            view = getattr(omega, '_adapter', None)
            if not (threshold >= 0 and isinstance(view, _FitImageSeries)):
                continue
            eager_integer = (type(view.frame_cache) in (FrameCacheImageSeriesAdapter, ExperimentImages, RoiImageSeries)
                             and view._budget is None and view.dtype.kind in 'iu'
                             and view.dtype.itemsize <= 4)
            saved = shared.indices.get(name) if shared is not None else None
            build = enabled or (saved is None and eager_integer and _small_npz_index(view))
            if not (saved is not None or view.can_index or build and eager_integer):
                continue
            update = _index_reporter(name, len(omega))

            def report(value: str | int) -> None:
                nonlocal on_build
                if value == 0 and on_build is not None:
                    on_build()
                    on_build = None
                update(value)

            cached: SpotImageSeries | None
            try:
                if canceled and canceled():
                    raise _FitCanceled
                if saved is not None:
                    cached = SpotImageSeries(view, *saved)
                    cached.integer_dtype = view.dtype
                    detail = f'{name} · Reused detector index for {len(view):,} frames'
                    activity(detail, progress=(len(view), len(view), 'frames'))
                    logger.info('%s', detail)
                elif (canceled is not None and view.can_index
                        and type(view.frame_cache) is FrameCacheImageSeriesAdapter
                        and isinstance(view.frame_cache._fname, (str, os.PathLike))):
                    report('Starting detector reader')
                    cached = _interruptible_index(omega, threshold, build, scratch, report, canceled)
                else:
                    cached = _prepare_index(view, threshold, build, scratch, report, canceled)
            except _FitCanceled:
                yield None
                return
            except OSError as exc:
                # The raw reader remains usable if temporary storage is unavailable.
                logger.info('%s · Using original detector frames: %s', name, exc)
                cached = None
            finally:
                view.close()
            if cached is not None:
                result[name] = OmegaImageSeries(cached)
                stack.callback(cached.close)
            else:
                activity(f'{name} · Using original detector frames', progress=(0, 0, ''))
        if shared is not None and not shared.indices:
            # Eager integer indices contain every stored count. Each study applies
            # its own intensity threshold and detector geometry during measurement.
            indices = {name: (index.path, index.offsets) for name, omega in result.items()
                       if isinstance(index := omega._adapter, SpotImageSeries)}
            if len(indices) == len(series):
                shared.indices = indices
                shared.callback(indices.clear)
                shared.enter_context(files.pop_all())
        yield result
