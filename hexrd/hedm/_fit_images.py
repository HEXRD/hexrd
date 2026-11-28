"""Fit-only sparse sampling and bounded lazy FCH5 decoding."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import cached_property
from shutil import disk_usage
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import operator
import os
from threading import Lock
from typing import Any, Callable, Iterator, overload

import numpy as np
from scipy.sparse import csr_array

from hexrd.core.imageseries.baseclass import ImageSeries
from hexrd.core.imageseries.imageseriesabc import RegionType
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
from hexrd.core.imageseries.load._fch5 import _column_reader, compact_frame
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm.experiment import HedmExperiment, _AdapterImageSeries


class _FitImageSeries(ImageSeries):
    """Read sparse frames without materializing a registered cache's dense images.

    Lazy FCH5 frames share a byte-bounded LRU. Dataset handles are process-local
    and excluded from pickle state; borrowed groups remain caller-owned.
    Patch reads decode only the requested row span, caching row offsets.
    """

    def __init__(self, source: Any, cache_size_mb: float | None = None) -> None:
        super().__init__(source)
        self.frame_cache = getattr(source, '_adapter', source)
        self._budget = None if cache_size_mb is None else int(cache_size_mb * 1024**2)
        self._frames: OrderedDict[int | tuple, csr_array | np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop('_lock')
        state.pop('_source', None)
        state.update(_frames=OrderedDict(), _bytes=0)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = Lock()

    def _datasets(self, adapter: FrameCacheImageSeriesAdapter) -> dict[str, Any]:
        source = getattr(self, '_source', None)
        if source is None or source[0] != os.getpid():
            if source is not None:
                source[1].__exit__(None, None, None)
            manager = adapter._fch5_group_cm()
            group = manager.__enter__()
            self._source = (
                os.getpid(),
                manager,
                {name: group[name] for name in ('indices', 'data', 'frame_ids')},
            )
        return self._source[2]

    def close(self) -> None:
        with self._lock:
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
        return (
            frame.nbytes
            if isinstance(frame, np.ndarray)
            else frame.data.nbytes + frame.indices.nbytes + frame.indptr.nbytes
        )

    def _remember(self, key: int | tuple, frame: csr_array | np.ndarray) -> None:
        size = self._size(frame)
        assert self._budget is not None
        if size <= self._budget:
            while self._frames and self._bytes + size > self._budget:
                self._bytes -= self._size(self._frames.popitem(last=False)[1])
            self._frames[key] = frame
            self._bytes += size

    def _frame(self, index: int, rows: np.ndarray | None = None) -> csr_array:
        index = operator.index(index)
        if not -len(self) <= index < len(self):
            raise IndexError('frame index out of range')
        index %= len(self)
        source = self.frame_cache
        if not isinstance(source, FrameCacheImageSeriesAdapter):
            return csr_array(self._adapter[index])
        if self._budget is None:
            source._load_framelist_if_needed()
            return source._framelist[index]
        with self._lock:
            cached = self._frames.get(index)
            if isinstance(cached, csr_array):
                self._frames.move_to_end(index)
                return cached
            if rows is not None and not rows.size:
                return csr_array(tuple(self.shape), dtype=self.dtype)
            full_frame = True
            group = self._datasets(source)
            start, stop = map(int, group['frame_ids'][2 * index : 2 * index + 2])
            if rows is not None and rows.size:
                key = (index, 'rows')
                offsets = self._frames.get(key)
                if offsets is None:
                    source_rows = group['indices'][start:stop, 0]
                    if np.all(source_rows[:-1] <= source_rows[1:]) and np.all(
                        (source_rows >= 0) & (source_rows < self.shape[0])
                    ):
                        dtype = source_rows.dtype
                        if (
                            dtype.kind not in 'iu'
                            or self.shape[0] > np.iinfo(dtype).max
                        ):
                            dtype = np.dtype('int64')
                        offsets = start + np.searchsorted(
                            source_rows,
                            np.arange(self.shape[0] + 1, dtype=dtype.newbyteorder('=')),
                        )
                        self._remember(key, offsets)
                else:
                    self._frames.move_to_end(key)
                if isinstance(offsets, np.ndarray):
                    full_frame = False
                    start, stop = offsets[rows.min()], offsets[rows.max() + 1]
            indices = group['indices'][start:stop]
            frame = csr_array(
                (group['data'][start:stop, 0], (indices[:, 0], indices[:, 1])),
                shape=self.shape,
                dtype=self.dtype,
            )
            frame.data.flags.writeable = False
            if full_frame:
                self._remember(index, frame)
            return frame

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
        if not isinstance(key, tuple):
            return self._frame(key)
        cached = isinstance(self.frame_cache, FrameCacheImageSeriesAdapter)
        rows = None
        if (
            len(key) == 3
            and isinstance(key[1], np.ndarray)
            and key[1].dtype.kind in 'iu'
        ):
            rows = key[1]
            if np.any(rows < -self.shape[0]) or np.any(rows >= self.shape[0]):
                raise IndexError('pixel index out of range')
            rows = rows.astype(np.int64) % self.shape[0]
        result = sample_pixels(self._frame(key[0], rows), key[1:], flatten=cached)
        # The historical experiment view accumulates sparse values into dense zeros.
        return result + np.zeros((), dtype=self.dtype) if cached else result

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        return self._frame(index)[slice(*region[0]), slice(*region[1])].toarray()


def fit_image_series(experiment: HedmExperiment) -> dict[str, OmegaImageSeries]:
    result = {}
    cache = experiment.fit_grains.image_cache
    for name, series in experiment.image_series.items():
        source = series
        while isinstance(source, OmegaImageSeries):
            source = source._adapter
        if isinstance(source, _AdapterImageSeries):
            source = source._series
        adapter = getattr(source, '_adapter', source)
        lazy = (
            isinstance(adapter, FrameCacheImageSeriesAdapter)
            and adapter._style == 'fch5'
            and cache.mode == 'lazy'
        )
        result[name] = OmegaImageSeries(
            _FitImageSeries(source, cache.max_size_mb if lazy else None)
        )
    return result


def sample_pixels(frame: csr_array, key: tuple, *, flatten: bool = False) -> np.ndarray:
    """Read pixels; ``flatten`` retains FrameCache's flat-index convention."""
    if len(key) == 2 and all(isinstance(k, np.ndarray) for k in key):
        key = tuple(
            k.astype(np.int64, copy=False) if k.dtype.kind == 'i' else k for k in key
        )
        rows, cols = key
        if flatten or (
            rows.shape == cols.shape
            and rows.ndim == 2
            and rows.size
            and all(k.dtype.kind in 'iu' for k in key)
        ):
            result = frame[rows.ravel(), cols.ravel()]
            result = (
                result.toarray() if hasattr(result, 'toarray') else np.asarray(result)
            )
            if not flatten:
                result += np.zeros((), dtype=result.dtype)
            return result.reshape(rows.shape)
    result = frame[key]
    return result.toarray() if hasattr(result, 'toarray') else np.asarray(result)


class _Foreground(ImageSeries):
    """Temporary shared, canonical CSR data for nearest-neighbor spot summaries."""

    def __init__(self, source: Any, path: str, offsets: np.ndarray) -> None:
        super().__init__(source)
        self.path, self.offsets = path, offsets

    def __getstate__(self) -> dict[str, Any]:
        return {
            k: v for k, v in self.__dict__.items() if k not in ('_arrays', 'executor')
        }

    @cached_property
    def executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=4)

    def close(self) -> None:
        pool = self.__dict__.pop('executor', None)
        if pool is not None:
            pool.shutdown()
        for array in self.__dict__.pop('_arrays', ()):
            array._mmap.close()

    @property
    def arrays(self) -> tuple[np.ndarray, ...]:
        if not hasattr(self, '_arrays'):
            self._arrays = tuple(
                np.memmap(Path(self.path) / name, dtype=dtype, mode='r')
                for name, dtype in (
                    ('values', np.float64),
                    ('columns', np.int32),
                    ('pointers', np.int32),
                )
            )
        values, columns, pointers = self._arrays
        return values, columns, pointers.reshape(len(self), -1), self.offsets

    def get_peaks(
        self, patches: list, frames: np.ndarray, valid: np.ndarray, threshold: float
    ) -> np.ndarray:
        from hexrd.hedm._fit_kernels import batch_spots

        rows, cols = zip(*(p[-1] for p in patches))
        starts = np.r_[0, np.cumsum([r.size for r in rows])]
        args = (
            *self.arrays, frames,
            np.concatenate([r.ravel() for r in rows]).clip(0, self.shape[0] - 1),
            np.concatenate([c.ravel() for c in cols]).clip(0, self.shape[1] - 1),
            np.asarray([r.shape for r in rows]),
            starts,
            valid,
            threshold,
        )
        step = max(1, (len(patches) + 3) // 4)

        def measure(first: int) -> np.ndarray:
            return batch_spots(*args, first, min(first + step, len(patches)))

        return np.vstack(list(self.executor.map(measure, range(0, len(patches), step))))


class _FitCanceled(Exception):
    """Stop foreground construction and let the fit return its cancellation result."""


def _build_foreground(
    view: _FitImageSeries,
    directory: Path,
    threshold: float,
    canceled: Callable[[], bool | None] | None,
) -> _Foreground | None:
    group = view._datasets(view.frame_cache)
    indices, data, frames = (group[k] for k in ('indices', 'data', 'frame_ids'))
    int_limit = np.iinfo(np.int32).max
    if (
        indices.dtype.kind not in 'iu'
        or not indices.dtype.isnative
        or data.dtype != np.float64
        or len(data) != len(indices)
        or frames.dtype.kind not in 'iu'
        or frames.shape != (2 * len(view),)
        or not len(view)
        or max(view.shape) > int_limit
    ):
        return None
    bounds = frames[()].reshape(-1, 2)
    if (
        np.any(bounds[:, 1] < bounds[:, 0])
        or bounds.min() < 0
        or bounds.max() > len(data)
        or np.any(bounds[:, 1] - bounds[:, 0] > int_limit)
    ):
        return None
    data_column, pixel_column = _column_reader(data), _column_reader(indices)

    def read(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        first, last = map(int, bounds[index])
        return compact_frame(
            data_column(first, last, 0),
            pixel_column(first, last, 0),
            pixel_column(first, last, 1),
            *view.shape,
            threshold
        )

    # Only scan if a typical frame is sparse and the projected index fits on disk.
    middle = len(view) // 2
    probe = read(middle)
    if (
        probe is None
        or len(probe[0]) * 8 > bounds[middle, 1] - bounds[middle, 0]
        or sum(part.nbytes for part in probe) * len(view)
        > disk_usage(directory.parent).free // 2
    ):
        return None
    directory.mkdir()
    offsets = [0]
    with ExitStack() as stack:
        files = [
            stack.enter_context((directory / key).open('wb'))
            for key in ('values', 'columns', 'pointers')
        ]
        pool = stack.enter_context(
            ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 1))
        )
        for first in range(0, len(view), 24):
            for frame in pool.map(read, range(first, min(first + 24, len(view)))):
                if canceled and canceled():
                    raise _FitCanceled
                if frame is None:
                    return None
                for part, stream in zip(frame, files):
                    part.tofile(stream)
                offsets.append(offsets[-1] + len(frame[0]))
    if not offsets[-1]:
        return None
    return _Foreground(view, str(directory), np.asarray(offsets))


def _exchange(adapter: FrameCacheImageSeriesAdapter, threshold: float) -> tuple[Path, str]:
    """One pending index per source file. Only unchanged sources may reuse it."""
    from appdirs import user_cache_dir
    from hashlib import sha256

    path = Path(adapter._fname).resolve()
    stat = path.stat()
    slot = Path(user_cache_dir('hexrd')) / 'fit-grains' / sha256(os.fsencode(path)).hexdigest()
    return slot, repr((1, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                       stat.st_ctime_ns, threshold))


def indexed_frames(experiment: HedmExperiment, series: _AdapterImageSeries, rows: np.ndarray,
                   threshold: float, chunk_size: int) -> Iterator[tuple[np.ndarray, ...]]:
    """Yield map pixels and publish a single-use index for the following fit."""
    from hexrd.hedm._progress import check_cancelled

    settings = experiment.fit_grains
    adapter = getattr(series._series, '_adapter', None)
    cut = settings.threshold
    if (isinstance(adapter, FrameCacheImageSeriesAdapter) and adapter._style == 'fch5'
            and isinstance(adapter._fname, (str, os.PathLike)) and series.dtype == np.float64
            and cut is not None and 0 <= cut < threshold and settings.do_fit
            and settings.image_cache.mode == 'lazy' and settings.image_cache.max_size_mb):
        view = _FitImageSeries(series._series, settings.image_cache.max_size_mb)
        with ExitStack() as stack:
            stack.callback(view.close)
            try:
                slot, token = _exchange(adapter, cut)
                slot.parent.mkdir(parents=True, exist_ok=True)
                work = Path(stack.enter_context(TemporaryDirectory(dir=slot.parent)))
                path = work / 'pixels'
                # External/virtual datasets can change independently of the source inode.
                local = all(not d.is_virtual and not d.external and
                            os.path.samefile(d.file.filename, adapter._fname)
                            for d in view._datasets(adapter).values())
                compact = _build_foreground(view, path, cut, check_cancelled) if local else None
            except OSError:
                compact = None
            if compact is not None:
                stack.callback(compact.close)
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


def _claim_index(omega: OmegaImageSeries, adapter: FrameCacheImageSeriesAdapter,
                 threshold: float, stack: ExitStack) -> _Foreground | None:
    if not isinstance(adapter._fname, (str, os.PathLike)):
        return None
    try:
        slot, token = _exchange(adapter, threshold)
        if slot.is_dir():
            path = Path(stack.enter_context(TemporaryDirectory(dir=slot.parent))) / 'pixels'
            slot.rename(path)  # Each fit owns its snapshot until all workers finish.
            with np.load(path / 'index.npz') as stored:
                offsets = stored['offsets']
                if (str(stored['token']) == token and offsets.dtype == np.int64 and offsets.shape == (len(omega) + 1,)
                        and offsets[0] == 0 and np.all(offsets[1:] >= offsets[:-1])
                        and (path / 'values').stat().st_size == 8 * int(offsets[-1])
                        and (path / 'columns').stat().st_size == 4 * int(offsets[-1])
                        and (path / 'pointers').stat().st_size == 4 * len(omega) * (omega.shape[0] + 1)):
                    return _Foreground(omega, str(path), offsets)
    except (OSError, ValueError, KeyError, BadZipFile):
        pass
    return None


@contextmanager
def foreground_cache(
    series: dict[str, OmegaImageSeries],
    threshold: float,
    enabled: bool,
    canceled: Callable[[], bool] | None = None,
) -> Iterator[dict[str, OmegaImageSeries] | None]:
    """Share temporary nearest-neighbor summaries for finite canonical FCH5 frames."""
    with ExitStack() as stack:
        result = series.copy()
        directory = None
        for ordinal, (name, omega) in enumerate(series.items()):
            view = getattr(omega, '_adapter', None)
            if not (
                enabled
                and threshold >= 0
                and isinstance(view, _FitImageSeries)
                and view._budget
                and isinstance(view.frame_cache, FrameCacheImageSeriesAdapter)
                and view.frame_cache._style == 'fch5'
                and view.dtype == np.float64
            ):
                continue
            try:
                if canceled and canceled():
                    raise _FitCanceled
                cached = _claim_index(omega, view.frame_cache, threshold, stack)
                if cached is None:
                    if directory is None:
                        directory = Path(stack.enter_context(TemporaryDirectory(prefix='hexrd-fit-')))
                    cached = _build_foreground(view, directory / str(ordinal), threshold, canceled)
            except _FitCanceled:
                yield None
                return
            except OSError:
                # The raw reader remains usable if temporary storage is unavailable.
                continue
            finally:
                view.close()
            if cached is not None:
                result[name] = OmegaImageSeries(cached)
                stack.callback(cached.close)
        yield result
