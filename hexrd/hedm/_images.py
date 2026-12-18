"""Detector image readers and cache selection for grain fitting."""
import logging
import os
from collections import OrderedDict
from collections.abc import Callable, Collection
from copy import copy
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from math import prod
from threading import Lock
from types import MethodType
from typing import Any, BinaryIO, TypeAlias, overload

import h5py
import numpy as np
from scipy.sparse import csr_array, csr_matrix, issparse

from hexrd.core import experiment, imageseries
from hexrd.core.experiment import ImageSeries as NpzImages, RoiImageSeries
from hexrd.core.experiment import _cache_frame, _dense, _frame_pixels, _npz_frame, _supports_csr
from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC, RegionType
from hexrd.core.imageseries.load.array import ArrayImageSeriesAdapter
from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter, _fch5_frame_bounds
from hexrd.core.imageseries.load.hdf5 import HDF5ImageSeriesAdapter
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.core.utils.npz import _NpzReader
from .experiment import _AdapterImageSeries, _fch5_file, _fch5_pixels

logger = logging.getLogger(__name__)
Series = ImageSeriesABC | NpzImages | RoiImageSeries
Frame: TypeAlias = csr_array | np.ndarray
FrameReader = Callable[[int, tuple], Frame]


def _read_spot(source: 'imageseries.ImageSeries | HDF5ImageSeriesAdapter | LazyImages',
               shape: tuple[int, int], prepare: Callable[[Any], Frame], index: int, pixels: tuple,
               *, cached: Callable[[int], Frame] | None = None, resident: Collection[int] = (),
               max_area: int | None = None) -> Frame:
    """Read the bounding rectangle for a spot and apply NumPy indexing within it."""
    if len(pixels) == 2 and (max_area is None or
            (index not in resident and all(type(p) is np.ndarray and p.ndim == 2 for p in pixels))):
        rows, cols = pixels
        if all(isinstance(p, slice) and p.step in (None, 1) for p in pixels):
            region = ((rows.start, rows.stop), (cols.start, cols.stop))
            return _dense(prepare(source.get_region(index, region)))
        if all(type(p) is np.ndarray and p.dtype.kind in 'iu' and p.size for p in pixels):
            r0, c0 = int(rows.min()), int(cols.min())
            r1, c1 = int(rows.max()) + 1, int(cols.max()) + 1
            if (0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]
                    and (max_area is None or (r1 - r0) * (c1 - c0) <= max_area)):
                patch = prepare(source.get_region(index, ((r0, r1), (c0, c1))))
                return _dense(patch, (rows - r0, cols - c0))
    frame = cached(index) if cached is not None else prepare(source[index])
    return _sample(frame, pixels, False)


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
    # Store offsets within a frame. Only the file position needs the full index width.
    offset_dtype = np.min_scalar_type(int((bounds[:, 1] - bounds[:, 0]).max(initial=0)))
    table_bytes = len(edges) * offset_dtype.itemsize
    use_windows = (sparse and roi is None and isinstance(source._fname, (str, os.PathLike))
                   and _supports_csr(dtype) and indices.dtype.kind in 'iu')
    # HDF5 gets half the budget. Keep at least a quarter of the remainder for spots.
    row_budget = budget * 3 // 8 if use_windows else budget // 2
    tables = min(len(source), row_budget // table_bytes)

    @lru_cache(maxsize=tables)
    def offsets(start: int, stop: int) -> np.ndarray | None:
        rows = indices[start:stop, 0]
        if rows.dtype.kind not in 'iu' or np.any(rows[1:] < rows[:-1]):
            return None
        if rows.size and (rows[0] < 0 or rows[-1] >= height):
            return None
        return np.searchsorted(rows, edges).astype(offset_dtype)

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
            lo = start + int(table[rows.min()])
            hi = start + int(table[rows.max() + 1])
            if hi - lo < stop - start:
                patch = read(lo, hi)
                # SciPy can reorder duplicate sums when sorting the whole frame.
                if isinstance(patch, np.ndarray) or patch.nnz == hi - lo:
                    return patch
        return read(start, stop)

    def sample(i: int, pixels: tuple) -> Frame:
        return _sample(prepare(frame(i, pixels), not pixels), pixels, not sparse)

    if not use_windows:
        return sample

    def crop(i: int, rows: slice, cols: slice) -> np.ndarray:
        start, stop = map(int, bounds[i])
        table = offsets(start, stop)
        if table is not None:
            pointers = table[rows.start:rows.stop + 1]
            lo, hi = start + int(pointers[0]), start + int(pointers[-1])
            columns = indices[lo:hi, 1]
            if not columns.size or (columns.min() >= 0 and columns.max() < shape[1]):
                strip = csr_array(
                    (values[lo:hi, 0], columns, pointers - pointers[0]),
                    shape=(rows.stop - rows.start, shape[1]), dtype=dtype,
                )
                strip.sum_duplicates()
                if strip.nnz == hi - lo:
                    return strip[:, cols].toarray()
        return _dense(prepare(read(start, stop), False)[rows, cols])

    available = budget // 2 - tables * table_bytes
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
                or not all(type(p) is np.ndarray and p.ndim == 2 and p.size and p.dtype.kind in 'iu'
                           for p in pixels)
                or pixels[0].shape != pixels[1].shape):
            return sample(i, pixels)
        rows, cols = (slice(int(p.min()), int(p.max()) + 1) for p in pixels)
        if not (0 <= rows.start < rows.stop <= shape[0] and 0 <= cols.start < cols.stop <= shape[1]):
            return sample(i, pixels)
        height, width = rows.stop - rows.start, cols.stop - cols.start
        area = height * width
        # Widely separated indices can enclose most of the detector.
        if area > 4 * pixels[0].size:
            return sample(i, pixels)
        local = pixels[0] - rows.start, pixels[1] - cols.start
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


def _cached_frames(load: Callable[[int], Frame], budget: int,
                   max_frames: int) -> tuple[Callable[[int], Frame], Collection[int]]:
    """Keep recently used frames within the byte and frame limits."""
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
            while free < size or len(frames) >= max_frames:
                _, (_, released) = frames.popitem(last=False)
                free += released
            frames[index] = frame, size
            free -= size
        return frame

    return (read if budget else load), frames.keys()


class LazyImages(ImageSeriesABC):
    """An image series backed by one frame reader, opened on first use."""

    _foreground: "_Foreground | _RoiForeground | None" = None

    def __init__(self, source: Any, budget: int, *, sparse: bool, roi: tuple | None,
                 reopen: Callable[[], imageseries.ImageSeries] | None, workers: int = 1) -> None:
        self.metadata, self._length = source.metadata, len(source)
        self._source, self._reopen, self._pid = source, reopen, os.getpid()
        self._reader: FrameReader | None = None
        self._roi, self._budget, self._sparse = roi, budget, sparse
        self._cache_workers = workers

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
        load: Callable[[int], Frame] = source.__getitem__
        tile_area = None
        if style:
            load = partial(_npz_frame, _npz_archive(source), shape=source.shape, dtype=self.dtype)
        elif type(source) is NpzImages:
            load = source._read_npz_frame
        elif type(source) is HDF5ImageSeriesAdapter:
            if roi is not None:
                rows, cols = roi
                load = partial(source.get_region, region=((rows.start, rows.stop), (cols.start, cols.stop)))
                roi = None  # The on-disk read already applies the crop.
            else:
                dense = not (sparse and _supports_csr(source.dtype))
                if not budget or (dense and prod(source.shape) * source.dtype.itemsize > budget):
                    return partial(_read_spot, source, source.shape, prepare)
                if not dense and source.dtype.kind in 'biu' and (chunks := source.spatial_chunks):
                    # Integer spot values are identical before and after conversion to CSR.
                    tile_area = prod(chunks)
        max_frames = len(self)
        if style or type(source) is NpzImages:
            # Each worker could otherwise retain a full copy of the NPZ panel.
            max_frames = max(1, max_frames // self._cache_workers)
        cached, resident = _cached_frames(lambda i: prepare(load(i)), budget, max_frames)
        if tile_area is not None:
            return partial(_read_spot, source, source.shape, np.asarray,
                           cached=cached, resident=resident, max_area=tile_area)
        return lambda i, pixels: _sample(cached(i), pixels, bool(style) and not sparse)

    def __getstate__(self) -> dict:
        return dict(vars(self), _reader=None, _pid=None,
                    _source=None if self._reopen else self._source)

    def __setstate__(self, state: dict) -> None:
        # Some reader snapshots store a range instead of the frame count.
        if '_indices' in state:
            state['_length'] = len(state.pop('_indices'))
        state.pop('_rows', None)  # Older snapshots could include derived FCH5 row indices.
        if 'dtype' in state and not state['dtype'].isnative:
            del state['dtype']  # Pickle may restore NumPy arrays in native byte order.
        state.setdefault('_cache_workers', 1)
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


class _SelectedFrames(LazyImages):
    """Read spots in the original detector coordinates of a frame-only selection."""

    @property
    def shape(self) -> tuple[int, int]:
        source = self._adapter
        return tuple((self[0] if source.oplist else source._imser).shape)

    @property
    def dtype(self) -> np.dtype:
        source = self._adapter
        return np.dtype((self[0] if source.oplist else source._imser).dtype)

    def _make_reader(self, source: ProcessedImageSeries) -> FrameReader:
        frames = source._imser
        adapter = frames._adapter

        def read(index: int, pixels: tuple) -> Frame:
            index = range(len(frames))[source._get_index(index)]
            if source.oplist:  # Pixel operations can be added after selecting the frames.
                return _sample(source._process_frame(index), pixels, False)
            if type(adapter) is ArrayImageSeriesAdapter:
                return np.asarray(adapter._data[index][pixels]).copy()
            if type(adapter) is HDF5ImageSeriesAdapter:
                return frames[(index, *pixels)]  # This reader already fetches spot rectangles.
            return _read_spot(frames, frames.shape, np.asarray, index, pixels)

        return read


def _npz_archive(source: NpzImages | FrameCacheImageSeriesAdapter) -> _NpzReader:
    if isinstance(source, NpzImages):
        return source._arrs
    path = (os.path.join(os.path.dirname(source._fname), source._cache)
            if source._from_yml else source._fname)
    return _NpzReader(path)


def _npz_fits_budget(source: NpzImages, budget: int) -> bool:
    """Bound retained CSR array bytes using only the open archive's directory."""
    offsets = len(source) * (int(source.shape[0]) + 1)
    if offsets * 8 > budget or not _supports_csr(source.dtype):
        return False
    # Each stored column uses at least one byte. Its ZIP size includes the NPY header.
    directory = source._arrs._zip()
    entries = sum(directory.getinfo(f'{i}_col.npy').file_size for i in range(len(source)))
    return entries * (source.dtype.itemsize + 8) + offsets * 8 <= budget


_SpotFrames: TypeAlias = list[tuple[np.ndarray, np.ndarray]]


@dataclass
class _Foreground:
    threshold: float
    shape: tuple[int, int]
    frames: _SpotFrames | Callable[[], _SpotFrames]

    def sample(self, frames: list[int], pixels: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        if callable(self.frames):  # Spawned workers reopen the shared file once.
            self.frames = self.frames()
        requested = np.ravel_multi_index(pixels, self.shape).astype(self.frames[0][0].dtype, copy=False)
        stack = []
        for i in frames:
            ids, values = self.frames[i]
            at = np.searchsorted(ids, requested)
            stack.append(np.where(ids[at] == requested, values[at], 0))
        return np.stack(stack)


@dataclass
class _RoiForeground:
    """Sample a shared detector index in panel coordinates."""
    parent: _Foreground
    shape: tuple[int, int]
    roi: tuple[slice, slice]

    @property
    def threshold(self) -> float:
        return self.parent.threshold

    def sample(self, frames: list[int], pixels: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        rows, cols = self.roi
        row, col = (p.astype(np.intp, copy=False) for p in pixels)
        return self.parent.sample(frames, (row + rows.start, col + cols.start))


def _foreground_frame(path: str, shape: tuple[int, int], dtype: np.dtype, threshold: float,
                      bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start, stop = bounds
    ids, values = _fch5_pixels(_fch5_file(path), start, stop, shape, dtype, None)
    return _foreground_pixels(ids, values, shape, dtype, threshold)


def _foreground_pixels(ids: np.ndarray, values: np.ndarray, shape: tuple[int, int],
                       dtype: np.dtype, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    # Keep nonfinite weights too. They can affect masked centroid arithmetic.
    keep = (values > threshold) | ~np.isfinite(values)
    end = prod(shape)
    positions = np.empty(np.count_nonzero(keep) + 1, dtype=np.min_scalar_type(end))
    positions[:-1], positions[-1] = ids[keep], end  # Sentinel for searches after the last pixel.
    weights = np.zeros(len(positions), dtype=dtype)
    with np.errstate(invalid='ignore'):
        weights[:-1] += values[keep]  # FCH5 accumulates into zeros of the detector dtype.
    return positions, weights


def _mapped_frames(file: str | BinaryIO, sizes: list[int], index_dtype: np.dtype,
                   dtype: np.dtype) -> _SpotFrames:
    """Read the packed index with a single mapping, even for thousands of frames."""
    data = np.memmap(file, mode='r')
    offset = 0
    frames = []
    for n in sizes:
        offset += -offset % index_dtype.alignment
        ids = np.frombuffer(data, index_dtype, n, offset)
        offset += ids.nbytes
        offset += -offset % dtype.alignment
        values = np.frombuffer(data, dtype, n, offset)
        offset += values.nbytes
        frames.append((ids, values))
    return frames


def _share_npz_spots(views: list[LazyImages], threshold: float, budget: int) -> None:
    """Keep only the pixels needed for nearest-neighbor spot summaries."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from shutil import disk_usage
    from tempfile import TemporaryDirectory, TemporaryFile, gettempdir
    from weakref import finalize

    from psutil import virtual_memory
    from hexrd.core.constants import mp_context

    reader = views[0]
    shape = int(reader._source.shape[0]), int(reader._source.shape[1])
    archive = _npz_archive(reader._source)
    archive._complete()

    def decode(index: int) -> tuple[np.ndarray, np.ndarray]:
        values, rows, cols = experiment._npz_pixels(archive, index)
        ids = np.ravel_multi_index((rows, cols), shape)
        if values.dtype != reader.dtype or not np.all(ids[1:] > ids[:-1]):
            # Sum duplicate pixels in detector precision before thresholding.
            ids, values = _frame_pixels(_cache_frame(values, rows, cols, shape, reader.dtype))
        return _foreground_pixels(ids, values, shape, reader.dtype, threshold)

    workers = min(8, reader._cache_workers)
    spawn = workers > 1 and mp_context.get_start_method() != 'fork'
    # Spawned workers must reopen the index to avoid copying it on every pickle.
    capacity = 0 if spawn else min(budget, virtual_memory().available // 2)
    frames: _SpotFrames = []
    used = 0
    spill: BinaryIO | None = None
    sizes: list[int] = []
    with ExitStack() as stack, ThreadPoolExecutor(workers) as pool:
        # Small compressed frames take less time to decode than to schedule across threads.
        decode_batch = map if workers == 1 or len(archive._buf) < len(reader) * 65536 else pool.map
        for start in range(0, len(reader), workers):
            batch = range(start, min(start + workers, len(reader)))
            for ids, values in decode_batch(decode, batch):
                charge = ids.nbytes + values.nbytes + 512
                if spill is None and used + charge <= capacity:
                    frames.append((ids, values))
                    used += charge
                    continue
                if spill is None:
                    logger.info('Using temporary storage for shared NPZ foreground')
                    if spawn:
                        directory = TemporaryDirectory()
                        spill = stack.enter_context(open(os.path.join(directory.name, 'pixels'), 'wb'))
                    else:
                        spill = stack.enter_context(TemporaryFile())
                # Project the remaining file size before using up local scratch.
                remaining = len(reader) - len(frames) - len(sizes)
                average = (spill.tell() + charge) // (len(sizes) + 1)
                if average * remaining + charge > disk_usage(gettempdir()).free:
                    raise OSError('Insufficient temporary space for NPZ foreground')
                # NumPy can copy an entire unaligned index on every searchsorted call.
                for array in (ids, values):
                    spill.write(bytes(-spill.tell() % array.dtype.alignment))
                    spill.write(array)
                sizes.append(len(ids))
        index = _Foreground(threshold, shape, frames)
        if spill is not None:
            spill.flush()  # Never publish partially written arrays.
            if spawn:
                index.frames = partial(_mapped_frames, spill.name, sizes, ids.dtype, values.dtype)
            else:
                frames.extend(_mapped_frames(spill, sizes, ids.dtype, values.dtype))
    if spawn:
        finalize(index, directory.cleanup)
    for view in views:
        view._foreground = _RoiForeground(index, view.shape, view._roi) if view._roi else index
        view._budget = (budget - used) // len(views) // reader._cache_workers
    logger.info('Sharing %d NPZ frames as foreground (%.1f MiB in memory)', len(reader), used / 1024**2)


def _share_foreground(reader: LazyImages, threshold: float, budget: int, visits: int) -> None:
    """Build once before fork, retaining the raw reader for full patches and interpolation."""
    from concurrent.futures import ProcessPoolExecutor

    from psutil import virtual_memory
    from hexrd.core.constants import mp_context

    source = reader._source
    with source._fch5_group_cm() as group:
        bounds = _fch5_frame_bounds(group, len(reader))
    # Split the available bytes between retained pixels and in-flight sparse frame decodes.
    capacity = min(budget, virtual_memory().available // 2) // 2
    largest = max(int(stop - start) for start, stop in bounds)
    workers = min(reader._cache_workers, len(bounds), capacity // max(1, largest * 64))
    # With fewer decoders the initial scan takes longer to repay.
    if workers < 2 or (workers < 4 and visits < 8 * len(bounds)):
        return
    shape = int(reader.shape[0]), int(reader.shape[1])
    read = partial(_foreground_frame, os.fspath(source._fname), shape, reader.dtype, threshold)
    frames = []
    used = 0
    logger.info('Reading %d FCH5 frames for shared spot measurements', len(bounds))
    with ProcessPoolExecutor(workers, mp_context=mp_context, initializer=_fch5_file.cache_clear) as pool:
        for first in range(0, len(bounds), workers):
            # The first batch must also fit when projected across the scan.
            limit = capacity if first else capacity * workers // len(bounds)
            for ids, values in pool.map(read, bounds[first:first + workers]):
                used += ids.nbytes + values.nbytes + 512  # Include both array headers and the frame entry.
                if used > limit:
                    logger.info('FCH5 foreground too large for sharing; keeping on-demand reads')
                    return
                frames.append((ids, values))
            if first == 0 and workers < len(bounds):
                # Estimate how many pixels a single parent must receive per batch.
                hits = sum(ids.size - 1 for ids, _ in frames)  # Exclude each search sentinel.
                if hits > prod(shape):
                    logger.info('Dense FCH5 foreground (%d pixels in %d frames); keeping on-demand reads',
                                hits, workers)
                    return
    reader._foreground = _Foreground(threshold, shape, frames)
    reader._budget = (budget - used) // reader._cache_workers
    logger.info('Sharing FCH5 foreground for %d frames (%.0f MiB)', len(frames), used / 1024**2)


def share_fit_frames(fit: dict, grains: np.ndarray, panel_budget: int, *,
                     allow_foreground: bool = True, auto_fork: bool = True) -> None:
    """Decode panels once when predicted spot measurements span the scan."""
    images = fit['imgser_dict']
    predictions = None
    threshold = fit.get('threshold')
    for panel, omega in images.items():
        reader = omega._adapter if type(omega) is OmegaImageSeries else None
        if type(reader) is not LazyImages or reader._foreground is not None:
            continue
        source = reader._source
        if type(source) not in (NpzImages, FrameCacheImageSeriesAdapter):
            continue
        fch5 = type(source) is FrameCacheImageSeriesAdapter and source._style == 'fch5'
        try:
            compact = (allow_foreground and threshold is not None and 0 <= threshold < np.inf
                       and reader.dtype.kind in 'iuf' and _supports_csr(reader.dtype))
            if fch5:
                if (not auto_fork or not compact or reader._roi or not reader._sparse
                        or len(grains) < max(8, 2 * reader._cache_workers) or len(reader) < 2
                        or not isinstance(source._fname, (str, os.PathLike))):
                    continue
            elif len(grains) == 1 and type(source) is NpzImages and _npz_fits_budget(source, panel_budget):
                continue  # One worker can retain every requested frame on demand.
            elif not compact and (not auto_fork or type(source) is not NpzImages or reader._roi
                                  or not _npz_fits_budget(source, panel_budget)):
                continue
            if predictions is None:
                scan = next(iter(images.values()))
                wedges = scan.omegawedges.wedges
                predictions = fit['instrument'].simulate_rotation_series(
                    fit['plane_data'], grains[[0, -1], 3:15], eta_ranges=fit['eta_ranges'],
                    ome_period=fit['ome_period'],
                    ome_ranges=np.radians([(w['ostart'], w['ostop']) for w in wedges]))
            first, last = (
                {omega.omega_to_frame(angle)[0] for angle in np.degrees(angles[:, 2])} - {-1}
                for angles in predictions[panel][2]
            )
            # Use new frame visits between the two orientations to estimate reuse across grains.
            visits = len(first | last) + (len(grains) - 2) * len(first ^ last) // 2
            if fch5:
                if visits >= 4 * len(reader):
                    _share_foreground(reader, threshold, panel_budget, visits)
                continue
            if 1 < len(grains) == reader._cache_workers:  # Separate NPZ workers each decode the overlap.
                visits += len(first & last)
            if compact:
                # Spot measurements also use frames on either side of the center.
                step = abs(scan.omega[0, 1] - scan.omega[0, 0])
                visits = max(visits, reader._cache_workers * min(len(first), len(last)))
                # A single grain can revisit its windows on every refinement pass.
                width = sum(fit['ome_tol']) if len(grains) == 1 else fit['ome_tol'][0]
                if visits >= len(reader) or (step and visits * width >= 2 * len(reader) * step):
                    logger.info('Reading %d NPZ frames once for %s spot measurements', len(reader), panel)
                    # A detector split into ROIs still needs just one decode per frame.
                    views = [s._adapter for s in images.values() if type(s) is OmegaImageSeries
                             and type(s._adapter) is LazyImages and s._adapter._source is source]
                    _share_npz_spots(views, threshold, panel_budget * len(views))
                continue
            if visits < len(reader):
                continue
            # Publish a fit-local panel only after every frame has decoded successfully.
            shared = _AdapterImageSeries(panel, reader._source)
            shared._images = list(reader._source.iter_frames())
            omega._adapter = shared
            logger.info('Sharing %d NPZ frames for %s before fork', len(reader), panel)
        except (OSError, MemoryError) as exc:
            logger.warning('Cannot share %s (%s), repeated on-demand reads may be slow', panel, exc)
        except Exception:
            # A probe can encounter a frame the fit never needs. Keep the on-demand reader.
            logger.debug('Using on-demand reads for %s', panel, exc_info=True)


def _sample(frame: Frame, pixels: tuple, dense: bool) -> Frame:
    """Keep the registered frame-cache adapter's paired indexing and dense output."""
    if not pixels:
        return _dense(frame) if dense else frame
    if dense and len(pixels) == 2 and all(isinstance(p, np.ndarray) for p in pixels):
        row, col = pixels
        return _dense(frame[row.ravel(), col.ravel()]).reshape(row.shape)
    return _dense(frame, pixels)


def _open_group(filename: str, path: str, budget: int) -> imageseries.ImageSeries:
    group = h5py.File(filename, 'r', rdcc_nbytes=budget // 4)[path]
    return imageseries.open(group, 'frame-cache', style='fch5')


def lazy_images(series: Series, budget: int = 0, *, workers: int = 1) -> Series:
    """Replace the pixel reader of built-in views, preserving their omega and preprocessing."""
    source: Any = series
    if isinstance(series, OmegaImageSeries):
        if type(series) is not OmegaImageSeries:
            return series
        source = lazy_images(series._adapter, budget, workers=workers)
        if source is series._adapter:
            return series
        omega = copy(series)
        omega._adapter = source
        return omega
    roi = reopen = None
    reader = LazyImages
    sparse = type(source) in (NpzImages, _AdapterImageSeries, RoiImageSeries)
    if type(source) is RoiImageSeries:
        if source._images is not None:
            return series
        roi, source = source._slices, source._parent
    if type(source) is _AdapterImageSeries:
        if source._images is not None:
            return series
        reopen, source = getattr(source, '_open', None), source._series
    while type(source) in (imageseries.ImageSeries, OmegaImageSeries):
        source = source._adapter
    if type(source) is NpzImages and source._images is not None:
        return series
    if type(source) is RoiImageSeries:
        source = lazy_images(source)
    if type(source) is ProcessedImageSeries:
        processed = copy(source)
        parent = source._imser
        while type(parent) is OmegaImageSeries:
            parent = parent._adapter
        region_adapters = (ArrayImageSeriesAdapter, FrameCacheImageSeriesAdapter,
                           HDF5ImageSeriesAdapter)
        if (not sparse and not source.oplist and type(parent) is imageseries.ImageSeries
                and type(parent._adapter) in region_adapters):
            reader = _SelectedFrames
            # Cache the sparse source frames. Dense sources can read spots directly.
            cache_sparse = (type(parent._adapter) is FrameCacheImageSeriesAdapter
                            and _supports_csr(parent.dtype))
            processed._imser = lazy_images(parent, budget if cache_sparse else 0, workers=workers)
        else:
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
    return reader(source, budget, sparse=sparse, roi=roi, reopen=reopen, workers=workers)
