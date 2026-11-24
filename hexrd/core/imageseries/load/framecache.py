"""Adapter class for frame caches"""

from collections import OrderedDict
import contextlib
import functools
import os
from threading import Lock

import h5py
import numpy as np
from numpy.typing import DTypeLike, NDArray
from typing import Any, overload
import yaml
from scipy.sparse import csr_array

from . import ImageSeriesAdapter, RegionType
from ..imageseriesiter import ImageSeriesIterator
from .metadata import yamlmeta
from hexrd.core.utils.hdf5 import unwrap_h5_to_dict
from hexrd.core.utils.compatibility import h5py_read_string

import multiprocessing
from concurrent.futures import ThreadPoolExecutor


class FrameCacheImageSeriesAdapter(ImageSeriesAdapter):
    """collection of images in HDF5 format"""

    format = 'frame-cache'

    def __init__(self, fname: Any, style: str = 'npz', **kwargs: Any) -> None:
        """Constructor for frame cache image series

        *fname* - filename of the yml file
        *kwargs* - keyword arguments (none required)
        """
        self._fname = fname
        # Optional group path when reading 'fch5' from an already-open file.
        self._path = kwargs.get('path')
        self._framelist: list[csr_array] = []
        self._framelist_was_loaded = False
        self._load_framelist_lock = Lock()
        # TODO extract style from filename ?
        self._style = style.lower()
        # Opt-in bounded FCH5 decoding; legacy adapters remain eager by default.
        cache_mb = kwargs.get('cache_size_mb')
        if cache_mb is not None and (not np.isfinite(cache_mb) or cache_mb < 0):
            raise ValueError('cache_size_mb must be finite and nonnegative')
        self._cache_bytes: int | None = (
            None if cache_mb is None else int(cache_mb * 1024**2)
        )
        self._frame_cache: OrderedDict[int, csr_array | np.ndarray] = OrderedDict()
        self._frame_cache_bytes: int = 0

        ncpus = multiprocessing.cpu_count()
        self._max_workers = kwargs.get('max_workers', ncpus)

        if self._style in ('yml', 'yaml', 'test'):
            self._from_yml = True
            self._load_yml()
        elif self._style == "npz":
            self._from_yml = False
            self._load_cache()
        elif self._style == "fch5":
            self._from_yml = False
            self._load_cache()
        else:
            raise TypeError(
                f"Unknown style format for loading data: {style}."
                "Known style formats: 'npz', 'fch5' 'yml', ",
                "'yaml', 'test'",
            )

    def _load_yml(self) -> None:
        with open(self._fname, "r") as f:
            d = yaml.safe_load(f)
        datad = d['data']
        self._cache = datad['file']
        self._nframes: int = datad['nframes']
        self._shape: tuple[int, ...] = tuple(datad['shape'])
        self._dtype: np.dtype = np.dtype(datad['dtype'])
        self._meta: dict[str, NDArray[Any]] = yamlmeta(d['meta'], path=self._cache)

    def _load_cache(self):
        if self._style == 'fch5':
            self._load_cache_fch5()
        else:
            self._load_cache_npz()

    def _fch5_group_cm(self) -> contextlib.AbstractContextManager:
        """Context manager yielding the h5py group holding the fch5 data.

        ``fname`` may be a filename (open the file) or an already-open
        group/file (use it directly, optionally under ``path``).
        """
        if isinstance(self._fname, h5py.Group):
            group = self._fname[self._path] if self._path else self._fname
            return contextlib.nullcontext(group)
        return h5py.File(self._fname, "r")

    def _load_cache_fch5(self):
        with self._fch5_group_cm() as file:
            if 'HEXRD_FRAMECACHE_VERSION' not in file.attrs.keys():
                raise NotImplementedError(
                    "Unsupported file. " "HEXRD_FRAMECACHE_VERSION " "is missing!"
                )
            version = file.attrs.get('HEXRD_FRAMECACHE_VERSION', 0)
            if version != 1:
                raise NotImplementedError(
                    "Framecache version is not " f"supported: {version}"
                )

            self._shape = tuple(int(x) for x in file["shape"][()])
            self._nframes = file["nframes"][()]
            self._dtype = np.dtype(h5py_read_string(file["dtype"]))
            self._meta = {}
            unwrap_h5_to_dict(file["metadata"], self._meta)

    def _load_cache_npz(self):
        with np.load(self._fname) as arrs:
            self._load_cache_npz_arrays(arrs)

    def _load_cache_npz_arrays(self, arrs: np.lib.npyio.NpzFile) -> None:
        self._nframes = int(arrs["nframes"])
        self._shape = tuple(int(x) for x in arrs["shape"])

        array_dtype: np.dtype[Any] = arrs["dtype"].dtype

        if array_dtype.type is np.str_:
            dtype_str: str = str(arrs["dtype"])
        else:
            dtype_str = arrs["dtype"].tobytes().decode()

        self._dtype = np.dtype(dtype_str)

        reserved = {
            "nframes",
            "shape",
            "dtype",
            *{f"{i}_{s}" for i in range(self._nframes) for s in ("row", "col", "data")},
        }

        self._meta = {k: arrs[k] for k in arrs.keys() if k not in reserved}

    def _load_framelist(self):
        """load into list of csr sparse matrices"""
        if self._style == 'fch5':
            self._load_framelist_fch5()
        else:
            self._load_framelist_npz()

    def _load_framelist_fch5(self):
        if isinstance(self._fname, h5py.Group):
            # Reading from an already-open group (e.g. a state file).
            with self._fch5_group_cm() as group:
                self._framelist = _read_framecache_fch5_group(
                    group,
                    int(self._nframes),
                    (int(self._shape[0]), int(self._shape[1])),
                    self._dtype,
                    int(self._max_workers),
                )
            return

        # Perform a memoized load, so that if multiple imageseries are
        # utilizing the same file, they can all share the same csr matrices
        mtime_ns, size = _stat_identity(str(self._fname))
        self._framelist = _load_framecache_fch5(
            filepath=str(self._fname),
            num_frames=int(self._nframes),
            shape=tuple(self._shape),
            dtype=self._dtype,
            max_workers=int(self._max_workers),
            mtime_ns=mtime_ns,
            size=size,
        )

    def _load_framelist_npz(self):
        if self._from_yml:
            bpath = os.path.dirname(self._fname)
            if os.path.isabs(self._cache):
                cachepath = self._cache
            else:
                cachepath = os.path.join(bpath, self._cache)
            filepath = cachepath
        else:
            filepath = self._fname

        # Perform a memoized load, so that if multiple imageseries are
        # utilizing the same file, they can all share the same csr matrices
        mtime_ns, size = _stat_identity(str(filepath))
        self._framelist = _load_framecache_npz(
            filepath=str(filepath),
            num_frames=int(self._nframes),
            shape=tuple(self._shape),
            dtype=self._dtype,
            mtime_ns=mtime_ns,
            size=size,
        )

    @property
    def metadata(self):
        """(read-only) Image sequence metadata"""
        return self._meta

    def load_metadata(self, indict):
        """(read-only) Image sequence metadata

        Currently returns none
        """
        # TODO: Remove this. Currently not used;
        # saved temporarily for np.array trigger
        metad = {}
        for k, v in list(indict.items()):
            if v == '++np.array':
                newk = k + '-array'
                metad[k] = np.array(indict.pop(newk))
                metad.pop(newk, None)
            else:
                metad[k] = v
        return metad

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, value: DTypeLike) -> None:
        self._dtype = np.dtype(value)

    @property
    def shape(self):
        return self._shape

    def _load_framelist_if_needed(self):
        if not self._framelist_was_loaded:
            # Only one thread should load the framelist.
            # Acquire the lock for loading the framelist.
            with self._load_framelist_lock:
                # It is possible that another thread already loaded
                # the framelist by the time this lock was acquired.
                # Check again.
                if not self._framelist_was_loaded:
                    self._load_framelist()
                    self._framelist_was_loaded = True

    @staticmethod
    def _entry_bytes(entry: csr_array | np.ndarray) -> int:
        if isinstance(entry, np.ndarray):
            return entry.nbytes
        return entry.data.nbytes + entry.indices.nbytes + entry.indptr.nbytes

    def _remember(self, index: int, entry: csr_array | np.ndarray) -> None:
        # Called under the cache lock; row indices and full frames share one budget.
        assert self._cache_bytes is not None
        size = self._entry_bytes(entry)
        if size > self._cache_bytes:
            return
        if index in self._frame_cache:
            self._frame_cache_bytes -= self._entry_bytes(self._frame_cache.pop(index))
        while self._frame_cache and self._frame_cache_bytes + size > self._cache_bytes:
            self._frame_cache_bytes -= self._entry_bytes(
                self._frame_cache.popitem(last=False)[1]
            )
        self._frame_cache[index] = entry
        self._frame_cache_bytes += size

    def _frame_index(self, index: int) -> int:
        index = int(index)
        if not -len(self) <= index < len(self):
            raise IndexError('frame index out of range')
        return index % len(self)

    def _decode_frame(
        self, index: int, indices: np.ndarray, data: np.ndarray
    ) -> csr_array:
        frame = csr_array(
            (data, (indices[:, 0], indices[:, 1])),
            shape=tuple(self.shape),
            dtype=self.dtype,
        )
        frame.data.flags.writeable = False
        self._remember(index, frame)
        return frame

    def get_sparse_frame(self, index: int) -> csr_array:
        """Decode one frame, retaining sparse arrays within the configured budget."""
        index = self._frame_index(index)
        if self._style != 'fch5' or self._cache_bytes is None:
            self._load_framelist_if_needed()
            return self._framelist[index]
        with self._load_framelist_lock:
            cached = self._frame_cache.get(index)
            if isinstance(cached, csr_array):
                self._frame_cache.move_to_end(index)
                return cached
            with self._fch5_group_cm() as group:
                start, stop = group['frame_ids'][2 * index : 2 * index + 2]
                indices = group['indices'][int(start) : int(stop)]
                data = group['data'][int(start) : int(stop), 0]
            return self._decode_frame(index, indices, data)

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        """Read a patch without decoding the rest of a row-ordered FCH5 frame.

        Cache only row offsets until a full frame is requested. Unordered or
        duplicate indices use complete decoding to preserve summation order.
        All HDF5 handles are scoped to the read, including after fork/spawn.
        """
        index = self._frame_index(frame_idx)
        r0, r1, _ = slice(*region[0]).indices(self.shape[0])
        c0, c1, _ = slice(*region[1]).indices(self.shape[1])
        if self._style != 'fch5' or self._cache_bytes is None:
            return self.get_sparse_frame(index)[r0:r1, c0:c1].toarray()
        if r1 <= r0 or c1 <= c0:
            return np.empty((max(0, r1 - r0), max(0, c1 - c0)), dtype=self.dtype)
        with self._load_framelist_lock:
            cached = self._frame_cache.get(index)
            if cached is not None:
                self._frame_cache.move_to_end(index)
            if isinstance(cached, csr_array):
                return cached[r0:r1, c0:c1].toarray()
            with self._fch5_group_cm() as group:
                if cached is None:
                    start, stop = group['frame_ids'][2 * index : 2 * index + 2]
                    indices = group['indices'][int(start) : int(stop)]
                    rows = indices[:, 0]
                    if (
                        indices.dtype.kind not in 'iu'
                        or np.any(rows[1:] < rows[:-1])
                        or np.any(
                            (rows[1:] == rows[:-1])
                            & (indices[1:, 1] <= indices[:-1, 1])
                        )
                        or np.any(indices < 0)
                        or np.any(indices >= self.shape)
                    ):
                        data = group['data'][int(start) : int(stop), 0]
                        frame = self._decode_frame(index, indices, data)
                        return frame[r0:r1, c0:c1].toarray()
                    cached = int(start) + np.searchsorted(
                        rows, np.arange(self.shape[0] + 1)
                    )
                    cached.flags.writeable = False
                    self._remember(index, cached)
                start, stop = int(cached[r0]), int(cached[r1])
                indices = group['indices'][start:stop]
                data = group['data'][start:stop, 0]
            keep = (indices[:, 1] >= c0) & (indices[:, 1] < c1)
            return csr_array(
                (data[keep], (indices[keep, 0] - r0, indices[keep, 1] - c0)),
                shape=(r1 - r0, c1 - c0),
                dtype=self.dtype,
            ).toarray()

    @overload
    def __getitem__(self, key: int | tuple) -> np.ndarray: ...

    @overload
    def __getitem__(self, key: slice) -> list[np.ndarray]: ...

    def __getitem__(self, key: int | tuple | slice) -> np.ndarray | list[np.ndarray]:
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        if isinstance(key, tuple):
            if len(key) == 3:
                rows, cols = key[1:]
                if isinstance(rows, np.ndarray) and isinstance(cols, np.ndarray):
                    if (
                        self._style == 'fch5'
                        and self._cache_bytes is not None
                        and rows.dtype.kind in 'iu'
                        and cols.dtype.kind in 'iu'
                    ):
                        if not rows.size:
                            return np.empty(rows.shape, dtype=self.dtype)
                        if (
                            np.any(rows < -self.shape[0])
                            or np.any(rows >= self.shape[0])
                            or np.any(cols < -self.shape[1])
                            or np.any(cols >= self.shape[1])
                        ):
                            raise IndexError('pixel index out of range')
                        rows, cols = np.where(
                            rows < 0, rows + self.shape[0], rows
                        ), np.where(cols < 0, cols + self.shape[1], cols)
                        r0, r1, c0, c1 = (
                            int(rows.min()),
                            int(rows.max()) + 1,
                            int(cols.min()),
                            int(cols.max()) + 1,
                        )
                        # Scattered indices should not allocate a large dense box.
                        if (r1 - r0) * (c1 - c0) <= 16 * rows.size:
                            patch = self.get_region(key[0], ((r0, r1), (c0, c1)))
                            return patch[rows.ravel() - r0, cols.ravel() - c0].reshape(
                                rows.shape
                            )
                    return self.get_sparse_frame(key[0])[
                        rows.ravel(), cols.ravel()
                    ].reshape(rows.shape)
                return self.get_sparse_frame(key[0])[rows, cols].toarray()
            return self.get_sparse_frame(key[0])[key[1]].toarray()
        return self.get_sparse_frame(key).toarray()

    def __iter__(self):
        return ImageSeriesIterator(self)

    # @memoize
    def __len__(self):
        return self._nframes

    def __getstate__(self) -> dict[str, Any]:
        # Remove any non-pickleable attributes
        to_remove = [
            '_load_framelist_lock',
        ]

        # Make a copy of the dict to modify
        state = self.__dict__.copy()

        # Remove them
        for attr in to_remove:
            state.pop(attr)

        state['_framelist'] = []
        state['_framelist_was_loaded'] = False
        state['_frame_cache'] = OrderedDict()
        state['_frame_cache_bytes'] = 0
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # initialize lock after un-pickling
        self._load_framelist_lock = Lock()


def _stat_identity(filename: str) -> tuple[int, int]:
    """Return ``(mtime_ns, size)`` for ``filename``, used to invalidate the
    frame-cache memoization when a file is re-saved in place.

    ``os.stat`` and the ``st_mtime_ns``/``st_size`` fields are available on
    Windows, macOS and Linux. Falls back to ``(0, 0)`` if the file cannot be
    stat'd, in which case the entry is effectively keyed by path alone (the
    prior behavior). Note: filesystems with coarse mtime resolution (e.g. FAT)
    could miss a same-size rewrite made within one timestamp tick; the size
    component mitigates but does not fully eliminate this.
    """
    try:
        info = os.stat(filename)
        return info.st_mtime_ns, info.st_size
    except OSError:
        return 0, 0


# This is memoized so that if multiple imageseries are sharing the
# same file (such as 32 subpanel Eiger), all of the imageseries can
# share the same sparse matrices. `mtime_ns` and `size` are part of the cache
# key only (so re-saving the file invalidates the entry); they are not used.
@functools.lru_cache(maxsize=2)
def _load_framecache_npz(
    filepath: str,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype,
    mtime_ns: int = 0,
    size: int = 0,
) -> list[csr_array]:

    framelist = []
    with np.load(filepath) as arrs:
        for i in range(num_frames):
            row = arrs[f"{i}_row"]
            col = arrs[f"{i}_col"]
            data = arrs[f"{i}_data"]
            frame = csr_array((data, (row, col)), shape=shape, dtype=dtype)

            # Make the data unwriteable, so we can be sure it won't be modified
            frame.data.flags.writeable = False

            framelist.append(frame)

    return framelist


# This is memoized so that if multiple imageseries are sharing the
# same file (such as 32 subpanel Eiger), all of the imageseries can
# share the same sparse matrices. `mtime_ns` and `size` are part of the cache
# key only (so re-saving the file invalidates the entry); they are not used.
@functools.lru_cache(maxsize=2)
def _load_framecache_fch5(
    filepath: str,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype,
    max_workers: int,
    mtime_ns: int = 0,
    size: int = 0,
) -> list[csr_array]:
    with h5py.File(filepath, "r") as file:
        return _read_framecache_fch5_group(file, num_frames, shape, dtype, max_workers)


def _read_framecache_fch5_group(
    file: h5py.Group,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype,
    max_workers: int,
) -> list[csr_array]:
    """Read a frame cache from an open h5py group (file root or sub-group)."""
    framelist = [None] * num_frames

    frame_id = file["frame_ids"]
    data = file["data"]
    indices = file["indices"]

    def read_list_arrays_method_thread(i: int) -> None:
        frame_data = data[frame_id[2 * i] : frame_id[2 * i + 1]]
        frame_indices = indices[frame_id[2 * i] : frame_id[2 * i + 1]]
        row = frame_indices[:, 0]
        col = frame_indices[:, 1]
        mat_data = frame_data[:, 0]
        frame = csr_array((mat_data, (row, col)), shape=shape, dtype=dtype)

        # Make the data unwriteable, so we can be sure it won't be modified
        frame.data.flags.writeable = False

        framelist[i] = frame

    with ThreadPoolExecutor(max_workers) as executor:
        # Evaluate the results via `list()`, so that if an exception is
        # raised in a thread, it will be re-raised and visible to the
        # user.
        list(executor.map(read_list_arrays_method_thread, range(num_frames)))

    return framelist
