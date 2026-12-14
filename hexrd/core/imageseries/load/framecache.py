"""Adapter class for frame caches
"""

import contextlib
import functools
import os
from threading import Lock

import h5py
import numpy as np
from numpy.typing import NDArray
from typing import Any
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

    def __init__(self, fname, style='npz', **kwargs):
        """Constructor for frame cache image series

        *fname* - filename of the yml file
        *kwargs* - keyword arguments (none required)
        """
        self._fname = fname
        # Optional group path when reading 'fch5' from an already-open file.
        self._path = kwargs.get('path')
        self._framelist = []
        self._framelist_was_loaded = False
        self._load_framelist_lock = Lock()
        # TODO extract style from filename ?
        self._style = style.lower()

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

            self._shape = file["shape"][()]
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
                    tuple(self._shape),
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

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        self._load_framelist_if_needed()
        csr_frame = self._framelist[frame_idx]
        r = region
        return csr_frame[r[0][0] : r[0][1], r[1][0] : r[1][1]].toarray()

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
    def dtype(self, value: np.dtype):
        self._dtype = value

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

    def __getitem__(self, key):
        self._load_framelist_if_needed()
        if not isinstance(key, int):
            # Extract only what we need from the sparse array
            # using fancy indexing before we convert it to a
            # numpy array.
            mat = self._framelist[key[0]]
            if len(key) == 3:
                # This is definitely used frequently and needs to
                # be performant.
                ind1 = key[1]
                ind2 = key[2]
                return mat[ind1.ravel(), ind2.ravel()].reshape(ind1.shape)
            elif len(key) == 2:
                # Not sure if this will actually be used.
                return mat[key[1]].toarray()

        return self._framelist[key].toarray()

    def __iter__(self):
        return ImageSeriesIterator(self)

    # @memoize
    def __len__(self):
        return self._nframes

    def __getstate__(self):
        # Remove any non-pickleable attributes
        to_remove = [
            '_load_framelist_lock',
        ]

        # Make a copy of the dict to modify
        state = self.__dict__.copy()

        # Remove them
        for attr in to_remove:
            state.pop(attr)

        return state

    def __setstate__(self, state):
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
        return _read_framecache_fch5_group(
            file, num_frames, shape, dtype, max_workers
        )


def _fch5_frame_bounds(group: h5py.Group, nframes: int) -> np.ndarray:
    """Validate all frame ranges before HDF5 can silently clip a pixel read."""
    bounds = group['frame_ids'][()]
    integral = bounds.dtype.kind in 'iu'
    if bounds.dtype.kind == 'f':
        integral = bool(np.all(np.isfinite(bounds) & (bounds == np.trunc(bounds))))
    if bounds.size != 2 * nframes or not integral:
        raise ValueError('FCH5 frame_ids must contain two integer offsets per frame')
    bounds = bounds.reshape(-1, 2)
    starts, stops = bounds.T
    indices, data = group['indices'], group['data']
    if indices.shape[1:] != (2,) or data.shape[1:] != (1,):
        raise ValueError('FCH5 requires two coordinates and one intensity per pixel')
    if np.any(starts < 0) or np.any(stops < starts) or np.any(stops > min(len(indices), len(data))):
        raise ValueError('FCH5 frame_ids point outside the stored pixels')
    return bounds.astype(np.intp, copy=False)


def _read_framecache_fch5_group(
    file: h5py.Group,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype,
    max_workers: int,
) -> list[csr_array]:
    """Read a frame cache from an open h5py group (file root or sub-group)."""
    framelist = [None] * num_frames

    bounds = _fch5_frame_bounds(file, num_frames)
    data = file["data"]
    indices = file["indices"]

    def read_list_arrays_method_thread(i: int) -> None:
        start, stop = bounds[i]
        frame_data = data[start:stop]
        frame_indices = indices[start:stop]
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
