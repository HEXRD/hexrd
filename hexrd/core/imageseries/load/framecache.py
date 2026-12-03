"""Adapter class for frame caches
"""

import contextlib
import functools
import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray
import yaml
from scipy.sparse import csr_array, issparse

from . import ImageSeriesAdapter, RegionType
from ..imageseriesiter import ImageSeriesIterator
from .metadata import yamlmeta
from hexrd.core.utils.hdf5 import unwrap_h5_to_dict
from hexrd.core.utils.compatibility import h5py_read_string

Frame = csr_array | np.ndarray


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

        self._from_yml = self._style in ('yml', 'yaml', 'test')
        if self._from_yml:
            self._load_yml()
        elif self._style == 'fch5':
            self._load_cache_fch5()
        elif self._style == 'npz':
            with np.load(fname) as arrays:
                self._load_cache_npz_arrays(arrays)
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
        self._meta: dict[str, NDArray[Any]] = yamlmeta(d['meta'], path=self.cache_file)

    def _fch5_group(self, **options: Any) -> h5py.Group:
        """Open the cache file or reuse the group supplied by the caller."""
        if isinstance(self._fname, h5py.Group):
            return self._fname[self._path] if self._path else self._fname
        return h5py.File(self._fname, 'r', **options)

    def _fch5_group_cm(self) -> contextlib.AbstractContextManager:
        group = self._fch5_group()
        return contextlib.nullcontext(group) if isinstance(self._fname, h5py.Group) else group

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

    def _load_cache_npz_arrays(self, arrs: np.lib.npyio.NpzFile) -> None:
        self._nframes = int(arrs["nframes"])
        self._shape = tuple(int(x) for x in arrs["shape"])

        dtype = arrs["dtype"]
        self._dtype = np.dtype(str(dtype) if dtype.dtype.kind == 'U' else dtype.tobytes().decode())

        reserved = {
            "nframes",
            "shape",
            "dtype",
            *{f"{i}_{s}" for i in range(self._nframes) for s in ("row", "col", "data")},
        }

        self._meta = {k: arrs[k] for k in arrs.keys() if k not in reserved}

    @property
    def cache_file(self) -> str | os.PathLike | h5py.Group:
        """The pixel source, including the NPZ referenced by a legacy YAML cache."""
        if self._from_yml:
            return os.path.join(os.path.dirname(self._fname), self._cache)
        return self._fname

    def _load_framelist(self):
        options = dict(num_frames=len(self), shape=tuple(self.shape), dtype=self.dtype)
        loader = _load_framecache_npz
        if self._style == 'fch5':
            options['max_workers'] = self._max_workers
            if isinstance(self._fname, h5py.Group):
                with self._fch5_group_cm() as group:
                    self._framelist = _read_framecache_fch5_group(group, **options)
                return
            loader = _load_framecache_fch5
        path = os.fspath(self.cache_file)
        mtime_ns, size = _stat_identity(path)
        self._framelist = loader(filepath=path, **options, mtime_ns=mtime_ns, size=size)

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        return self[frame_idx, slice(*region[0]), slice(*region[1])]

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
        if self._framelist_was_loaded:
            return
        with self._load_framelist_lock:
            if not self._framelist_was_loaded:
                self._load_framelist()
                self._framelist_was_loaded = True

    def __getitem__(self, key):
        self._load_framelist_if_needed()
        if isinstance(key, (tuple, list)):
            return sample_pixels(self._framelist[key[0]], tuple(key[1:]), flat=True)
        return dense(self._framelist[key])

    def __iter__(self):
        return ImageSeriesIterator(self)

    # @memoize
    def __len__(self):
        return self._nframes

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != '_load_framelist_lock'}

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


def dense(frame: Frame) -> np.ndarray:
    return frame.toarray() if issparse(frame) else np.asarray(frame)


def sample_pixels(frame: Frame, pixels: tuple, *, flat: bool = False) -> np.ndarray:
    if flat and len(pixels) == 2 and all(isinstance(p, np.ndarray) for p in pixels):
        rows, cols = pixels
        return dense(frame[rows.ravel(), cols.ravel()]).reshape(rows.shape)
    return dense(frame[pixels])


def sparse_dtype(dtype: np.dtype) -> bool:
    """SciPy sparse arrays require native numeric values and exclude float16."""
    return dtype.isnative and dtype.kind in 'biufc' and dtype != np.float16


def as_sparse(frame: Frame) -> Frame:
    return csr_array(frame) if sparse_dtype(frame.dtype) else frame


def pixel_frame(values: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                shape: tuple[int, int], dtype: np.dtype) -> Frame:
    """Assemble a sparse cache frame, preserving its stored pixel dtype."""
    dtype = np.dtype(dtype)
    if rows.size and (rows.min() < 0 or rows.max() >= shape[0]
                      or cols.min() < 0 or cols.max() >= shape[1]):
        raise ValueError('frame-cache pixel index is out of bounds')
    if sparse_dtype(dtype):
        if rows.dtype.kind in 'iu' and cols.dtype.kind in 'iu':
            ids = rows.astype(np.int64) * shape[1] + cols.astype(np.int64, copy=False)
            if np.all(ids[1:] > ids[:-1]):
                # Canonical caches can skip the COO sort and duplicate reduction.
                offsets = np.searchsorted(rows, np.arange(shape[0] + 1))
                return csr_array((values, cols, offsets), shape=shape, dtype=dtype)
        return csr_array((values, (rows, cols)), shape=shape, dtype=dtype)
    frame = np.zeros(shape, dtype=dtype)
    np.add.at(frame, (rows, cols), values)
    return frame


def npz_frame(archive: Any, index: int, shape: tuple, dtype: np.dtype) -> Frame:
    return pixel_frame(archive[f'{index}_data'], archive[f'{index}_row'],
                       archive[f'{index}_col'], shape, dtype)


def fch5_reader(group: h5py.Group, shape: tuple, dtype: np.dtype, row_cache_bytes: int = 0) -> Callable:
    """Read a frame or the rows of a spot, preserving full-frame duplicate sums."""
    indices, values = group['indices'], group['data']
    bounds = group['frame_ids'][()].reshape(-1, 2)
    height = int(shape[0])
    edges = np.arange(height + 1, dtype=np.min_scalar_type(height))

    @functools.lru_cache(maxsize=row_cache_bytes // ((height + 1) * np.dtype(np.intp).itemsize))
    def offsets(start: int, stop: int) -> np.ndarray | None:
        rows = indices[start:stop, 0]
        if rows.dtype.kind not in 'iu' or np.any(rows[1:] < rows[:-1]):
            return None
        if rows.size and (rows[0] < 0 or rows[-1] >= height):
            return None
        return start + np.searchsorted(rows, edges)

    def read(start: int, stop: int) -> csr_array | np.ndarray:
        row, col = indices[start:stop].T
        return pixel_frame(values[start:stop, 0], row, col, shape, dtype)

    def frame(index: int, rows: np.ndarray | None = None) -> csr_array | np.ndarray:
        # Cache writers may store uint64 bounds. Add signed row offsets as integers.
        start, stop = map(int, bounds[index])
        if rows is not None:
            if not rows.size:
                return read(start, start)
            table = offsets(start, stop)
            if table is not None:
                lo, hi = table[rows.min()], table[rows.max() + 1]
                if hi - lo < stop - start:
                    patch = read(lo, hi)
                    # SciPy can reorder duplicate sums when it sorts a whole frame.
                    if not issparse(patch) or patch.nnz == hi - lo:
                        return patch
        return read(start, stop)

    return frame


def _readonly(frame: Frame) -> Frame:
    (frame.data if issparse(frame) else frame).flags.writeable = False
    return frame


# Subpanels share decoded frames. The file size and mtime invalidate each cache
# when a detector file is rewritten.
@functools.lru_cache(maxsize=2)
def _load_framecache_npz(
    filepath: str, num_frames: int, shape: tuple[int, int], dtype: np.dtype,
    mtime_ns: int = 0, size: int = 0,
) -> list[Frame]:
    with np.load(filepath) as arrs:
        return [_readonly(npz_frame(arrs, i, shape, dtype)) for i in range(num_frames)]


@functools.lru_cache(maxsize=2)
def _load_framecache_fch5(
    filepath: str, num_frames: int, shape: tuple[int, int], dtype: np.dtype,
    max_workers: int, mtime_ns: int = 0, size: int = 0,
) -> list[Frame]:
    with h5py.File(filepath, "r") as file:
        return _read_framecache_fch5_group(
            file, num_frames, shape, dtype, max_workers
        )


def _read_framecache_fch5_group(
    file: h5py.Group,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype,
    max_workers: int,
) -> list[Frame]:
    """Read a frame cache from an open h5py group (file root or sub-group)."""
    read = fch5_reader(file, shape, dtype)
    with ThreadPoolExecutor(max_workers) as executor:
        return [_readonly(frame) for frame in executor.map(read, range(num_frames))]
