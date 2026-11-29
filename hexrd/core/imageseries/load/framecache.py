"""Adapter class for frame caches
"""

import contextlib
import functools
import os
from threading import Lock

import h5py
import numpy as np
from numpy.typing import NDArray
from typing import Any, Never, overload
import yaml
from scipy.sparse import csr_array, sparray

from . import ImageSeriesAdapter, RegionType
from ..imageseriesiter import ImageSeriesIterator
from .metadata import yamlmeta
from hexrd.core.utils.hdf5 import unwrap_h5_to_dict
from hexrd.core.utils.compatibility import h5py_read_string

import multiprocessing
from concurrent.futures import ThreadPoolExecutor


class FrameCacheImageSeriesAdapter(ImageSeriesAdapter):
    """A sequence of sparse frames stored in an NPZ, FCH5 or YAML-described cache."""

    format = 'frame-cache'

    def __init__(self, fname: str | os.PathLike | h5py.Group, style: str = 'npz', **kwargs: Any) -> None:
        self._fname = fname
        # Optional group path when reading 'fch5' from an already-open file.
        self._path = kwargs.get('path')
        self._framelist: list[csr_array] = []
        self._framelist_was_loaded = False
        self._load_framelist_lock = Lock()
        self._style = style.lower()
        self._max_workers = kwargs.get('max_workers', multiprocessing.cpu_count())
        self._from_yml = self._style in ('yml', 'yaml', 'test')
        if self._from_yml:
            self._load_yml()
        elif self._style == 'npz':
            self._load_cache_npz()
        elif self._style == 'fch5':
            self._load_cache_fch5()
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
        self._dtype: np.dtype | None = np.dtype(datad['dtype'])
        self._meta: dict[str, NDArray[Any]] = yamlmeta(d['meta'], path=self._cache)

    def _fch5_group_cm(self) -> contextlib.AbstractContextManager:
        """Context manager yielding the h5py group holding the fch5 data.

        ``fname`` may be a filename (open the file) or an already-open
        group/file (use it directly, optionally under ``path``).
        """
        if isinstance(self._fname, h5py.Group):
            group = self._fname[self._path] if self._path else self._fname
            return contextlib.nullcontext(group)
        return h5py.File(self._fname, "r")

    def _load_cache_fch5(self) -> None:
        with self._fch5_group_cm() as file:
            if 'HEXRD_FRAMECACHE_VERSION' not in file.attrs:
                raise NotImplementedError("Unsupported file. HEXRD_FRAMECACHE_VERSION is missing!")
            version = file.attrs.get('HEXRD_FRAMECACHE_VERSION', 0)
            if version != 1:
                raise NotImplementedError(f"Framecache version is not supported: {version}")

            self._shape = file["shape"][()]
            self._nframes = file["nframes"][()]
            self._dtype = np.dtype(h5py_read_string(file["dtype"]))
            self._meta = {}
            unwrap_h5_to_dict(file["metadata"], self._meta)

    def _load_cache_npz(self) -> None:
        with np.load(self._fname) as arrs:
            self._nframes = int(arrs['nframes'])
            self._shape = tuple(int(x) for x in arrs['shape'])
            descriptor = arrs['dtype']
            self._dtype = np.dtype(str(descriptor) if descriptor.dtype.kind == 'U'
                                   else descriptor.tobytes().decode())
            reserved = {'nframes', 'shape', 'dtype'}
            reserved.update(f'{i}_{s}' for i in range(self._nframes) for s in ('row', 'col', 'data'))
            self._meta = {k: arrs[k] for k in arrs.keys() if k not in reserved}

    def _load_framelist(self) -> list[csr_array]:
        shape, dtype = tuple(self.shape), self.dtype
        path = str(self._fname)
        if self._style == 'fch5':
            workers = int(self._max_workers)
            if isinstance(self._fname, h5py.Group):
                with self._fch5_group_cm() as group:
                    return _read_framecache_fch5_group(group, len(self), shape, dtype, workers)
            return _load_framecache_fch5(path, len(self), shape, dtype, workers, *_stat_identity(path))

        if self._from_yml:
            path = os.path.join(os.path.dirname(path), self._cache)
        mtime_ns, size = _stat_identity(path)
        return _load_framecache_npz(
            filepath=str(path), num_frames=len(self), shape=shape, dtype=dtype,
            mtime_ns=mtime_ns, size=size,
        )

    def sparse_frame(self, index: int) -> csr_array:
        """Read one CSR frame, sharing the frame list between accesses."""
        if not self._framelist_was_loaded:
            with self._load_framelist_lock:
                if not self._framelist_was_loaded:
                    self._framelist = self._load_framelist()
                    self._framelist_was_loaded = True
        return self._framelist[index]

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        return self.sparse_frame(frame_idx)[slice(*region[0]), slice(*region[1])].toarray()

    @property
    def metadata(self) -> dict[str, Any]:
        return self._meta

    def load_metadata(self, indict: dict[str, Any]) -> dict[str, Any]:
        """Resolve legacy array references in cache metadata."""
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
    def dtype(self) -> np.dtype | None:
        return self._dtype

    @dtype.setter
    def dtype(self, value: np.dtype | None) -> None:
        self._dtype = value

    @property
    def shape(self) -> tuple[int, ...] | np.ndarray:
        return self._shape

    @overload
    def __getitem__(self, key: int) -> np.ndarray: ...

    @overload
    def __getitem__(self, key: slice) -> Never: ...

    @overload
    def __getitem__(self, key: Any) -> np.ndarray | sparray: ...

    def __getitem__(self, key: Any) -> np.ndarray | sparray:
        if isinstance(key, int):
            return self.sparse_frame(key).toarray()
        frame = self.sparse_frame(key[0])
        if len(key) == 3:
            rows, cols = key[1], key[2]
            return frame[rows.ravel(), cols.ravel()].reshape(rows.shape)
        if len(key) == 2:
            return frame[key[1]].toarray()
        return self._framelist[key].toarray()

    def __iter__(self) -> ImageSeriesIterator:
        return ImageSeriesIterator(self)

    def __len__(self) -> int:
        return self._nframes

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop('_load_framelist_lock', None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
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
    dtype: np.dtype | None,
    mtime_ns: int = 0,
    size: int = 0,
) -> list[csr_array]:

    with np.load(filepath) as arrs:
        return [
            _readonly_frame(arrs[f"{i}_data"], arrs[f"{i}_row"], arrs[f"{i}_col"], shape, dtype)
            for i in range(num_frames)
        ]


def _readonly_frame(
    values: np.ndarray, rows: np.ndarray, cols: np.ndarray,
    shape: tuple[int, int], dtype: np.dtype | None,
) -> csr_array:
    """Coalesce pixels in the source dtype and protect data shared by cached frames."""
    frame = csr_array((values, (rows, cols)), shape=shape, dtype=dtype)
    frame.data.flags.writeable = False
    return frame


def read_fch5_frame(
    data: h5py.Dataset, indices: h5py.Dataset, start: int, stop: int,
    shape: tuple[int, int], dtype: np.dtype | None,
) -> csr_array:
    coords = indices[start:stop]
    return _readonly_frame(data[start:stop, 0], coords[:, 0], coords[:, 1], shape, dtype)


@functools.lru_cache(maxsize=2)
def _load_framecache_fch5(
    filepath: str,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype | None,
    max_workers: int,
    mtime_ns: int = 0,
    size: int = 0,
) -> list[csr_array]:
    with h5py.File(filepath, "r") as file:
        return _read_framecache_fch5_group(
            file, num_frames, shape, dtype, max_workers
        )


def _read_framecache_fch5_group(
    file: h5py.Group,
    num_frames: int,
    shape: tuple[int, int],
    dtype: np.dtype | None,
    max_workers: int,
) -> list[csr_array]:
    """Read a frame cache from an open h5py group (file root or sub-group)."""
    bounds = file['frame_ids'][()].reshape(-1)
    data, indices = file['data'], file['indices']

    def read(i: int) -> csr_array:
        start, stop = bounds[2 * i : 2 * i + 2]
        return read_fch5_frame(data, indices, start, stop, shape, dtype)

    with ThreadPoolExecutor(max_workers) as executor:
        return list(executor.map(read, range(num_frames)))
