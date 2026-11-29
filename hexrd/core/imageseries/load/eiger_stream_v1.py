"""HDF5 recordings of EIGER detector frames."""

from pathlib import Path
from typing import Any, Iterator
import warnings

import h5py
import numpy as np
from scipy.sparse import csr_array, issparse, sparray, spmatrix

from hexrd.core.utils.hdf5 import unwrap_h5_to_dict
from ..imageseriesiter import ImageSeriesIterator
from . import ImageSeriesAdapter
from .eiger import dense, unpack_frame


class EigerStreamV1ImageSeriesAdapter(ImageSeriesAdapter):
    format = 'eiger-stream-v1'
    _first_entry = '0'

    def __init__(self, fname: str | Path | h5py.File, **kwargs: Any) -> None:
        self._h5file = fname if isinstance(fname, h5py.File) else h5py.File(fname, 'r')
        self._h5name = self._h5file.filename
        self._load_metadata()

    def close(self) -> None:
        if self._h5file is not None:
            self._h5file.close()
            self._h5file = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            warnings.warn(f'{type(self).__name__} could not close h5 file')

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        del state['_h5file']
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._h5file = h5py.File(self._h5name, 'r')
        self._load_metadata()

    def _load_metadata(self) -> None:
        self._metadata: dict = {}
        unwrap_h5_to_dict(self._h5file['metadata'], self._metadata)

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def _data_group(self) -> h5py.Group:
        return self._h5file['data']

    def _read(self, key: str) -> np.ndarray | sparray | spmatrix:
        entry: dict = {}
        unwrap_h5_to_dict(self._data_group[key], entry)
        return unpack_frame(entry)

    def _frame(self, index: int) -> np.ndarray | sparray | spmatrix:
        return self._read(str(index))

    def __getitem__(self, key: int | tuple) -> np.ndarray:
        if isinstance(key, int):
            return dense(self._frame(key))
        return dense(self._frame(key[0]))[key[1:]]

    def sparse_frame(self, index: int) -> csr_array:
        """Keep canonical detector counts sparse through fitting."""
        frame = self._frame(index)
        if issparse(frame) and frame.format == 'csr' and frame.dtype.kind in 'biu' and frame.has_canonical_format:
            result = csr_array(frame)
            result.eliminate_zeros()
            return result
        return csr_array(dense(frame))

    def __iter__(self) -> Iterator[np.ndarray]:
        return ImageSeriesIterator(self)

    def __len__(self) -> int:
        return len(self._data_group)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self._data_group[self._first_entry]['dtype'][()])

    @dtype.setter
    def dtype(self, value: np.dtype) -> None:
        self._dtype = value

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data_group[self._first_entry]['shape'][()])
