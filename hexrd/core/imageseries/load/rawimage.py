"""Adapter class for raw image reader"""

import os
from functools import cached_property

import numpy as np
import yaml

from . import ImageSeriesAdapter
from .metadata import yamlmeta
from ..imageseriesiter import ImageSeriesIterator


class RawImageSeriesAdapter(ImageSeriesAdapter):
    """Image Data in Custom Format

    Parameters
    ----------
    fname: string or Path
       name of input YAML file describing the format
    """

    format = 'raw-image'

    def __init__(self, fname, **kwargs):
        with open(fname, "r") as f:
            y = yaml.safe_load(f)

        self.fname = y['filename']
        self.dtype = self._get_dtype(y['scalar'])
        self._shape = tuple((int(si) for si in y['shape'].split()))
        self._frame_size = self._shape[0] * self._shape[1]
        self._frame_bytes = self._frame_size * self.dtype.itemsize
        self.skipbytes = y['skip']
        self._len = self._get_length()
        self._meta = yamlmeta(y.get('meta', {}), path=fname)
        self.kwargs = kwargs

    def _get_dtype(self, scalar):
        numtype = scalar['type']
        bytes_ = scalar['bytes']
        signed = scalar['signed']
        if scalar['endian'] == "little":
            little = True
        elif scalar['endian'] == "big":
            little = False
        else:
            raise ValueError('endian must be "big" for "little"')

        return np.dtype(self.typechars(numtype, bytes_, signed, little))

    def _get_length(self):
        """Read file and determine length"""
        nbytes = os.path.getsize(self.fname)
        nframes, remainder = divmod(nbytes - self.skipbytes, self._frame_bytes)
        if self.skipbytes < 0 or nframes < 0 or remainder:
            msg = (
                f"Total number of bytes ({nbytes}) does not work with "
                f"skipbytes ({self.skipbytes}) and "
                f"_frame_size ({self._frame_size}). Check the skipbytes value."
            )
            raise ValueError(msg)

        return nframes

    @staticmethod
    def typechars(numtype, bytes_=4, signed=False, little=True):
        """Return byte-type for data type and endianness

        Parameters
        ----------
        numtype:  str {"i", "f", "d", "b"}
            scalar type for int, float, double or bool
        bytes: int
            number of bytes: 1,2,4, or 8 (for ints only)
        signed: bool
            True for signed ints, False for unsigned
        little: bool
            True for little endian
        """
        intbytes = {
            1: "b",
            2: "h",
            4: "i",
            8: "l",
        }

        typechar = {
            "f": "f",
            "d": "d",
            "b": "?",
        }

        if numtype == "i":
            char = intbytes[bytes_]
            if not signed:
                char = char.upper()
        else:
            char = typechar[numtype]

        return "<" + char if little else ">" + char

    def __len__(self):
        return self._len

    def __iter__(self):
        return ImageSeriesIterator(self)

    @cached_property
    def _data(self) -> np.memmap:
        return np.memmap(self.fname, mode='r')

    def __getstate__(self) -> dict:
        return {k: v for k, v in vars(self).items() if k != '_data'}

    def __getitem__(self, key: int | tuple) -> np.ndarray | np.generic:
        index, pixels = (key[0], tuple(key[1:])) if isinstance(key, (tuple, list)) else (key, ())
        offset = self.skipbytes + range(len(self))[index] * self._frame_bytes
        frame = np.ndarray(self.shape, self.dtype, buffer=self._data, offset=offset)
        return frame[pixels].copy()

    @property
    def shape(self):
        """shape of individual image frame"""
        return self._shape

    @property
    def metadata(self):
        """imageseries metadata"""
        return self._meta
