"""Class for processing individual frames"""

from collections.abc import Callable, Iterator, Sequence
from typing import Any
import copy

import numpy as np
from numpy.typing import ArrayLike
import scipy

from .baseclass import ImageSeries
from .imageseriesabc import RegionType


class ProcessedImageSeries(ImageSeries):
    """imageseries based on existing one with image processing options

    Parameters
    ----------
    imser: ImageSeries
       an existing imageseries
    oplist: list
       list of processing operations; each option is a (key, data) pair,
       with key specifying the operation to perform using specified data
    frame_list: list of ints or None, default = None
       specify subset of frames by list; if None, then all frames are used
    """

    FLIP = 'flip'
    DARK = 'dark'
    RECT = 'rectangle'
    ADD = 'add'
    GAUSS_LAPLACE = 'gauss_laplace'
    ADD_ROW = 'add-row'
    ADD_COL = 'add-column'

    def __init__(self, imser: ImageSeries, oplist: list[Any], **kwargs: Any) -> None:
        self._imser = imser
        self._meta = copy.deepcopy(imser.metadata)
        self._oplist = oplist
        self._frames = kwargs.pop('frame_list', None)
        if self._frames is not None:
            self._update_omega()
        self._opdict: dict[str, Callable[[np.ndarray, Any], np.ndarray]] = {}

        self.addop(self.DARK, self._subtract_dark)
        self.addop(self.FLIP, self._flip)
        self.addop(self.RECT, self._rectangle)
        self.addop(self.ADD, self._add)
        self.addop(self.GAUSS_LAPLACE, self._gauss_laplace)
        self.addop(self.ADD_ROW, self._add_row)
        self.addop(self.ADD_COL, self._add_col)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            return self._process_frame(self._get_index(int(key)))
        index = self._get_index(key[0])
        return self._process_frame((index, *key[1:]) if len(key) > 1 else index)

    def _get_index(self, key: int) -> int:
        return self._frames[key] if self._frames is not None else key

    def __len__(self) -> int:
        return len(self._imser if self._frames is None else self._frames)

    def __iter__(self) -> Iterator[np.ndarray]:
        return (self[i] for i in range(len(self)))

    def _process_frame(self, key: int | tuple) -> Any:
        index, region = (key, ()) if isinstance(key, (int, np.integer)) else (key[0], key[1:])
        operations = self.oplist
        if operations and operations[0][0] == self.RECT:
            img = self._rectangle_optimized(index, operations[0][1])
            operations = operations[1:]
        else:
            img = self._imser[index]
        for name, arg in operations:
            img = self._opdict[name](img, arg)
        # Corrections such as dark subtraction require the whole frame.
        return img[region] if region else img

    def _subtract_dark(self, img: np.ndarray, dark: ArrayLike) -> np.ndarray:
        # Clamp the difference in place to avoid copying the corrected frame.
        ret = img - dark
        ret[ret < 0] = 0
        return ret

    def _rectangle_optimized(self, img_key: int, r: RegionType) -> np.ndarray:
        return self._imser.get_region(img_key, r)

    def _rectangle(self, img: np.ndarray, r: RegionType) -> np.ndarray:
        return img[r[0][0] : r[0][1], r[1][0] : r[1][1]]

    def _flip(self, img: np.ndarray, flip: str) -> np.ndarray:
        if flip in ('y', 'v'):  # about y-axis (vertical)
            return img[:, ::-1]
        if flip in ('x', 'h'):  # about x-axis (horizontal)
            return img[::-1, :]
        if flip in ('vh', 'hv', 'r180'):
            return img[::-1, ::-1]
        if flip in ('t', 'T'):
            return img.T
        if flip in ('ccw90', 'r90'):
            return img.T[::-1, :]
        if flip in ('cw90', 'r270'):
            return img.T[:, ::-1]
        return img

    def _add(self, img: np.ndarray, addend: ArrayLike) -> np.ndarray:
        # To avoid overflow/underflow, always convert to float
        if not np.issubdtype(img.dtype, np.floating):
            img = img.astype(np.float32)
        return img + addend

    def _gauss_laplace(
        self, img: np.ndarray, sigma: float | Sequence[float] | np.ndarray
    ) -> np.ndarray:
        return scipy.ndimage.gaussian_laplace(img, sigma)

    def _add_row(self, img: np.ndarray, index: int | slice | Sequence[int] | np.ndarray) -> np.ndarray:
        """Insert a zero row at the given row index."""
        return np.insert(img, index, 0, axis=0)

    def _add_col(self, img: np.ndarray, index: int | slice | Sequence[int] | np.ndarray) -> np.ndarray:
        """Insert a zero column at the given column index."""
        return np.insert(img, index, 0, axis=1)

    def _update_omega(self) -> None:
        """Update omega if there is a framelist"""
        if "omega" in self.metadata:
            omega = self.metadata["omega"]
            self.metadata["omega"] = omega[self._frames]

    @property
    def dtype(self) -> np.dtype:
        return self[0].dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self[0].shape

    @property
    def metadata(self) -> dict[str, Any]:
        """A mutable copy of the original image series metadata."""
        return self._meta

    def addop(self, key: str, func: Callable[[np.ndarray, Any], np.ndarray]) -> None:
        """Register a function that takes a frame and this operation's argument."""
        self._opdict[key] = func

    @property
    def oplist(self) -> list[Any]:
        """list of operations to apply"""
        return self._oplist

    def set_option(self, key: str, value: Any) -> None:
        self._imser.set_option(key, value)

    def option_values(self) -> dict[str, Any]:
        return self._imser.option_values()
