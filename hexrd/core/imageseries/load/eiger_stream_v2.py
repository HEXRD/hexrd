"""Channel selection for EIGER Stream2 HDF5 recordings."""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.sparse import sparray, spmatrix

from .eiger import dense
from .eiger_stream_v1 import EigerStreamV1ImageSeriesAdapter


class EigerStreamV2ImageSeriesAdapter(EigerStreamV1ImageSeriesAdapter):
    format = 'eiger-stream-v2'
    _first_entry = '0/threshold_1'
    _options = ('threshold_setting', 'multiplier')
    _channels = ('threshold_1', 'threshold_2', 'man_diff')

    def __init__(
        self, fname: str | Path | h5py.File, threshold_setting: str = 'threshold_1',
        multiplier: float = 1, **kwargs: Any,
    ) -> None:
        super().__init__(fname, **kwargs)
        self.threshold_setting = threshold_setting
        self.multiplier = multiplier

    def __getstate__(self) -> dict:
        # Preserve the archive fields understood by earlier Stream2 readers.
        state = super().__getstate__()
        state['_EigerStreamV2ImageSeriesAdapter__h5name'] = state.pop('_h5name')
        state['_EigerStreamV2ImageSeriesAdapter__data_group_path'] = '/data'
        return state

    def __setstate__(self, state: dict) -> None:
        if '_h5name' not in state:
            state['_h5name'] = state.pop('_EigerStreamV2ImageSeriesAdapter__h5name')
        state.pop('_EigerStreamV2ImageSeriesAdapter__data_group_path', None)
        state.pop('_EigerStreamV2ImageSeriesAdapter__meta', None)
        super().__setstate__(state)

    @property
    def threshold_setting(self) -> str:
        """Select a threshold channel or threshold_1 minus multiplier times threshold_2."""
        return self._threshold_setting

    @threshold_setting.setter
    def threshold_setting(self, value: str) -> None:
        if value not in self._channels:
            raise NotImplementedError(
                f'"{value}" is not one of the possible values for the threshold_setting. '
                f'Possible values are: {", ".join(self._channels)}'
            )
        self._threshold_setting = value

    @property
    def multiplier(self) -> float:
        return self._multiplier

    @multiplier.setter
    def multiplier(self, value: float) -> None:
        self._multiplier = float(value)

    def _frame_dtype(self) -> np.dtype:
        return np.dtype('float64') if self.threshold_setting == 'man_diff' else super()._frame_dtype()

    def _frame(self, index: int) -> np.ndarray | sparray | spmatrix:
        if self.threshold_setting == 'man_diff':
            first = dense(self._read(f'{index}/threshold_1'))
            second = dense(self._read(f'{index}/threshold_2'))
            return first - self.multiplier * second
        return self._read(f'{index}/{self.threshold_setting}')

    def set_option(self, key: str, value: Any) -> None:
        if key not in self._options:
            raise NotImplementedError(f'"{key}" not in possible options: {", ".join(self._options)}')
        setattr(self, key, value)

    def option_values(self) -> dict:
        return {key: getattr(self, key) for key in self._options}
