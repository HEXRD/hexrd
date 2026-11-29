from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING
import importlib.resources

import numpy as np

import hexrd.core.resources.panel_buffers

if TYPE_CHECKING:
    from hexrd.core.instrument.detector import Detector


def panel_buffer_as_2d_array(panel: Detector) -> np.ndarray:
    """Return the boolean active-pixel mask for a detector."""
    buffer = panel.panel_buffer
    if buffer is None:
        return np.ones(panel.shape, dtype=bool)
    if isinstance(buffer, str):
        return panel_buffer_from_str(buffer, panel)
    if buffer.shape == (2,):
        # Physical borders are in x, y order. Pixel masks use rows, columns.
        row, col = np.round(
            [buffer[1] / panel.pixel_size_row, buffer[0] / panel.pixel_size_col]
        ).astype(int)
        height, width = panel.shape
        mask = np.zeros(panel.shape, dtype=bool)
        mask[row : height - row, col : width - col] = True
        return mask
    if buffer.ndim == 2:
        return np.asarray(buffer, dtype=bool)
    raise NotImplementedError(buffer.ndim)


def panel_buffer_from_str(name: str, panel: Detector) -> np.ndarray:
    """Select the configured panel or its ROI from a named mask."""
    buffer = _load_panel_buffer_from_file(name)
    if buffer.shape == panel.shape:
        return buffer
    roi = panel.roi
    if roi is not None:
        cropped = buffer[roi[0][0] : roi[0][1], roi[1][0] : roi[1][1]]
        if cropped.shape == panel.shape:
            return cropped
    message = f'Buffer shape {buffer.shape} does not match panel shape {panel.shape} for buffer name: {name}'
    if roi is not None:
        message += (f'. Attempted to utilize the panel ROI {roi} to extract the region needed, '
                    'but the final shape did not match')
    raise RuntimeError(message)


def valid_panel_buffer_names() -> list[str]:
    dir_path = importlib.resources.files(hexrd.core.resources.panel_buffers)
    return [
        file_.name.removesuffix(".npz")
        for file_ in dir_path.iterdir()
        if file_.name.endswith('.npz')
    ]


# Cache this so we only read from disk once
@cache
def _load_panel_buffer_from_file(name: str) -> np.ndarray:
    path = importlib.resources.files(hexrd.core.resources.panel_buffers).joinpath(
        f'{name}.npz'
    )
    if not path.is_file():
        raise NotImplementedError(f'Unknown panel buffer name: {name}')

    with path.open('rb') as stream, np.load(stream) as archive:
        buffer = archive['panel_buffer']

    # Since the output here is memoized, make sure this is never modified
    buffer.flags.writeable = False
    return buffer
