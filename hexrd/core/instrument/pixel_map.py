"""Utilities for constructing detector-local 3-D pixel maps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array

from .planar_detector import PlanarDetector

if TYPE_CHECKING:
    from .hedm_instrument import HEDMInstrument

import numpy as np


def build_pixel_map_3d(
    monolith: PlanarDetector,
    composite: HEDMInstrument | Mapping[str, PlanarDetector],
    *,
    dtype: type = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local XYZ pixel centers (mm), tile labels and a merged buffer.

    Planar tile ROIs must cover the monolith exactly. Positions include
    each tile's pose and static 2D distortion. Assign the returned boolean
    buffer to the monolith separately.
    """
    if monolith.detector_type != 'planar':
        raise TypeError('the monolith must be a planar detector')
    if monolith.distortion is not None:
        raise ValueError('the nominal monolith must not already have a distortion')
    if np.dtype(dtype) not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('positions require float32 or float64 storage')
    panels = getattr(composite, 'detectors', composite)
    if not isinstance(panels, Mapping) or not panels:
        raise TypeError('composite must provide a non-empty detector mapping')

    positions = np.empty((*monolith.shape, 3), dtype=dtype)
    labels = np.full(monolith.shape, -1, dtype=np.int32)
    panel_buffer = panel_buffer_as_2d_array(monolith).copy()

    for label, name in enumerate(sorted(panels)):
        panel = panels[name]
        if panel.detector_type != 'planar':
            raise TypeError(f'panel {name!r} is not planar')
        if panel.roi is None:
            raise ValueError(f'panel {name!r} has no monolith ROI')
        if not np.allclose(
            (panel.pixel_size_row, panel.pixel_size_col),
            (monolith.pixel_size_row, monolith.pixel_size_col),
        ):
            raise ValueError(f'panel {name!r} pixel size differs from the monolith')
        for bounds, size in zip(panel.roi, monolith.shape):
            if bounds[0] < 0 or bounds[1] > size or bounds[0] >= bounds[1]:
                raise ValueError(f'panel {name!r} ROI lies outside the monolith')
        region = slice(*panel.roi[0]), slice(*panel.roi[1])
        target_shape = labels[region].shape
        if target_shape != panel.shape:
            raise ValueError(
                f'panel {name!r} ROI shape {target_shape} does not match '
                f'panel shape {panel.shape}'
            )
        if np.any(labels[region] >= 0):
            raise ValueError(f'panel {name!r} ROI overlaps another panel')

        y, x = panel.pixel_coords
        raw_xy = np.column_stack((x.ravel(), y.ravel()))
        panel_buffer[region] &= panel_buffer_as_2d_array(panel)
        if panel.distortion is not None and panel.distortion.requires_origin:
            raise ValueError(f'panel {name!r} already has an origin-aware distortion')
        ideal_xy = panel.apply_distortion(raw_xy)

        panel_local = np.column_stack((ideal_xy, np.zeros(len(ideal_xy), dtype=float)))
        lab = panel_local @ panel.rmat.T + panel.tvec
        monolith_local = (lab - monolith.tvec) @ monolith.rmat
        positions[region] = monolith_local.reshape(*panel.shape, 3)
        labels[region] = label

    missing = np.count_nonzero(labels < 0)
    if missing:
        raise ValueError(f'composite ROIs leave {missing} monolith pixels uncovered')

    return positions, labels, panel_buffer
