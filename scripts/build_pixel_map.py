#!/usr/bin/env python
"""Build a monolith 3-D pixel map from a calibrated tiled detector."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from hexrd.core.distortion.pixel_map_3d import PixelMap3D
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.instrument.pixel_map import build_pixel_map_3d
from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('monolith', type=Path, help='nominal single-panel instrument')
    parser.add_argument('composite', type=Path, help='calibrated tiled instrument')
    parser.add_argument('--map', required=True, type=Path, help='output .npz map')
    parser.add_argument(
        '--instrument', required=True, type=Path, help='output .hexrd instrument'
    )
    parser.add_argument(
        '--distortions-from', type=Path, help='instrument with static tile corrections'
    )
    parser.add_argument(
        '--node-stride', type=int, help='grid spacing in pixels (default: tile corners)'
    )
    return parser


def _copy_distortions(target: HEDMInstrument, source: HEDMInstrument) -> None:
    target_names = set(target.detectors)
    source_names = set(source.detectors)
    if target_names != source_names:
        raise ValueError(
            'distortion-source panel names differ; '
            f'missing={sorted(target_names - source_names)}, '
            f'extra={sorted(source_names - target_names)}'
        )
    for name, panel in target.detectors.items():
        other = source.detectors[name]
        if panel.shape != other.shape or panel.roi != other.roi:
            raise ValueError(f'distortion-source layout differs for panel {name!r}')
        if other.distortion is None:
            raise ValueError(f'distortion-source panel {name!r} has no distortion')
        if other.distortion.requires_origin:
            raise ValueError('distortion source must contain static 2-D distortions')
        panel.distortion = copy.deepcopy(other.distortion)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    monolith_instrument = HEDMInstrument(args.monolith)
    if len(monolith_instrument.detectors) != 1:
        raise ValueError('the nominal instrument must contain exactly one detector')
    composite = HEDMInstrument(args.composite)
    if args.distortions_from is not None:
        _copy_distortions(composite, HEDMInstrument(args.distortions_from))

    monolith = next(iter(monolith_instrument.detectors.values()))
    positions, labels, merged = build_pixel_map_3d(monolith, composite)
    map_path = args.map.expanduser().absolute()
    if map_path.suffix != '.npz':
        raise ValueError('--map requires a .npz file')
    stride = args.node_stride if args.node_stride is not None else max(monolith.shape)
    error = PixelMap3D.save(
        map_path,
        positions,
        labels=labels,
        node_stride=stride,
        pixel_size=(monolith.pixel_size_row, monolith.pixel_size_col),
    )
    # Keep a named buffer or border widths when the subpanels add no gaps.
    if not np.array_equal(merged, panel_buffer_as_2d_array(monolith)):
        monolith.panel_buffer = merged
    monolith.distortion = PixelMap3D({'map_file': str(map_path)})
    monolith_instrument.write_config(args.instrument, style='hdf5', compression='gzip')

    size_mib = map_path.stat().st_size / 1024**2
    print(f'Wrote {positions.shape[0]} x {positions.shape[1]} map to {map_path}')
    print(f'Compressed resource size: {size_mib:.3g} MiB')
    print(f'Maximum interpolation error: {error:.6g} mm')
    print(f'Wrote mapped monolith instrument to {args.instrument}')


if __name__ == '__main__':
    main()
