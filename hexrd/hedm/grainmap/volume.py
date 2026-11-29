"""Assemble near-field grain maps and export the registered voxel volumes."""

from collections.abc import Sequence
from dataclasses import fields
from itertools import repeat
import logging
from pathlib import Path

import h5py
import numpy as np
from pydantic.dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class GrainMapVolume:
    """Voxel fields in layer, row, column order."""

    grain_map: np.ndarray
    confidence: np.ndarray
    Xs: np.ndarray
    Ys: np.ndarray
    Zs: np.ndarray

    def write_vtk(self, path: Path) -> None:
        """Export ASCII VTK hexahedra in the acquisition's voxel order."""
        layers, rows, cols = self.grain_map.shape
        points = self.grain_map.size
        cells = (layers - 1) * (rows - 1) * (cols - 1)
        with path.open('w') as out:
            out.write('# vtk DataFile Version 3.0\ngrainmap Data\nASCII\nDATASET UNSTRUCTURED_GRID\n')
            out.write(f'POINTS {points} double\n')
            for x, y, z in zip(self.Xs, self.Ys, self.Zs):
                np.savetxt(out, np.column_stack((x.ravel(), y.ravel(), z.ravel())), fmt='%e %e %e ')

            out.write(f'CELLS {cells} {9*cells}\n')
            bottom = np.array([0, 1, cols + 1, cols])
            offsets = np.concatenate((bottom, rows * cols + bottom))
            corners = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
            for layer in range(layers - 1):
                vertices = (layer * rows * cols + corners[:, None]) + offsets
                np.savetxt(out, vertices, fmt='8 %d %d %d %d %d %d %d %d ')
            out.write(f'CELL_TYPES {cells} \n')
            out.writelines(repeat('12 \n', cells))
            out.write(f'POINT_DATA {points} \nSCALARS grain_id int \nLOOKUP_TABLE default \n')
            np.savetxt(out, self.grain_map.ravel(), fmt='%d ')
            out.write(f'FIELD FieldData 1 \nconfidence 1 {points} float \n')
            np.savetxt(out, self.confidence.ravel(), fmt='%e ')


def assemble_grain_map(
    data_location: str | Path, data_stems: Sequence[str], shifts: Sequence[float] | np.ndarray, top_down: bool,
) -> GrainMapVolume:
    """Place successive scans into one volume, adding the specified Y shift to each."""
    if not len(data_stems):
        raise ValueError('At least one grain map is required')
    stems = reversed(data_stems) if top_down else iter(data_stems)
    for i, stem in enumerate(stems):
        path = Path(data_location) / f'{stem}_grain_map_data.npz'
        logger.info('Loading volume %s', path)
        with np.load(path) as data:
            grains = data['grain_map']
            if i == 0:
                layers, rows, cols = grains.shape
                shape = (layers * len(data_stems), rows, cols)
                volume = GrainMapVolume(*(np.empty(shape) for _ in fields(GrainMapVolume)))
            target = slice(i * layers, (i + 1) * layers)
            volume.grain_map[target] = grains
            volume.confidence[target] = data['confidence_map']
            volume.Xs[target] = data['Xs']
            volume.Ys[target] = data['Ys'] + shifts[i]
            volume.Zs[target] = data['Zs']
    return volume


def output_grain_map(
    data_location: str | Path, data_stems: Sequence[str], output_stem: str | Path,
    vol_spacing: Sequence[float], top_down: bool = True, save_type: Sequence[str] = ('npz',),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write assembled NPZ, HDF5 or VTK files and return the five voxel fields."""
    shifts: Sequence[float] | np.ndarray = vol_spacing
    if len(shifts) == 1:
        step = shifts[0]
        shifts = np.arange(0, step * len(data_stems) + 1e-12, step)
    volume = assemble_grain_map(data_location, data_stems, shifts, top_down)
    arrays = {f.name: getattr(volume, f.name) for f in fields(volume)}
    stem = f'{output_stem}_assembled'
    for fmt in save_type:
        if fmt == 'hdf5':
            with h5py.File(stem + '.h5', 'w') as out:
                for name, array in arrays.items():
                    out.create_dataset(name, data=array)
        elif fmt == 'npz':
            np.savez(stem + '.npz', **arrays)
        elif fmt == 'vtk':
            volume.write_vtk(Path(stem + '.vtk'))
        else:
            logger.error('%s is not a valid: hdf5, npz, vtk allowed.', fmt)
    return volume.grain_map, volume.confidence, volume.Xs, volume.Ys, volume.Zs
