"""Assemble near-field grain maps and export the registered voxel volumes."""

from collections.abc import Sequence
from dataclasses import fields, replace
from itertools import repeat
import logging
from pathlib import Path

import h5py
import numpy as np
from pydantic.dataclasses import dataclass
from hexrd.hedm.grain_data import _grain_ids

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
            id_type = 'vtktypeint64' if self.grain_map.dtype == np.int64 else 'int'
            out.write(f'POINT_DATA {points} \nSCALARS grain_id {id_type} \nLOOKUP_TABLE default \n')
            np.savetxt(out, self.grain_map.ravel(), fmt='%d ')
            out.write(f'FIELD FieldData 1 \nconfidence 1 {points} float \n')
            np.savetxt(out, self.confidence.ravel(), fmt='%e ')


def assemble_grain_map(
    data_location: str | Path, data_stems: Sequence[str], shifts: Sequence[float] | np.ndarray, top_down: bool,
) -> GrainMapVolume:
    """Place successive scans into one volume, adding the specified Y shift to each."""
    if not len(data_stems):
        raise ValueError('At least one grain map is required')
    if np.shape(shifts) != (len(data_stems),) or not np.isfinite(shifts).all():
        raise ValueError('Supply one finite vertical offset per grain map')
    stems = reversed(data_stems) if top_down else iter(data_stems)
    for i, stem in enumerate(stems):
        path = Path(data_location) / f'{stem}_grain_map_data.npz'
        logger.info('Loading volume %s', path)
        with np.load(path) as data:
            grains = _grain_ids(data['grain_map'])
            if grains.ndim != 3 or not grains.size:
                raise ValueError('A grain map must have nonempty layer, row and column axes')
            if i == 0:
                layers, rows, cols = grains.shape
                shape = (layers * len(data_stems), rows, cols)
                volume = GrainMapVolume(*(np.empty(shape) for _ in fields(GrainMapVolume)))
            target = slice(i * layers, (i + 1) * layers)
            if volume.grain_map.dtype.kind == 'f' and (grains.min() < -2**31 or grains.max() >= 2**31):
                ids = np.empty(shape, dtype=np.int64)
                ids[:target.start] = volume.grain_map[:target.start]
                volume = replace(volume, grain_map=ids)
            for field, key in zip(fields(volume), ('grain_map', 'confidence_map', 'Xs', 'Ys', 'Zs'), strict=True):
                values = grains if key == 'grain_map' else data[key]
                if values.shape != (layers, rows, cols):
                    raise ValueError(f'{path}: {key} must have shape {(layers, rows, cols)}, got {values.shape}')
                getattr(volume, field.name)[target] = values
            volume.Ys[target] += shifts[i]
    return volume


def output_grain_map(
    data_location: str | Path, data_stems: Sequence[str], output_stem: str | Path,
    vol_spacing: Sequence[float], top_down: bool = True, save_type: Sequence[str] = ('npz',),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write assembled NPZ, HDF5 or VTK files and return the five voxel fields."""
    if isinstance(save_type, str):
        save_type = (save_type,)
    if unknown := set(save_type) - {'hdf5', 'npz', 'vtk'}:
        raise ValueError(f'Unknown grain map output formats: {sorted(unknown)}')
    shifts: Sequence[float] | np.ndarray = vol_spacing
    if len(shifts) == 1:
        shifts = np.arange(len(data_stems)) * shifts[0]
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
    return volume.grain_map, volume.confidence, volume.Xs, volume.Ys, volume.Zs
