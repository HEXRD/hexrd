from pathlib import Path

import h5py
import numpy as np
import pytest

from hexrd.hedm.grainmap import nfutil, tomoutil, vtkutil


@pytest.mark.parametrize('top_down', [True, False])
def test_grain_map_exports(tmp_path: Path, top_down: bool) -> None:
    grid = np.arange(8).reshape(2, 2, 2)
    for i, stem in enumerate(['a', 'b']):
        g = grid + i * grid.size
        np.savez(tmp_path / f'{stem}_grain_map_data.npz', grain_map=g, confidence_map=g / 16,
                 Xs=g, Ys=g.astype(np.float32), Zs=-g)
    output = tmp_path / 'out'
    arrays = nfutil.output_grain_map(tmp_path, ['a', 'b'], output, [0.25], top_down,
                                     save_type=['hdf5', 'vtk', 'npz'])
    first, second = (grid + 8, grid) if top_down else (grid, grid + 8)
    np.testing.assert_array_equal(arrays[0], np.concatenate((first, second)))
    np.testing.assert_array_equal(arrays[3], np.concatenate((first, second + 0.25)))
    with np.load(tmp_path / 'out_assembled.npz') as archive, h5py.File(tmp_path / 'out_assembled.h5') as h5:
        for array, key in zip(arrays, ['grain_map', 'confidence', 'Xs', 'Ys', 'Zs'], strict=True):
            assert array.dtype == np.float64
            np.testing.assert_array_equal(array, archive[key])
            np.testing.assert_array_equal(array, h5[key])
    vtkutil.output_grain_map_vtk(tmp_path, ['a', 'b'], 'out', 0.25, top_down)
    vtk = (tmp_path / 'out_stitch.vtk').read_bytes()
    assert vtk == (tmp_path / 'out_assembled.vtk').read_bytes()
    assert b'CELLS 3 27\n8 0 1 3 2 4 5 7 6 \n' in vtk


def test_numbered_detector_images(tmp_path: Path) -> None:
    frames = np.arange(18, dtype=np.uint16).reshape((3, 2, 3)) + 1
    for i, frame in enumerate(frames):
        tomoutil.imgio.imwrite(tmp_path / f'nf_{i:05}.tif', frame)
    folder = str(tmp_path) + '/'
    dark = nfutil.gen_nf_dark(folder, [0, 1, 2], 3, 2, 3)
    np.testing.assert_array_equal(dark, np.median(frames, axis=0))
    np.testing.assert_array_equal(tomoutil.gen_bright_field(folder, 0, 3, 2, 3), dark)
    np.testing.assert_array_equal(nfutil.gen_nf_dark(folder, [0, 1, 2], 3, 2, 3, 'min'), frames[0])
    radiographs = tomoutil.gen_attenuation_rads(folder, dark, 0, 3, 2, 3)
    np.testing.assert_array_equal(radiographs, -np.log(frames / dark))
