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


@pytest.mark.parametrize('step', [-.5, 0.])
def test_stitching_preserves_offsets_and_wide_grain_ids(tmp_path: Path, step: float) -> None:
    field = np.ones((1, 2, 2))
    ids = np.full(field.shape, 2**53 + 1, dtype=np.int64)
    for name, labels in [('a', field.astype(int)), ('b', ids)]:
        np.savez(tmp_path / f'{name}_grain_map_data.npz', grain_map=labels, confidence_map=field,
                 Xs=field, Ys=field, Zs=field)
    arrays = nfutil.output_grain_map(tmp_path, ['a', 'b'], tmp_path / 'out', [step], False, ['vtk', 'npz'])
    assert int(arrays[0][-1, 0, 0]) == 2**53 + 1
    np.testing.assert_array_equal(arrays[3][-1], field[0] + step)
    np.savez(tmp_path / 'b_grain_map_data.npz', grain_map=ids, confidence_map=field[:, :, :1],
             Xs=field, Ys=field, Zs=field)
    with pytest.raises(ValueError, match='confidence_map must have shape'):
        nfutil.output_grain_map(tmp_path, ['a', 'b'], tmp_path / 'out', [step], False)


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


@pytest.mark.parametrize('mode,args', [('gaussian', (0, 1)), ('morphological', (0, 0))])
def test_unsigned_dark_subtraction_and_zero_dilation(tmp_path: Path, mode: str, args: tuple[int, int]) -> None:
    frame = np.array([[0, 9, 12], [10, 11, 8]], dtype=np.uint16)
    tomoutil.imgio.imwrite(tmp_path / 'nf_00000.tif', frame)
    stack = nfutil.gen_nf_cleaned_image_stack(str(tmp_path) + '/', [0], np.full_like(frame, 10),
                                              2, 3, mode, args, threshold=1, ome_dilation_iter=0)
    np.testing.assert_array_equal(stack, [frame > 11])


def test_tomography_mask_and_full_width_reconstruction() -> None:
    from skimage.transform import iradon
    frames = np.arange(8 * 10.).reshape(8, 1, 10)
    expected = iradon(frames[:, 0].T, theta=np.arange(8) * 45., circle=True)
    actual = tomoutil.tomo_reconstruct_layer(frames, 10, 0, tomo_num_imgs=8, pixel_size=1)
    np.testing.assert_array_equal(actual, np.rot90(expected, 3))
    mask = np.zeros((9, 13), dtype=bool)
    mask[2:7, 4:9] = True
    mask[4, 6] = False
    mask[-1, -1] = True
    clean = tomoutil.threshold_and_clean_tomo_layer(mask, .5, 2, 2, 0, 0, 0)
    expected_mask = mask.copy()
    expected_mask[4, 6], expected_mask[-1, -1] = True, False
    np.testing.assert_array_equal(clean, expected_mask)
    np.testing.assert_array_equal(tomoutil.crop_and_rebin_tomo_layer(clean, .5, 1, 1, 9), clean[:, 2:-2])
