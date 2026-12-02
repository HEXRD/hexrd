from pathlib import Path

import h5py
import numpy as np
import pytest

from hexrd.core.instrument import HEDMInstrument, PlanarDetector
from hexrd.core.instrument.hedm_instrument import (
    _generate_ring_params,
    _run_histograms,
)
from hexrd.hedm.spots import _spot_statistics


def test_run_histograms_does_not_overflow_uint16_weights():
    ptth = np.full((1, 2), 0.1)
    peta = np.zeros_like(ptth)
    eta_edges = np.array([-0.5, 0.5])
    tth_ranges = [(0.05, 0.15)]
    panel_buffer = np.ones(ptth.shape, dtype=bool)
    ring_params = [
        _generate_ring_params(tth_ranges[0], ptth, peta, eta_edges, 1.0, panel_buffer)
    ]

    images = [np.full((1, 2), 40_000, dtype=np.uint16)]
    ring_maps = np.full((1, 1, 1), np.nan)
    _run_histograms((0, 1), images, tth_ranges, ring_maps, ring_params, None)

    assert ring_maps[0, 0, 0] == 80_000


def test_hdf5_instrument_round_trip(tmp_path: Path) -> None:
    instrument = HEDMInstrument()
    instrument.detectors.clear()
    instrument.detectors['panel'] = PlanarDetector(
        rows=2, cols=3, saturation_level=65535
    )
    buffer = np.array([[True, False, True], [False, True, True]])
    instrument.detectors['panel'].panel_buffer = buffer
    instrument.beam_dict['secondary'] = dict(instrument.active_beam, energy=80)
    instrument.active_beam_name = 'secondary'
    path = tmp_path / 'instrument.h5'
    instrument.write_config(
        str(path), style='hdf5', compression='gzip', fletcher32=True
    )
    with h5py.File(path, 'r+') as stream:
        assert stream['instrument/detectors/panel/buffer'].compression == 'gzip'
        # Loading must only read the instrument, not unrelated archive contents.
        stream['unrelated'] = h5py.ExternalLink('missing.h5', '/data')
        assert HEDMInstrument(stream['instrument']).beam_energy == 80
        restored = HEDMInstrument(stream)
        assert restored.active_beam_name == 'secondary'
        np.testing.assert_array_equal(restored.detectors['panel'].panel_buffer, buffer)
        primary = next(iter(instrument.beam_dict))
        assert (
            HEDMInstrument(stream, active_beam_name=primary).active_beam_name == primary
        )

    # A renamed single beam must not acquire an extra default beam on reload.
    del instrument.beam_dict[primary]
    instrument.write_config(str(path), style='hdf5')
    with h5py.File(path) as stream:
        single = HEDMInstrument(stream)
    assert single.beam_names == ['secondary']
    assert single.beam_energy == 80


@pytest.mark.parametrize('shape', [(7, 9), (4, 7, 9)])
@pytest.mark.parametrize('dtype', ['uint16', 'int32', 'float32', 'float64'])
def test_spot_statistics_match_regionprops(shape: tuple, dtype: str) -> None:
    from scipy import ndimage
    from skimage.measure import regionprops

    random = np.random.default_rng(251)
    for _ in range(12):
        values = (random.random(shape) * 1000).astype(dtype)
        valid = random.random(shape[-2:]) > 0.15
        values[..., ~valid] = 0
        structure = np.ones((3,) * len(shape), dtype=bool)
        labels, _ = ndimage.label((values > 800) & valid, structure)
        centers = np.array([p.centroid_weighted for p in regionprops(labels, values)])
        center, mass, maximum = _spot_statistics(values, values, valid, 800)
        nearest = np.argmin(np.sum((centers - np.array(shape) / 2) ** 2, axis=1))
        peak = values[labels == nearest + 1]
        assert center.tobytes() == centers[nearest].tobytes()
        assert (mass, maximum) == (peak.sum(), peak.max())


@pytest.mark.parametrize('npdiv', [1, 3])
@pytest.mark.parametrize('distorted', [False, True])
def test_reduced_patches_preserve_sampling(npdiv: int, distorted: bool) -> None:
    from hexrd.core import distortion
    from hexrd.hedm.xrdutil import make_reflection_patches

    panel = PlanarDetector(
        rows=1024,
        cols=1024,
        pixel_size=(0.1, 0.2),
        tilt=[0.02, -0.03, 0.01],
        tvec=[0.0, 0.0, -100.0],
        saturation_level=65535,
    )
    if distorted:
        panel.distortion = distortion.get_mapping(
            'GE_41RT', [0.0, 0.0, -0.001, 2, 2, 2]
        )
    cfg = panel.config_dict(chi=0.1, tvec=np.array([0.1, 0.2, 0.3]))
    angles = np.radians([[5.0, 30.0], [7.0, -40.0]])
    pixels = np.radians([[0.08, 0.25], [0.04, 0.5]])
    full = list(make_reflection_patches(cfg, angles, pixels, npdiv=npdiv))
    nearest = make_reflection_patches(cfg, angles, pixels, npdiv=npdiv, full_output=False, pixels_only=True)
    for original, patch in zip(full, nearest, strict=True):
        np.testing.assert_array_equal(patch[-1], original[-1])
        np.testing.assert_array_equal(patch[0][0][0], original[0][0][0])
        np.testing.assert_array_equal(patch[0][1][:, 0], original[0][1][:, 0])
    reduced = list(
        make_reflection_patches(
            cfg,
            angles,
            pixels,
            npdiv=npdiv,
            full_output=False,
            compute_areas_func=lambda *args: pytest.fail('unrequested areas computed'),
        )
    )
    for original, patch in zip(full, reduced):
        assert all(value.size == 0 for value in (*patch[1], patch[3]))
        np.testing.assert_array_equal(patch[2], original[2])
        for i in (0, 4, 5):
            for first, second in zip(original[i], patch[i]):
                assert first.tobytes() == second.tobytes()
        original[2][:] = 0
    # Public connectivity can be modified without corrupting the cached grids.
    again = list(make_reflection_patches(cfg, angles, pixels, npdiv=npdiv))
    assert np.any(again[0][2])
    np.testing.assert_array_equal(again[0][4], reduced[0][4])
    # The public generator historically accepts omega rows and columns too.
    omega = np.array([0.1, -0.2])
    canonical = list(
        make_reflection_patches(cfg, angles, pixels, omega=omega, npdiv=npdiv)
    )
    for shape in ((2, 1), (1, 2)):
        patches = list(
            make_reflection_patches(
                cfg, angles, pixels, omega=omega.reshape(shape), npdiv=npdiv
            )
        )
        for expected, actual in zip(canonical, patches):
            for first, second in zip(expected, actual):
                np.testing.assert_array_equal(first, second)


def test_spot_measurement_matches_clipped_detector_pixels() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from scipy.sparse import csr_array
    from hexrd.hedm._fit_images import SpotImageSeries
    from hexrd.hedm.xrdutil import make_reflection_patches

    panel = PlanarDetector(
        rows=64, cols=64, pixel_size=(0.2, 0.2), tvec=[0, 0, -100], saturation_level=65535
    )
    args = (
        panel.config_dict(chi=0, tvec=np.zeros(3)),
        np.radians([[1.0, 40.0], [40.0, 20.0]]),  # the second grid extends past the panel
        np.radians([[0.08, 0.2], [0.08, 0.2]]),
    )
    reference = list(make_reflection_patches(*args))
    with ThreadPoolExecutor(2) as pool:
        patches = list(make_reflection_patches(*args, pixels_only=True, full_output=False, executor=pool))
    image = np.arange(1, 1 + np.prod(panel.shape), dtype=float).reshape(panel.shape)
    frame = csr_array(image)
    view = SpotImageSeries(SimpleNamespace(shape=panel.shape), '', np.array([0, frame.nnz]))
    view.arrays = frame.data, frame.indices, frame.indptr[None, :], view.offsets
    peaks = view.get_peaks(patches, np.zeros((len(patches), 1), dtype=int), np.empty(0, bool), 0.)
    for peak, patch, expected in zip(peaks, patches, reference, strict=True):
        np.testing.assert_array_equal(patch[0][0][0], expected[0][0][0])
        np.testing.assert_array_equal(patch[0][1][:, 0], expected[0][1][:, 0])
        np.testing.assert_array_equal(patch[-1], expected[-1])
        row, col = expected[-1]
        values = image[row.clip(0, panel.rows - 1), col.clip(0, panel.cols - 1)][None, ...]
        center, mass, maximum = _spot_statistics(values, values, np.ones(row.shape, bool), 0.)
        np.testing.assert_array_equal(peak, np.r_[1., center, mass, maximum])


@pytest.mark.parametrize('use_attr', [False, True])
@pytest.mark.parametrize('destination', ['path', 'file'])
def test_hdf5_grain_writer_preserves_patch_schema(
    tmp_path: Path, use_attr: bool, destination: str
) -> None:
    from hexrd.core.instrument.hedm_instrument import GrainDataWriter_h5

    instrument = HEDMInstrument()
    panel = next(iter(instrument.detectors))
    instrument.detectors[panel].saturation_level = 65535
    path = tmp_path / 'patch.hdf5'
    target = h5py.File(path, 'w') if destination == 'file' else tmp_path / 'patch'
    writer = GrainDataWriter_h5(
        target,
        instrument.write_config(style='hdf5'),
        np.r_[np.zeros(6), np.ones(3), np.zeros(3)],
        use_attr=use_attr,
    )
    values = np.arange(12.0).reshape(2, 2, 3)
    writer.dump_patch(
        panel,
        7,
        0,
        2,
        np.array([1, 2, 3]),
        np.arange(4.0) * 2,
        np.arange(3.0),
        np.array([0.1, 0.2]),
        values,
        (np.zeros((2, 3), dtype=int), np.ones((2, 3), dtype=int)),
        [2, 3],
        values,
        np.zeros(3),
        np.zeros(2),
        None,
        None,
    )
    writer.close()
    with h5py.File(path) as stream:
        grain = stream['grain'].attrs if use_attr else stream['grain']
        np.testing.assert_array_equal(grain['rmat_c'], np.eye(3))
        np.testing.assert_array_equal(grain['vmat_s'], np.eye(3))
        spot = stream[f'reflection_data/{panel}/spot_00007']
        np.testing.assert_array_equal(spot['intensities'][()], values)
        np.testing.assert_array_equal(spot['tth_crd'][()], [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(spot['eta_crd'][()], [0.5, 1.5])
        np.testing.assert_array_equal(spot['frame_indices'][()], [2, 3])
        assert spot.attrs['peak_id'] == 0 and spot.attrs['hkl_id'] == 2
        assert np.isnan(spot.attrs['measured_angles']).all()
        # Preserve the legacy three-component representation of missing XY.
        assert spot.attrs['measured_xy'].shape == (3,)
        for dataset in spot.values():
            assert dataset.compression == 'gzip'
            assert dataset.compression_opts == 1 and dataset.shuffle


def test_spot_text_format_preserves_precision_and_special_values() -> None:
    from decimal import Decimal
    from io import StringIO
    from hexrd.core.instrument.hedm_instrument import PatchDataWriter

    writer = PatchDataWriter(StringIO())
    fmt = '  '.join(['{:<6d}'] * 5 + ['{:<12e}'] * 2 + ['{:<23.16e}'] * 10)
    rng = np.random.default_rng(401)
    special = [np.nextafter(0., 1.), np.finfo(float).max, -0., np.nan, -np.nan, np.inf, -np.inf]
    for sample in [special + special[:3], *rng.normal(size=(5, 10))]:
        values = np.asarray(sample)
        p, m, px, mx = np.split(values, [3, 6, 8])
        hkl = np.array([4, 2, -1])
        for inten in [np.uint16(14), Decimal('1.2345678'), 3. + 2.j]:
            row = writer.dump_patch(-1, 7, hkl, inten, 9., p, m, px, mx)
            assert row == fmt.format(-1, 7, 4, 2, -1, inten, 9., *values.tolist())
        row = writer.dump_patch(2**72, 7, hkl, 1., 9., p, None, px, None)
        assert row == fmt.format(2**72, 7, 4, 2, -1, np.nan, np.nan,
                                 *p, *([np.nan] * 3), *px, np.nan, np.nan)
    with pytest.raises(OverflowError):
        writer.dump_patch(-1, 7, hkl, 10**500, 9., p, m, px, mx)
