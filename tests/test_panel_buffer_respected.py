from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hexrd.core import imageseries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import Detector, HEDMInstrument
from hexrd.core.experiment import Detector as ExperimentDetector
from hexrd.core.material import Material
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.find_orientations import _clip_to_panel, build_eta_omega_maps, load_plane_data

GAP_VALUE = np.iinfo(np.uint32).max
SIGNAL_VALUE = 1000


def make_instrument() -> tuple[HEDMInstrument, str, Detector, PlaneData]:
    instr = HEDMInstrument(max_workers=1)
    det_key = next(iter(instr.detectors))
    panel = instr.detectors[det_key]
    panel.saturation_level = 2**16
    plane_data = Material().planeData
    plane_data.tThWidth = np.radians(0.25)
    return instr, det_key, panel, plane_data


def make_omega_imageseries(
    frames: np.ndarray, omega_start: float = 0, delta_omega: float = 1
) -> OmegaImageSeries:
    edges = omega_start + delta_omega * np.arange(len(frames) + 1)
    omegas = np.column_stack([edges[:-1], edges[1:]])
    ims = imageseries.open(None, 'array', data=frames, meta={'omega': omegas})
    return OmegaImageSeries(ims)


def test_numeric_panel_buffers() -> None:
    expected = np.array([[True, False], [False, True]])
    for dtype in (bool, np.uint8, float):
        panel = SimpleNamespace(panel_buffer=expected.astype(dtype))
        actual = panel_buffer_as_2d_array(panel)
        assert actual.dtype == bool
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('buffer_kind', ['none', 'edges', 'mask', 'named'])
def test_refactored_panel_buffers_match_instrument(buffer_kind, monkeypatch) -> None:
    from hexrd.core.utils import panel_buffer

    instr, _, panel, _ = make_instrument()
    panel.rows, panel.cols = 4, 5
    panel.roi = [1, 2]
    mask = np.ones((6, 7), dtype=bool)
    mask[2:4, 3:5] = False
    monkeypatch.setattr(panel_buffer, '_load_panel_buffer_from_file', lambda _: mask)
    panel.panel_buffer = {'none': None, 'edges': np.array([0.2, 0.2]),
                          'mask': mask[1:5, 2:7].astype(np.uint8),
                          'named': 'test'}[buffer_kind]
    detector = ExperimentDetector.from_dict(
        panel.name, panel.config_dict(instr.chi, instr.tvec, style='hdf5')['detector'])
    np.testing.assert_array_equal(detector.buffer_mask, panel_buffer_as_2d_array(panel))
    xy = np.vstack([panel.pixelToCart(np.array([[i, j] for i in range(-1, 6)
                                               for j in range(-1, 7)])),
                    [np.nan, np.nan], [np.inf, 0.0], [0.0, -np.inf]])
    on_panel = panel.clip_to_panel(xy)[1]
    selected = _clip_to_panel(detector, xy)
    assert not on_panel[-3:].any()
    assert not selected[-3:].any()
    np.testing.assert_array_equal(selected, on_panel)


@pytest.mark.parametrize('refactored', [False, True])
def test_extract_polar_maps_respects_panel_buffer(tmp_path, refactored) -> None:
    instr, det_key, panel, plane_data = make_instrument()
    frames = np.ones((1, *panel.shape), dtype=np.uint32)
    frames[:, :, 1000:1010] = GAP_VALUE
    buffer = np.ones(panel.shape, dtype=bool)
    buffer[:, 1000:1010] = False

    def maps(threshold: float | None = None) -> np.ndarray:
        if refactored:
            experiment = HedmExperiment.from_objects(
                instr, {det_key: make_omega_imageseries(frames)}, plane_data,
                {'analysis_name': 'test', 'working_dir': str(tmp_path), 'multiprocessing': 1,
                 'material': {'active': 'test', 'tth_width': 0.25},
                 'find_orientations': {
                     'clustering': {'radius': 0.5, 'completeness': 0.9},
                     'orientation_maps': {
                         'threshold': 0 if threshold is None else threshold,
                         'eta_step': 0.25}}})
            actual = build_eta_omega_maps(experiment, load_plane_data(experiment)).ring_maps
            expected, _ = instr.extract_polar_maps(
                plane_data, {det_key: make_omega_imageseries(frames)}, threshold=threshold)
            np.testing.assert_array_equal(actual, expected[det_key])
            return actual
        result, _ = instr.extract_polar_maps(
            plane_data, {det_key: make_omega_imageseries(frames)}, threshold=threshold
        )
        return result[det_key]

    unbuffered = maps()
    assert np.nanmax(unbuffered) >= GAP_VALUE
    panel.panel_buffer = buffer
    buffered = maps()
    missing = np.isnan(buffered)
    assert missing.sum() > np.isnan(unbuffered).sum()
    assert 0 < np.nanmax(buffered) < GAP_VALUE

    # Thresholds remove signal without changing which bins were measured.
    thresholded = maps(threshold=2)
    np.testing.assert_array_equal(np.isnan(thresholded), missing)
    assert np.nanmax(thresholded) == 0

    # The measured intensities must match independently zeroed gap pixels.
    frames[:, :, 1000:1010] = 0
    panel.panel_buffer = None
    np.testing.assert_array_equal(buffered[~missing], maps()[~missing])
    panel.panel_buffer = np.zeros(panel.shape, dtype=bool)
    assert np.isnan(maps()).all()


def test_pull_spots_respects_panel_buffer(monkeypatch, tmp_path) -> None:
    from hexrd.hedm._images import lazy_images

    instr, det_key, panel, plane_data = make_instrument()
    grain = np.r_[np.zeros(6), [1, 1, 1, 0, 0, 0]]
    sim = instr.simulate_rotation_series(plane_data, [grain])
    _, _, angs, xys, _ = [item[0] for item in sim[det_key]]
    i, j = panel.cartToPixel(xys[:1], pixels=True)[0]
    omega_start = np.degrees(angs[0, 2]) - 8

    # A real peak with a saturated gap pixel inside the same patch.
    frames = np.zeros((4, *panel.shape), dtype=np.uint32)
    frames[:, i, j] = SIGNAL_VALUE
    frames[:, i + 2, j + 1] = GAP_VALUE
    buffer = np.ones(panel.shape, dtype=bool)
    buffer[i + 2, j + 1] = False

    series = make_omega_imageseries(frames, omega_start, 4)

    def pull(threshold: float, check_only: bool = False, **options) -> tuple[list[bool], dict]:
        return instr.pull_spots(
            plane_data,
            grain,
            {det_key: series},
            threshold=threshold,
            ome_tol=8,
            check_only=check_only,
            **options,
            ome_period=np.radians([omega_start, omega_start + 360]),
        )

    for check_only in (False, True):
        panel.panel_buffer = None
        assert any(pull(2 * SIGNAL_VALUE, check_only)[0])
        panel.panel_buffer = buffer
        detected, output = pull(10, check_only)
        assert any(detected)
        if not check_only:
            assert {row[4] for row in output[det_key] if row[0] >= 0} == {SIGNAL_VALUE}
        assert not any(pull(2 * SIGNAL_VALUE, check_only)[0])

    # Full records, interpolation and a different threshold still need the raw pixels.
    series = lazy_images(series)
    sample = Mock(side_effect=lambda ids, pixels: np.stack([series[i, *pixels] for i in ids]))
    series._adapter._foreground = SimpleNamespace(threshold=10, shape=panel.shape, sample=sample)
    assert any(pull(10)[0]) and sample.called
    sample.reset_mock()
    monkeypatch.setattr('hexrd.core.instrument.hedm_instrument.GrainDataWriter_h5', Mock())
    for options in ({'return_spot_list': True}, {'interp': 'bilinear'}, {'check_only': True},
                    {'filename': 'spots.h5', 'output_format': 'hdf5', 'dirname': tmp_path}):
        pull(10, **options)
    pull(11)
    sample.assert_not_called()

    # Zeroing a gap must not turn it into signal above a negative threshold.
    frames = np.full(frames.shape, -10, dtype=np.int16)
    frames[:, i + 2, j + 1] = SIGNAL_VALUE
    series = make_omega_imageseries(frames, omega_start, 4)
    for check_only in (False, True):
        panel.panel_buffer = None
        assert any(pull(-1, check_only)[0])
        panel.panel_buffer = buffer
        assert not any(pull(-1, check_only)[0])

    # Zero-filled bilinear samples next to a gap must not win over a real peak.
    frames.fill(-10)
    frames[:, i, j] = SIGNAL_VALUE
    series = make_omega_imageseries(frames, omega_start, 4)
    panel.panel_buffer = np.ones(panel.shape, dtype=bool)
    panel.panel_buffer[i + 2, j + 2] = False
    _, output = pull(-1, interp='bilinear')
    (peak,) = [row for row in output[det_key] if row[0] >= 0]
    assert peak[4] == SIGNAL_VALUE
    assert np.isfinite(peak[6]).all()


def test_pull_spots_preserves_resource_mask_after_buffer_assignment() -> None:
    from hexrd.core.distortion.pixel_map_3d import PixelMap3D

    instr, det_key, panel, plane_data = make_instrument()
    grain = np.r_[np.zeros(6), [1, 1, 1, 0, 0, 0]]
    _, _, angles, raw, _ = [
        item[0] for item in instr.simulate_rotation_series(plane_data, [grain])[det_key]
    ]
    i, j = panel.cartToPixel(raw[:1], pixels=True)[0]
    omega_start = np.degrees(angles[0, 2]) - 8
    frames = np.zeros((4, *panel.shape), dtype=np.uint32)
    frames[:, i, j] = SIGNAL_VALUE
    frames[:, i + 2, j + 1] = GAP_VALUE
    # NaN intersections become sentinel indices; clipping must not sample this.
    frames[:, 0, 0] = GAP_VALUE
    valid = np.ones(panel.shape, dtype=bool)
    valid[i + 2, j + 1] = False
    y, x = panel.pixel_coords
    panel.distortion = PixelMap3D.from_positions(
        np.stack((x, y, np.zeros_like(x)), axis=2), valid_pixels=valid
    )
    panel.panel_buffer = np.ones(panel.shape, dtype=bool)
    series = {det_key: make_omega_imageseries(frames, omega_start, 4)}
    for check_only in (False, True):
        for threshold, expected in ((10, True), (2 * SIGNAL_VALUE, False)):
            detected, output = instr.pull_spots(
                plane_data,
                grain,
                series,
                threshold=threshold,
                ome_tol=8,
                check_only=check_only,
                ome_period=np.radians([omega_start, omega_start + 360]),
            )
            assert any(detected) == expected
            if not check_only and expected:
                intensities = {row[4] for row in output[det_key] if row[0] >= 0}
                assert intensities == {SIGNAL_VALUE}
