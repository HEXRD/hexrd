from pathlib import Path
from types import SimpleNamespace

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
                    [np.nan, np.nan]])
    np.testing.assert_array_equal(_clip_to_panel(detector, xy), panel.clip_to_panel(xy)[1])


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


def test_pull_spots_respects_panel_buffer() -> None:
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

    def pull(threshold: float, check_only: bool = False, ome_tol: float = 8) -> tuple[list[bool], dict]:
        return instr.pull_spots(
            plane_data,
            grain,
            {det_key: make_omega_imageseries(frames, omega_start, 4)},
            threshold=threshold,
            ome_tol=ome_tol,
            check_only=check_only,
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

    # A one-bin angular window still samples a volume at both endpoints.
    flags, records = pull(10, ome_tol=2)
    assert any(flags) and all(np.isfinite(row[6]).all() for row in records[det_key] if row[0] >= 0)

    # Zeroing a gap must not turn it into signal above a negative threshold.
    frames = np.full(frames.shape, -10, dtype=np.int16)
    frames[:, i + 2, j + 1] = SIGNAL_VALUE
    for check_only in (False, True):
        panel.panel_buffer = None
        assert any(pull(-1, check_only)[0])
        panel.panel_buffer = buffer
        assert not any(pull(-1, check_only)[0])


def test_clipped_scan_windows_preserve_spot_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from hexrd.core.instrument import hedm_instrument

    instrument, panel, detector, material = make_instrument()
    grain = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    images = np.broadcast_to(np.uint16(10), (4, *detector.shape))
    series = {panel: make_omega_imageseries(images, delta_omega=90)}
    lookup = hedm_instrument._spot_frames

    def incomplete(scan: OmegaImageSeries, angles: np.ndarray) -> np.ndarray:
        frames = lookup(scan, angles)
        frames[::3, 0] = -1
        return frames

    monkeypatch.setattr(hedm_instrument, '_spot_frames', incomplete)
    _, spots = instrument.pull_spots(material, grain, series, threshold=0, return_spot_list=True)
    ids = [record[1] for record in spots[panel]]
    assert len(ids) > 3
    assert ids == [i for i in range(ids[-1] + 1) if i % 3]
    assert ids == [record[2] for record in spots[panel]]


def test_custom_bulk_mask_applies_to_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    instrument, panel, detector, material = make_instrument()
    detector.panel_buffer = None
    scan = make_omega_imageseries(np.broadcast_to(np.uint16(10), (4, *detector.shape)), delta_omega=90)

    def mask_all(patches: list, frames: np.ndarray, mask: np.ndarray, threshold: float) -> None:
        assert mask.shape == detector.shape
        mask.fill(False)

    monkeypatch.setattr(scan._adapter, 'get_peaks', mask_all, raising=False)
    grain = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    flags, _ = instrument.pull_spots(material, grain, {panel: scan}, threshold=0)
    assert flags and not any(flags)


def test_interrupted_spot_extraction_closes_hdf5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hexrd.core.instrument.hedm_instrument import GrainDataWriter_h5

    instrument, panel, detector, material = make_instrument()
    scan = make_omega_imageseries(np.broadcast_to(np.uint16(10), (4, *detector.shape)), delta_omega=90)
    grain = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    writers = []

    def interrupt(writer: GrainDataWriter_h5, *record: object) -> None:
        writers.append(writer)
        raise RuntimeError('interrupted')

    monkeypatch.setattr(GrainDataWriter_h5, 'dump_patch', interrupt)
    with pytest.raises(RuntimeError, match='interrupted'):
        instrument.pull_spots(material, grain, {panel: scan}, dirname=str(tmp_path),
                              filename='spots', output_format='hdf5')
    assert len(writers) == 1 and not writers[0].fid.id.valid
