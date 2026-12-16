import numpy as np
import pytest

from hexrd.core.distortion import get_mapping
from hexrd.core.instrument import PlanarDetector
from hexrd.core.instrument.pixel_map import build_pixel_map_3d


def test_build_pixel_map_from_tiled_subpanels() -> None:
    monolith = PlanarDetector(
        rows=2,
        cols=4,
        pixel_size=(1.0, 1.0),
        tvec=[0.0, 0.0, -1000.0],
    )
    left = PlanarDetector(
        name='left',
        rows=2,
        cols=2,
        pixel_size=(1.0, 1.0),
        roi=(0, 0),
        tvec=[-1.0, 0.0, -1000.0],
    )
    right = PlanarDetector(
        name='right',
        rows=2,
        cols=2,
        pixel_size=(1.0, 1.0),
        roi=(0, 2),
        tvec=[1.0, 0.0, -1000.0],
    )

    positions, labels, valid = build_pixel_map_3d(
        monolith, {'right': right, 'left': left}
    )
    y, x = monolith.pixel_coords
    expected = np.stack((x, y, np.zeros_like(x)), axis=2)

    assert valid.all()
    assert positions.dtype == np.float64
    assert np.allclose(positions, expected)
    assert np.array_equal(labels, [[0, 0, 1, 1], [0, 0, 1, 1]])


def test_build_pixel_map_includes_subpanel_pose() -> None:
    monolith = PlanarDetector(
        rows=2,
        cols=2,
        pixel_size=(1.0, 1.0),
        tvec=[0.0, 0.0, -1000.0],
    )
    panel = PlanarDetector(
        rows=2,
        cols=2,
        pixel_size=(1.0, 1.0),
        roi=(0, 0),
        tilt=[0.02, -0.01, 0.005],
        tvec=[0.3, -0.4, -998.0],
        distortion=get_mapping(
            'Dexela_2923_quad',
            [0.1, 1.001, 0.002, -0.2, -0.001, 0.999],
        ),
    )

    positions, _, _ = build_pixel_map_3d(monolith, {'panel': panel}, dtype=float)
    y, x = panel.pixel_coords
    raw_xy = np.column_stack((x.ravel(), y.ravel()))
    ideal_xy = panel.apply_distortion(raw_xy).reshape(*panel.shape, 2)
    panel_local = np.concatenate((ideal_xy, np.zeros((*panel.shape, 1))), axis=2)
    expected_lab = panel_local @ panel.rmat.T + panel.tvec
    expected = (expected_lab - monolith.tvec) @ monolith.rmat

    assert np.allclose(positions, expected)


def test_builder_preserves_masks_and_rejects_invalid_layouts() -> None:
    monolith = PlanarDetector(rows=4, cols=4, pixel_size=(1.0, 1.0))
    panel = PlanarDetector(rows=4, cols=4, pixel_size=(1.0, 1.0), roi=(0, 0))
    panel.panel_buffer = np.ones(panel.shape, dtype=bool)
    panel.panel_buffer[1, 2] = False
    monolith.panel_buffer = np.array([1.0, 1.0])
    _, _, valid = build_pixel_map_3d(monolith, {'panel': panel})
    expected = np.zeros(monolith.shape, dtype=bool)
    expected[1:3, 1:3] = True
    expected[1, 2] = False
    np.testing.assert_array_equal(valid, expected)
    with pytest.raises(ValueError, match='overlaps'):
        build_pixel_map_3d(monolith, {'first': panel, 'duplicate': panel})
    panel.roi = (-1, 0)
    with pytest.raises(ValueError, match='outside'):
        build_pixel_map_3d(monolith, {'panel': panel})


def test_grain_fitting_uses_rotating_grain_origins() -> None:
    from hexrd.core.distortion.pixel_map_3d import PixelMap3D
    from hexrd.core.instrument import HEDMInstrument
    from hexrd.core.transforms import xfcapi
    from hexrd.hedm.fitting.grains import objFuncFitGrain
    from hexrd.hedm.fitting.calibration.grain import sxcal_obj_func

    nominal = PlanarDetector(
        rows=120,
        cols=120,
        pixel_size=(1.0, 1.0),
        tvec=[0.0, 0.0, -100.0],
        saturation_level=65535,
    )
    physical = PlanarDetector(
        rows=120,
        cols=120,
        pixel_size=(1.0, 1.0),
        roi=(0, 0),
        tilt=[0.02, -0.01, 0.005],
        tvec=[0.2, -0.3, -99.5],
    )
    positions, labels, nominal.panel_buffer = build_pixel_map_3d(
        nominal, {'physical': physical}
    )
    nominal.distortion = PixelMap3D.from_positions(positions, labels=labels)
    instrument = HEDMInstrument()
    instrument.detectors.clear()
    instrument.detectors['mapped'] = nominal
    instrument.tvec = [0.2, -0.3, 5.0]
    instrument.chi = 0.05
    grain = np.array([0.1, -0.2, 0.3, 0.3, -0.2, 0.4, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    hkls = np.array([[1, 0, 1], [1, 1, 0], [2, 0, 1]])
    rmat_c = xfcapi.make_rmat_of_expmap(grain[:3])
    angles, _ = xfcapi.oscill_angles_of_hkls(
        hkls, instrument.chi, rmat_c, np.eye(3), instrument.beam_wavelength
    )
    rotations = xfcapi.make_sample_rmat(instrument.chi, angles[:, 2])
    # Independent measurements come from the actual tilted detector.
    raw = xfcapi.gvec_to_xy(
        hkls / np.linalg.norm(hkls, axis=1)[:, None],
        physical.rmat,
        rotations,
        rmat_c,
        physical.tvec,
        instrument.tvec,
        grain[3:6],
    )
    assert np.isfinite(raw).all()
    measured = np.column_stack((raw, angles[:, 2]))
    flags = np.ones(12, dtype=bool)
    fit_residual = objFuncFitGrain(
        grain,
        grain.copy(),
        flags,
        instrument,
        {'mapped': {'hkls': hkls.T, 'meas_xyo': measured}},
        np.eye(3),
        instrument.beam_wavelength,
        (-np.pi, np.pi),
        return_value_flag=0,
    )
    calibration_residual = sxcal_obj_func(
        [grain],
        instrument,
        {'mapped': [measured]},
        {'mapped': [hkls]},
        np.eye(3),
        (-np.pi, np.pi),
    )
    for residual in (fit_residual, calibration_residual):
        np.testing.assert_allclose(residual, 0.0, atol=1e-10, rtol=0)


def test_powder_extraction_follows_sample_translation() -> None:
    from hexrd.core.distortion.pixel_map_3d import PixelMap3D
    from hexrd.core.instrument.hedm_instrument import _extract_detector_line_positions

    panel = PlanarDetector(
        rows=64, cols=64, pixel_size=(0.25, 0.25), saturation_level=65535
    )
    y, x = panel.pixel_coords
    panel.distortion = PixelMap3D.from_positions(
        np.stack((x, y, np.ones_like(x)), axis=2)
    )

    def extract(shift: np.ndarray) -> np.ndarray:
        panel.tvec = shift + [0, 0, -100]
        return _extract_detector_line_positions(
            (panel, panel.config_dict(tvec=shift), x**2 + y**2, 0),
            plane_data=np.array([3.0]),
            tth_tol=1,
            eta_tol=10,
            eta_centers=np.arange(0, 360, 45),
            npdiv=2,
            collapse_tth=True,
            collapse_eta=False,
            do_interpolation=True,
            do_fitting=False,
            fitting_kwargs={},
            tth_distortion=None,
            max_workers=1,
        )[0]

    # Moving the sample and detector together must preserve every sector.
    reference = extract(np.zeros(3))
    assert reference.shape == (8, 1) and np.all(reference > 0)
    np.testing.assert_allclose(extract(np.array([10.0, -0.5, 8.0])), reference)
