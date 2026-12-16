from pathlib import Path
import pickle

import h5py
import yaml
import numpy as np
import pytest

from hexrd.core.distortion.pixel_map_3d import PixelMap3D
from hexrd.core.instrument import HEDMInstrument, PlanarDetector
from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array


def make_detector() -> PlanarDetector:
    detector = PlanarDetector(
        rows=7,
        cols=8,
        pixel_size=(0.2, 0.2),
        tvec=[0.0, 0.0, -1000.0],
        saturation_level=65535,
    )
    y, x = detector.pixel_coords
    positions = np.stack(
        (
            x + 0.01 * y,
            y - 0.02 * x,
            1.5 + 0.03 * x - 0.04 * y,
        ),
        axis=2,
    )
    detector.distortion = PixelMap3D.from_positions(positions)
    return detector


def make_instrument(panel: PlanarDetector) -> HEDMInstrument:
    instrument = HEDMInstrument()
    instrument.detectors.clear()
    instrument.detectors['mapped'] = panel
    return instrument


def test_projection_depends_on_origin_and_round_trips() -> None:
    detector = make_detector()
    raw = np.array([[-0.31, 0.22], [0.27, -0.18]])
    origin_a = np.array([0.0, 0.0, 0.0])
    origin_b = np.array([2.0, -1.0, 25.0])

    actual_local = detector.distortion.positions_at(raw)
    for origin in (origin_a, origin_b):
        origin_local = (origin - detector.tvec) @ detector.rmat
        scale = -origin_local[2] / (actual_local[:, 2] - origin_local[2])
        expected = origin_local[:2] + scale[:, None] * (
            actual_local[:, :2] - origin_local[:2]
        )
        ideal = detector.apply_distortion(raw, origin=origin)
        assert np.allclose(ideal, expected)
        recovered = detector.apply_distortion(ideal, inverse=True, origin=origin)
        assert np.allclose(recovered, raw, atol=1e-9)

    assert not np.allclose(
        detector.apply_distortion(raw, origin=origin_a),
        detector.apply_distortion(raw, origin=origin_b),
    )


def test_requires_origin() -> None:
    detector = make_detector()
    with pytest.raises(ValueError, match='requires a diffraction origin'):
        detector.apply_distortion([[0.0, 0.0]])


def test_matches_equivalent_physical_detector_for_nonzero_origin() -> None:
    nominal = PlanarDetector(
        rows=15,
        cols=16,
        pixel_size=(0.2, 0.2),
        tvec=[0.0, 0.0, -1000.0],
    )
    actual = PlanarDetector(
        rows=nominal.rows,
        cols=nominal.cols,
        pixel_size=(nominal.pixel_size_row, nominal.pixel_size_col),
        tilt=[0.02, -0.01, 0.005],
        tvec=[1.0, -2.0, -997.0],
    )
    y, x = nominal.pixel_coords
    actual_local = np.stack((x, y, np.zeros_like(x)), axis=2)
    actual_lab = actual_local @ actual.rmat.T + actual.tvec
    nominal_local = (actual_lab - nominal.tvec) @ nominal.rmat
    nominal.distortion = PixelMap3D.from_positions(nominal_local)

    raw = np.array([[-0.51, 0.62], [0.37, -0.48], [0.13, 0.14]])
    rmat_s = np.eye(3)
    tvec_s = np.array([0.0, 0.0, 12.0])
    tvec_c = np.array([1.0, 2.0, 3.0])

    expected_angles, expected_gvecs = actual.cart_to_angles(
        raw, rmat_s=rmat_s, tvec_s=tvec_s, tvec_c=tvec_c
    )
    angles, gvecs = nominal.cart_to_angles(
        raw,
        rmat_s=rmat_s,
        tvec_s=tvec_s,
        tvec_c=tvec_c,
        apply_distortion=True,
    )
    assert np.allclose(angles, expected_angles, atol=1e-12)
    assert np.allclose(gvecs, expected_gvecs, atol=1e-12)

    recovered = nominal.angles_to_cart(
        angles,
        rmat_s=rmat_s,
        tvec_s=tvec_s,
        tvec_c=tvec_c,
        apply_distortion=True,
    )
    assert np.allclose(recovered, raw, atol=1e-9)
    assert np.allclose(nominal.cart_to_dvecs(raw), actual.cart_to_dvecs(raw))
    origin = nominal.diffraction_origins(rmat_s, tvec_s, tvec_c)
    actual_tth, actual_eta = actual.pixel_angles(origin)
    mapped_tth, mapped_eta = nominal.pixel_angles(origin)
    assert np.allclose((mapped_tth, mapped_eta), (actual_tth, actual_eta))


def test_resource_round_trip(tmp_path: Path) -> None:
    detector = make_detector()
    filename = tmp_path / 'pixel-map.npz'
    valid_pixels = np.ones(detector.shape, dtype=bool)
    valid_pixels[0, 0] = False
    PixelMap3D.save(
        filename,
        detector.distortion.positions,
        labels=detector.distortion.labels,
        valid_pixels=valid_pixels,
        pixel_size=(detector.pixel_size_row, detector.pixel_size_col),
    )
    loaded = PixelMap3D({'map_file': str(filename)})
    raw = np.array([[0.13, -0.21]])
    origin_lab = np.array([1.0, -2.0, 20.0])
    origin_local = (origin_lab - detector.tvec) @ detector.rmat
    assert np.allclose(
        loaded.apply(raw, origin=origin_local),
        detector.apply_distortion(raw, origin=origin_lab),
    )
    assert np.array_equal(loaded.positions, detector.distortion.positions)
    detector.distortion = loaded
    assert detector.config_dict()['detector']['distortion']['parameters'] == {
        'map_file': str(filename)
    }
    instrument = make_instrument(detector)
    expected = detector.cart_to_angles(raw, tvec_s=origin_lab, apply_distortion=True)[0]
    for suffix, style in (('yml', 'yaml'), ('hexrd', 'hdf5')):
        config_path = tmp_path / f'instrument.{suffix}'
        instrument.write_config(str(config_path), style=style)
        if style == 'hdf5':
            with h5py.File(config_path, 'r') as stream:
                reloaded = HEDMInstrument(stream)
        else:
            saved = yaml.safe_load(config_path.read_text())
            params = saved['detectors']['mapped']['distortion']['parameters']
            assert params == {'map_file': filename.name}
            reloaded = HEDMInstrument(config_path)
        panel = reloaded.detectors['mapped']
        actual = panel.cart_to_angles(raw, tvec_s=origin_lab, apply_distortion=True)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        assert panel.distortion.params.size == 0
        assert not panel.clip_to_panel(panel.pixelToCart([[0, 0]]))[1].any()

    # Reflection patches must reuse the loaded resource, not decompress it
    # again for every fit/powder call. Removing the file detects a reload.
    from hexrd.hedm.xrdutil.utils import make_reflection_patches

    filename.unlink()
    patches = list(
        make_reflection_patches(
            detector.config_dict(tvec=origin_lab),
            expected,
            np.array([[0.0002, 0.01]]),
            tth_tol=0.001,
            eta_tol=0.001,
            distortion=loaded,
        )
    )
    assert len(patches) == 1
    assert np.isfinite(patches[0][4]).all()


def test_seams_masks_and_ambiguous_inverse() -> None:
    detector = PlanarDetector(rows=4, cols=8, pixel_size=(1.0, 1.0))
    y, x = detector.pixel_coords
    labels = np.zeros(detector.shape, dtype=int)
    labels[:, 4:] = 1
    valid = np.ones(detector.shape, dtype=bool)
    valid[0, 0] = False
    positions = np.stack((x + 1.0, y, np.zeros_like(x)), axis=2)
    positions[:, :4, 2] = 2.0
    mapping = PixelMap3D.from_positions(
        positions, labels=labels, pixel_size=(1.0, 1.0), valid_pixels=valid
    )
    origin = np.array([1.0, 2.0, 1000.0])
    # The left point projects into the nominal right panel: seed each region.
    raw = np.array([[-0.1, 0.2], [0.1, 0.2]])
    np.testing.assert_allclose(mapping.positions_at(raw)[:, 2], [2.0, 0.0])
    projected = mapping.apply(raw, origin=origin)
    np.testing.assert_allclose(
        mapping.apply_inverse(projected, origin=origin), raw, atol=1e-10, rtol=0
    )
    invalid = np.array([[-3.5, 1.5], [4.1, 0.0], [np.nan, 0.0]])
    assert np.isnan(mapping.apply(invalid, origin=origin)).all()
    detector.distortion = mapping
    assert not detector.clip_to_panel(invalid)[1].any()
    assert detector.panel_buffer is None
    assert not panel_buffer_as_2d_array(detector)[0, 0]
    assert detector.clip_to_panel(invalid[:1], buffer_edges=False)[1].all()

    # Two physical panels can intercept the same ray; do not choose arbitrarily.
    positions = positions.copy()
    positions[:, 4:, 0] -= 2.0
    overlap = PixelMap3D.from_positions(positions, labels=labels, pixel_size=(1.0, 1.0))
    assert np.isnan(overlap.apply_inverse([[0.0, 0.0]], origin=origin)).all()


def test_bilinear_surface_and_per_reflection_origins() -> None:
    detector = PlanarDetector(rows=8, cols=8, pixel_size=(1.0, 1.0))
    y, x = detector.pixel_coords
    positions = np.stack((1.01 * x, y + 0.02 * x, 0.04 * x * y), axis=2)
    mapping = PixelMap3D.from_positions(positions, pixel_size=(1.0, 1.0))
    raw = np.array([[-1.2, 0.7], [2.3, -1.7], [0.4, 2.1]])
    expected = np.column_stack(
        (1.01 * raw[:, 0], raw[:, 1] + 0.02 * raw[:, 0], 0.04 * raw[:, 0] * raw[:, 1])
    )
    np.testing.assert_allclose(mapping.positions_at(raw), expected, atol=1e-12, rtol=0)
    origins = np.array([[0.0, 0.0, 800.0], [0.1, 0.4, 1000.0], [-0.2, 0.3, 1300.0]])
    corrected = mapping.apply(raw, origin=origins)
    np.testing.assert_allclose(
        mapping.apply_inverse(corrected, origin=origins), raw, atol=1e-9, rtol=0
    )


def test_low_level_projection_matches_detector() -> None:
    from hexrd.core.transforms import xfcapi
    from hexrd.hed.xrdutil.utils import _project_on_detector_plane
    from hexrd.hedm.xrdutil.utils import angularPixelSize

    detector = make_detector()
    raw = np.array([[-0.31, 0.22], [0.27, -0.18]])
    stage = np.array([0.0, 0.0, 12.0])
    grain = np.array([0.1, -0.2, 3.0])
    rmat = xfcapi.make_sample_rmat(0.0, 0.3)
    expected, _ = detector.cart_to_angles(
        raw, rmat_s=rmat, tvec_s=stage, tvec_c=grain, apply_distortion=True
    )
    actual, _ = xfcapi.xy_to_gvec(
        raw,
        detector.rmat,
        rmat,
        detector.tvec,
        stage,
        grain,
        distortion=detector.distortion,
    )
    np.testing.assert_allclose(np.column_stack(actual), expected, atol=1e-12, rtol=0)
    angles = np.column_stack((expected, np.full(len(raw), 0.3)))
    recovered, _, valid = _project_on_detector_plane(
        angles,
        detector.rmat,
        np.eye(3),
        0.0,
        detector.tvec,
        grain,
        stage,
        detector.distortion,
    )
    assert valid.all()
    np.testing.assert_allclose(recovered, raw, atol=1e-9, rtol=0)

    # The angular extent must use four mapped corners, including local shear.
    corners = raw[:, None, :] + np.array(
        [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
    )
    corner_angles, _ = detector.cart_to_angles(
        corners.reshape(-1, 2),
        rmat_s=rmat,
        tvec_s=stage,
        tvec_c=grain,
        apply_distortion=True,
    )
    corner_angles = corner_angles.reshape(-1, 4, 2)
    edges = np.diff(
        np.concatenate((corner_angles, corner_angles[:, :1]), axis=1), axis=1
    )
    edges[:, :, 1] = (edges[:, :, 1] + np.pi) % (2 * np.pi) - np.pi
    expected_size = np.max(np.abs(edges), axis=1)
    actual_size = angularPixelSize(
        raw,
        (0.2, 0.2),
        detector.rmat,
        rmat,
        detector.tvec,
        stage,
        grain,
        detector.distortion,
    )
    np.testing.assert_allclose(actual_size, expected_size, atol=1e-12, rtol=0)


def test_curved_inverse_at_seams_edges_and_mask_boundaries() -> None:
    panel = PlanarDetector(rows=40, cols=40, pixel_size=(1.0, 1.0))
    y, x = panel.pixel_coords
    labels = (x >= 0).astype(int)
    positions = np.stack((x + 0.3 * labels, y, 0.03 * x**2 + 0.02 * y**2), axis=2)
    valid = np.ones(panel.shape, dtype=bool)
    valid[:, 5] = False
    mapping = PixelMap3D.from_positions(
        positions, labels=labels, valid_pixels=valid, pixel_size=(1.0, 1.0)
    )
    raw = np.array(
        [
            [-0.3, 19.7],
            [-0.3, 19.97],
            [10.0, 19.97],
            [-19.97, 4.0],
            [-15.01, 1.0],
            [19.97, -19.97],
            [0.03, -19.97],
        ]
    )
    origins = np.column_stack(
        (
            np.linspace(-10, 10, len(raw)),
            np.zeros(len(raw)),
            np.linspace(100, 500, len(raw)),
        )
    )
    ideal = mapping.apply(raw, origin=origins)
    assert np.isfinite(ideal).all()
    np.testing.assert_allclose(
        mapping.apply_inverse(ideal, origin=origins), raw, atol=1e-8, rtol=0
    )
    assert np.isnan(mapping.apply_inverse([[1000.0, 1000.0]], origin=origins[0])).all()


def test_corner_sizes_and_in_memory_reflection_patches() -> None:
    from hexrd.hedm.xrdutil.utils import angularPixelSize

    panel = PlanarDetector(
        rows=40,
        cols=40,
        pixel_size=(1.0, 1.0),
        tvec=[0.0, 0.0, -100.0],
        saturation_level=65535,
    )
    y, x = panel.pixel_coords
    labels = (x >= 0).astype(int)
    positions = np.stack((x + 0.3 * labels, y, 0.02 * x * y), axis=2)
    valid = np.ones(panel.shape, dtype=bool)
    valid[:, 5] = False
    panel.distortion = PixelMap3D.from_positions(
        positions, labels=labels, valid_pixels=valid
    )
    instrument = make_instrument(panel)
    instrument.tvec = [0.1, -0.2, 25.0]
    # Centers are valid; corners cross a mask, seam, or outer panel edge.
    raw = np.array([[-15.1, 1.2], [-0.1, 2.2], [10.2, 19.97]])
    angles = panel.cart_to_angles(raw, tvec_s=instrument.tvec, apply_distortion=True)[0]
    sizes = angularPixelSize(
        raw,
        (1.0, 1.0),
        panel.rmat,
        np.eye(3),
        panel.tvec,
        instrument.tvec,
        np.zeros(3),
        panel.distortion,
    )
    assert np.isfinite(sizes).all()
    assert (sizes > 0).all()
    centers = np.column_stack((angles, np.zeros(len(raw))))
    patches = list(
        instrument._get_panel_patches(
            panel, centers, sizes, 0.1, 0.1, np.eye(3), np.zeros(3), 1
        )
    )
    assert len(patches) == len(raw)
    assert all(patch[0][0].size > 0 for patch in patches)
    reconstructed = HEDMInstrument(instrument.write_config())
    np.testing.assert_allclose(
        reconstructed.detectors['mapped'].distortion.positions, positions
    )


def test_resource_masks_do_not_replace_serialized_buffers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hexrd.core.utils.panel_buffer as buffer_utils

    panel = PlanarDetector(
        rows=20, cols=20, pixel_size=(1.0, 1.0), saturation_level=65535
    )
    y, x = panel.pixel_coords
    positions = np.stack((x, y, np.zeros_like(x)), axis=2)
    valid = np.ones(panel.shape, dtype=bool)
    valid[10, 10] = False
    path = tmp_path / 'map.npz'
    PixelMap3D.save(path, positions, valid_pixels=valid, pixel_size=(1.0, 1.0))
    panel.distortion = PixelMap3D({'map_file': str(path)})
    instrument = make_instrument(panel)
    named_mask = np.ones(panel.shape, dtype=bool)
    named_mask[:2] = False
    monkeypatch.setattr(
        buffer_utils, 'panel_buffer_from_str', lambda name, panel: named_mask
    )
    for buffer in (np.array([5.0, 5.0]), 'test-buffer'):
        panel.panel_buffer = buffer
        expected = panel_buffer_as_2d_array(panel)
        assert not expected[10, 10]
        ij = np.array([[0, 0], [3, 6], [6, 6], [10, 10]])
        np.testing.assert_array_equal(
            panel.clip_to_panel(panel.pixelToCart(ij))[1], expected[tuple(ij.T)]
        )
        for style, suffix in (('yaml', 'yml'), ('hdf5', 'hexrd')):
            config_path = tmp_path / f'instrument.{suffix}'
            instrument.write_config(config_path, style=style)
            reloaded = HEDMInstrument(config_path).detectors['mapped']
            np.testing.assert_array_equal(reloaded.panel_buffer, buffer)
            np.testing.assert_array_equal(panel_buffer_as_2d_array(reloaded), expected)
    panel.panel_buffer = named_mask.copy()
    points = panel.pixelToCart([[0, 0], [5, 5], [10, 10]])
    np.testing.assert_array_equal(panel.clip_to_panel(points)[1], [False, True, False])
    panel.panel_buffer[5, 5] = False
    assert not panel.clip_to_panel(points)[1].any()
    # Replacing either the user buffer or the resource cannot bake in the old mask.
    panel.panel_buffer = None
    assert not panel_buffer_as_2d_array(panel)[10, 10]
    instrument.write_config(tmp_path / 'new.hexrd', style='hdf5')
    PixelMap3D.save(path, positions, pixel_size=(1.0, 1.0))
    reloaded = HEDMInstrument(tmp_path / 'new.hexrd').detectors['mapped']
    assert panel_buffer_as_2d_array(reloaded).all()


def test_failed_bind_pickle_and_relative_resource_paths(tmp_path: Path) -> None:
    from hexrd.core.experiment import _load_instrument

    panel = make_detector()
    original = panel.distortion
    wrong = PixelMap3D.from_positions(np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match='shape does not match'):
        panel.distortion = wrong
    assert panel.distortion is original
    instrument = make_instrument(panel)
    path = tmp_path / 'in-memory.yml'
    instrument.write_config(path)
    np.testing.assert_array_equal(
        HEDMInstrument(path).detectors['mapped'].distortion.positions,
        original.positions,
    )
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(original)).positions, original.positions
    )
    PixelMap3D.save(tmp_path / 'map.npz', original.positions)
    config = instrument.write_config()
    config['detectors']['mapped']['distortion']['parameters'] = {'map_file': 'map.npz'}
    yaml_path = tmp_path / 'instrument.yml'
    yaml_path.write_text(yaml.safe_dump(config))
    for loaded in (
        HEDMInstrument(yaml_path),
        HEDMInstrument(config, config_dir=tmp_path),
        HEDMInstrument(_load_instrument(str(yaml_path))),
    ):
        mapped = loaded.detectors['mapped']
        payload = pickle.dumps(mapped.distortion)
        assert len(payload) < 1024
        restored = pickle.loads(payload)
        np.testing.assert_array_equal(restored.positions, original.positions)
        raw = np.array([[0.1, -0.1]])
        np.testing.assert_allclose(
            restored.apply(raw, origin=[0, 0, 1000]),
            mapped.distortion.apply(raw, origin=[0, 0, 1000]),
        )
    link = tmp_path / 'link.npz'
    link.symlink_to(tmp_path / 'map.npz')
    panel.distortion = PixelMap3D({'map_file': str(link)})
    other = tmp_path / 'other'
    other.mkdir()
    for folder, expected in ((tmp_path, link.name), (other, str(link))):
        with h5py.File(folder / 'saved.hexrd', 'w') as stream:
            instrument.write_config(stream, style='hdf5')
            params = stream['instrument/detectors/mapped/distortion/parameters']
            assert params['map_file'].asstr()[()] == expected

    # HDF5 groups carry their own filename context.
    from hexrd.core.utils.hdf5 import unwrap_dict_to_h5

    with h5py.File(tmp_path / 'relative.hexrd', 'w') as stream:
        unwrap_dict_to_h5(stream.create_group('instrument'), config, asattr=False)
    with h5py.File(tmp_path / 'relative.hexrd') as stream:
        np.testing.assert_array_equal(
            HEDMInstrument(stream).detectors['mapped'].distortion.positions,
            original.positions,
        )
        # An explicit directory overrides the source location for every input
        # form, even when a different resource exists beside the instrument.
        override = tmp_path / 'override'
        override.mkdir()
        alternate_positions = original.positions + 1.0
        PixelMap3D.save(override / 'map.npz', alternate_positions)
        hdf_path = tmp_path / 'relative.hexrd'
        for source in (
            str(yaml_path),
            yaml_path,
            str(hdf_path),
            hdf_path,
            stream,
            stream['instrument'],
            config,
        ):
            loaded = HEDMInstrument(source, config_dir=override)
            np.testing.assert_array_equal(
                loaded.detectors['mapped'].distortion.positions,
                alternate_positions,
            )


def test_experiment_pixel_angles_use_mapped_geometry() -> None:
    from hexrd.core.experiment import Detector as ExperimentDetector, Distortion
    from hexrd.hedm.find_orientations import _panel_pixel_angles

    panel = make_detector()
    instrument = make_instrument(panel)
    origin = np.array([0.3, -0.1, 500.0])
    instrument.tvec = origin
    tth, eta = panel.pixel_angles(origin=origin)
    detector = ExperimentDetector.from_dict('mapped', panel.config_dict()['detector'])
    assert isinstance(detector.distortion.parameters, dict)
    actual = _panel_pixel_angles(detector, instrument.beam_vector, origin)
    np.testing.assert_allclose(actual, (tth.ravel(), eta.ravel()), atol=1e-12, rtol=0)
    assert isinstance(
        Distortion.from_dict({'parameters': [1.0]}).parameters, np.ndarray
    )


def test_inverse_coincident_seams_and_distinct_overlap() -> None:
    panel = PlanarDetector(rows=8, cols=8, pixel_size=(1.0, 1.0))
    y, x = panel.pixel_coords
    # Four panels also exercise the intersection of row and column seams.
    labels = (x >= 0).astype(int) + 2 * (y < 0).astype(int)
    offsets = np.array([-1e-6, -1e-9, 0.0, 1e-9, 1e-6])
    raw = np.array([[a, b] for a in offsets for b in offsets])
    origins = np.broadcast_to([0.2, -0.3, 1000.0], (len(raw), 3))
    for slope in (0.0, 0.1):
        positions = np.stack((x, y, slope * (x + y)), axis=2)
        mapping = PixelMap3D.from_positions(
            positions, labels=labels, pixel_size=(1.0, 1.0)
        )
        ideal = mapping.apply(raw, origin=origins)
        np.testing.assert_allclose(
            mapping.apply_inverse(ideal, origin=origins),
            raw,
            atol=1e-10,
            rtol=0,
        )
        # A genuine overlap must stay ambiguous, even when some candidates
        # coincide along a row seam.
        overlap_positions = positions.copy()
        overlap_positions[:, 4:, 0] -= 1.0
        overlap = PixelMap3D.from_positions(
            overlap_positions, labels=labels, pixel_size=(1.0, 1.0)
        )
        assert np.isnan(overlap.apply_inverse([[-0.5, 0.0]], origin=origins[0])).all()


def test_deepcopy_preserves_loaded_geometry_without_io(tmp_path: Path) -> None:
    from copy import deepcopy

    panel = make_detector()
    positions = panel.distortion.positions.copy()
    path = tmp_path / 'map.npz'
    PixelMap3D.save(
        path, positions, pixel_size=(0.2, 0.2), valid_pixels=positions[..., 2] >= 0
    )
    panel.distortion = PixelMap3D({'map_file': str(path)})
    panel.panel_buffer = np.array([0.2, 0.2])
    # Regenerating or removing a resource must not change an instrument copy.
    PixelMap3D.save(path, positions + 1, pixel_size=(0.2, 0.2))
    copied = deepcopy(panel)
    np.testing.assert_array_equal(copied.distortion.positions, positions)
    path.unlink()
    copied_again = deepcopy(panel)
    for clone in (copied, copied_again):
        assert clone.distortion is not panel.distortion
        for attribute in ('positions', 'labels', 'valid_pixels'):
            shared = getattr(clone.distortion, attribute)
            assert shared is getattr(panel.distortion, attribute)
            assert not shared.flags.writeable
        clone.panel_buffer[:] = 0
        np.testing.assert_array_equal(panel.panel_buffer, [0.2, 0.2])
    # Mutable in-memory maps still get independent geometry.
    memory_map = PixelMap3D.from_positions(positions)
    memory_copy = deepcopy(memory_map)
    memory_copy.positions[:] += 1
    np.testing.assert_array_equal(memory_map.positions, positions)


def test_planar_inverse_retires_clipped_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    panel = PlanarDetector(
        rows=10, cols=10, pixel_size=(1.0, 1.0), tilt=[0.01, 0.02, 0.0]
    )
    y, x = panel.pixel_coords
    positions = np.stack((x, y, np.zeros_like(x)), axis=2) @ panel.rmat.T
    mapping = PixelMap3D.from_positions(positions, pixel_size=(1.0, 1.0))
    surface = Mock(wraps=mapping._surface)
    monkeypatch.setattr(mapping, '_surface', surface)
    # Margin seeds can drift by roundoff along the tilted right edge.
    edge = np.column_stack((np.full(100, 6.0), np.linspace(-4.5, 4.5, 100)))
    result = mapping.apply_inverse(np.vstack(([0, 0], edge)), origin=[1, -2, 1000])
    np.testing.assert_allclose(result[0], 0, atol=1e-12)
    assert np.isnan(result[1:]).all()
    assert surface.call_count <= 4


def test_grid_matches_dense_geometry_and_checks_error(tmp_path: Path) -> None:
    panel = PlanarDetector(rows=8, cols=12, pixel_size=(1.0, 1.0))
    y, x = panel.pixel_coords
    labels = (x >= 0).astype(int)
    positions = np.stack((x + 0.1 * labels, y, 0.01 * x * y), axis=2)
    dense = PixelMap3D.from_positions(positions, labels=labels, pixel_size=(1.0, 1.0))
    path = tmp_path / 'grid.npz'
    origin = np.array([1.0, -1.0, 1000.0])
    raw = np.array([[-0.1, 0.4], [0.2, -3.9], [5.95, 2.8]])
    ideal = dense.apply(raw, origin=origin)
    for stride in (1, 3, 12):
        error = PixelMap3D.save(
            path,
            positions,
            labels=labels,
            pixel_size=(1.0, 1.0),
            node_stride=stride,
        )
        assert error < 1e-12
        grid = PixelMap3D({'map_file': str(path)})
        np.testing.assert_allclose(grid.apply(raw, origin=origin), ideal, atol=1e-12)
        np.testing.assert_allclose(
            grid.apply_inverse(ideal, origin=origin), raw, atol=1e-9
        )
        np.testing.assert_allclose(
            grid.apply_to_pixel_centers(origin=origin),
            dense.apply_to_pixel_centers(origin=origin),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            grid.apply_to_pixel_corners(raw + 0.5, raw, origin=origin),
            dense.apply_to_pixel_corners(raw + 0.5, raw, origin=origin),
            atol=1e-12,
        )
        assert grid._positions is None
        np.testing.assert_allclose(grid.positions, positions, atol=1e-12)
    positions[2, 2, 0] += 0.01
    with pytest.raises(ValueError, match='maximum interpolation error'):
        PixelMap3D.save(path, positions, labels=labels, node_stride=12)


def test_grid_instrument_and_pickle_are_self_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hexrd.core.utils import panel_buffer

    panel = make_detector()
    expected = panel.distortion.positions
    valid = np.ones(panel.shape, bool)
    valid[1, 2] = False
    path = tmp_path / 'map.npz'
    with pytest.raises(ValueError, match='panel buffer'):
        PixelMap3D.save(path, expected, valid_pixels=valid, node_stride=10)
    PixelMap3D.save(path, expected, node_stride=10)
    monkeypatch.setattr(panel_buffer, '_load_panel_buffer_from_file', lambda _: valid)
    panel.panel_buffer = 'example-buffer'
    panel.distortion = PixelMap3D({'map_file': str(path)})
    instrument = make_instrument(panel)
    yaml_path, h5_path = tmp_path / 'map.yml', tmp_path / 'map.hexrd'
    instrument.write_config(yaml_path)
    instrument.write_config(h5_path, style='hdf5')
    params = yaml.safe_load(yaml_path.read_text())['detectors']['mapped']['distortion'][
        'parameters'
    ]
    assert 'mask' not in params and 'valid_pixels' not in params
    with pytest.raises(ValueError, match='panel buffer'):
        PixelMap3D(params, valid_pixels=valid)
    path.unlink()
    for filename in (yaml_path, h5_path):
        loaded = HEDMInstrument(filename).detectors['mapped']
        assert loaded.panel_buffer == 'example-buffer'
        mapping = loaded.distortion
        gap = loaded.pixelToCart([[1, 2]])
        assert np.isfinite(loaded.pixel_angles()[0][1, 2])
        assert not loaded.clip_to_panel(gap)[1][0]
        loaded.panel_buffer = None
        assert loaded.clip_to_panel(gap)[1][0]
        np.testing.assert_allclose(mapping.positions, expected, atol=1e-12)
        payload = pickle.dumps(mapping)
        assert len(payload) < expected.nbytes
        restored = pickle.loads(payload)
        assert restored.valid_pixels is None
        np.testing.assert_allclose(restored.positions, expected, atol=1e-12)


def test_large_maps_require_external_storage(tmp_path: Path) -> None:
    panel = PlanarDetector(rows=256, cols=256, saturation_level=65535)
    instrument = make_instrument(panel)
    y, x = panel.pixel_coords
    positions = np.stack((x, y, np.zeros_like(x)), axis=2)
    panel.distortion = PixelMap3D.from_positions(positions)
    path = tmp_path / 'instrument.yml'
    path.write_text('original')
    with pytest.raises(ValueError, match='save the pixel map'):
        instrument.write_config(path)
    assert path.read_text() == 'original'

    resource = tmp_path / 'map.npz'
    PixelMap3D.save(resource, positions, node_stride=1)
    panel.distortion = PixelMap3D({'map_file': str(resource)})
    config = instrument.write_config(path)
    assert config['detectors']['mapped']['distortion']['parameters'] == {
        'map_file': resource.name
    }
    restored = HEDMInstrument(path).detectors['mapped']
    np.testing.assert_array_equal(restored.distortion.positions, positions)
