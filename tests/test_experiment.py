"""Function-level tests for the typed experiment inputs
(:mod:`hexrd.core.experiment`, :mod:`hexrd.hedm.experiment`) and the
material bridge (:mod:`hexrd.core.material.material_data`).

Everything here runs on synthetic data written to tmp_path, except the
material-bridge tests, which read the NIST ruby materials file from the
example repo (gated on ``HEXRD_EXAMPLE_REPO_PATH`` like the other
example-data tests).
"""
import os
import threading
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from scipy.sparse import csr_array

from hexrd.core.experiment import (
    Beam,
    Detector,
    Experiment,
    ImageSeries,
    Transform,
    _frame_csr,
    _merge_config,
    _NpzReader,
    _parse_multiprocessing,
)
from hexrd.hedm.experiment import (
    Clustering,
    ClusteringAlgorithm,
    DirectSearch,
    Eta,
    FindOrientations,
    HedmExperiment,
    Omega,
    OrientationMaps,
    SeedSearch,
    SeedSearchMethod,
    _hkl_array,
)


# ---------------------------------------------------------------------------
# small pure helpers
# ---------------------------------------------------------------------------
def test_parse_multiprocessing():
    ncpus = os.cpu_count() or 1
    assert _parse_multiprocessing('all') == ncpus
    assert _parse_multiprocessing('half') == max(ncpus // 2, 1)
    assert _parse_multiprocessing(1) == 1
    assert _parse_multiprocessing(10**6) == ncpus          # clamped high
    assert _parse_multiprocessing(-1) == max(ncpus - 1, 1)
    assert _parse_multiprocessing(-10**6) == 1             # clamped low
    with pytest.raises(ValueError):
        _parse_multiprocessing('most')
    with pytest.raises(ValueError):
        _parse_multiprocessing(2.5)


def test_merge_config_nested_overlay():
    base = {'a': 1, 'b': {'x': 1, 'y': 2}, 'c': [1, 2], 'flag': False, 'zero': 0}
    overlay = {'a': None, 'b': {'x': None, 'y': 20, 'z': 30}, 'c': [3],
               'd': 4, 'flag': None, 'zero': None, 'new': None}
    merged = _merge_config(base, overlay)
    assert merged == {'a': 1, 'b': {'x': 1, 'y': 20, 'z': 30}, 'c': [3],
                      'd': 4, 'flag': False, 'zero': 0, 'new': None}
    # the inputs are not mutated
    assert base['b'] == {'x': 1, 'y': 2} and overlay['b'] == {'x': None, 'y': 20, 'z': 30}


def test_beam_from_dict():
    beam = Beam.from_dict({
        'energy': 80.725,
        'vector': {'azimuth': 90.0, 'polar_angle': 90.0},
    })
    assert beam.energy == 80.725
    from hexrd.core.instrument import calc_beam_vec

    np.testing.assert_array_equal(beam.vector, calc_beam_vec(90., 90.))
    assert np.isinf(beam.source_distance)

    beams = {'XRS1': {'energy': 10.25, 'source_distance': 31.0}}
    assert Beam.from_dict(beams).source_distance == 31.0


def test_frame_csr_matches_scipy_constructor():
    shape = (4, 6)
    # canonical (row-major, unique) triplets: the fast path
    row = np.array([0, 0, 2, 3])
    col = np.array([1, 4, 0, 5])
    data = np.array([1.0, 2.0, 3.0, 4.0])
    fast = _frame_csr(data, row, col, shape, np.float64)
    ref = csr_array((data, (row, col)), shape=shape, dtype=np.float64)
    assert np.array_equal(fast.todense(), ref.todense())

    # unsorted triplets: must fall back and still be correct
    order = np.array([2, 0, 3, 1])
    slow = _frame_csr(data[order], row[order], col[order], shape, np.float64)
    assert np.array_equal(slow.todense(), ref.todense())

    # empty frame
    empty = _frame_csr(np.array([]), np.array([], dtype=int),
                       np.array([], dtype=int), shape, np.float64)
    assert empty.nnz == 0 and empty.shape == shape


@pytest.mark.parametrize('compressed', [True, False])
def test_npz_reader_matches_np_load(tmp_path, compressed):
    arrays = {
        'ints': np.arange(12, dtype=np.uint16).reshape(3, 4),
        'floats': np.linspace(0, 1, 7),
        'scalar': np.array(3),
        'text': np.array(b'uint16'),
    }
    path = tmp_path / 'arrays.npz'
    (np.savez_compressed if compressed else np.savez)(path, **arrays)

    reader = _NpzReader(str(path))
    with np.load(path) as expected:
        for name in arrays:
            assert np.array_equal(reader[name], expected[name])


# ---------------------------------------------------------------------------
# instrument pieces
# ---------------------------------------------------------------------------
def test_transform_rotation_matrix():
    assert np.allclose(
        Transform(np.zeros(3), np.zeros(3)).rotation_matrix, np.eye(3))
    # a 90 degree rotation about z
    rmat = Transform(np.array([0.0, 0.0, np.pi / 2]), np.zeros(3)).rotation_matrix
    assert np.allclose(rmat @ [1, 0, 0], [0, 1, 0])


def test_load_instrument_numpy_include(tmp_path, monkeypatch):
    from hexrd.core.experiment import _load_instrument

    directory = tmp_path / 'instrument'
    directory.mkdir()
    mask = np.array([[True, False], [False, True]])
    np.save(directory / 'mask.npy', mask)
    path = directory / 'instrument.yml'
    path.write_text('detectors:\n  GE:\n    buffer: !include mask.npy\n')
    monkeypatch.chdir(tmp_path)

    loaded = _load_instrument(str(path))
    np.testing.assert_array_equal(loaded['detectors']['GE']['buffer'], mask)


@pytest.mark.parametrize('userblock', [0, 512, 4096])
def test_load_instrument_hdf5(tmp_path, userblock):
    """A .hexrd HDF5 instrument archive loads like its yaml equivalent."""
    from hexrd.core.experiment import _load_instrument

    spec = {
        'beam': {'energy': 65.35, 'vector': {'azimuth': 90.0, 'polar_angle': 90.0}},
        'oscillation_stage': {'chi': 0.0, 'translation': [0.0, 0.0, 0.0]},
        'detectors': {
            'GE2': {
                'pixels': {'rows': 2048, 'columns': 2048, 'size': [0.2, 0.2]},
                'transform': {'tilt': [0.001, -0.002, 0.0],
                              'translation': [10.0, -5.0, -900.0]},
                'distortion': {'function_name': 'GE_41RT',
                               'parameters': [1e-5, -2e-4, -1e-4, 2.0, 2.0, 2.0]},
            },
        },
    }

    def write_group(group, d):
        for key, value in d.items():
            if isinstance(value, dict):
                write_group(group.create_group(key), value)
            else:
                group[key] = value

    path = tmp_path / 'instrument.hexrd'
    with h5py.File(path, 'w', userblock_size=userblock) as f:
        write_group(f.create_group('instrument'), spec)
        # scalars often come back from hexrd archives as 1-element datasets
        del f['instrument/beam/energy']
        f['instrument/beam/energy'] = np.array([65.35])

    loaded = _load_instrument(str(path))
    assert loaded['beam']['energy'] == 65.35
    ge2 = loaded['detectors']['GE2']
    assert ge2['pixels']['rows'] == 2048
    assert ge2['transform']['translation'] == [10.0, -5.0, -900.0]
    assert ge2['distortion']['function_name'] == 'GE_41RT'

    # and the yaml path still works
    yml = tmp_path / 'instrument.yml'
    with open(yml, 'w') as f:
        yaml.safe_dump(spec, f)
    assert _load_instrument(str(yml)) == spec


def test_detector_pixel_coordinates():
    detector = Detector.from_dict('d', {
        'pixels': {'rows': 2, 'columns': 3, 'size': [0.5, 0.2]},
        'transform': {},
    })
    grid_i, grid_j = detector.pixel_coordinates
    assert grid_i.shape == grid_j.shape == (2, 3)
    # rows run top-down (+y first), columns left-right (-x first), origin centered
    assert np.allclose(grid_i[:, 0], [0.25, -0.25])
    assert np.allclose(grid_j[0, :], [-0.2, 0.0, 0.2])
    assert detector.buffer is None
    assert detector.distortion.function_name == ''

    buffered = Detector.from_dict('d', {'buffer': [1.0, 2.0]})
    assert np.array_equal(buffered.buffer, [1.0, 2.0])


# ---------------------------------------------------------------------------
# frame-cache ImageSeries
# ---------------------------------------------------------------------------
def _write_frame_cache(path, frames, omega_deg):
    """A hexrd-style sparse frame-cache npz from a list of dense frames."""
    arrays = {
        'shape': np.array(frames[0].shape),
        'nframes': np.array(len(frames)),
        'dtype': np.array(str(frames[0].dtype).encode()),
        'omega': np.asarray(omega_deg, dtype=float),
    }
    for i, frame in enumerate(frames):
        row, col = np.nonzero(frame)
        arrays[f'{i}_data'] = frame[row, col]
        arrays[f'{i}_row'] = row
        arrays[f'{i}_col'] = col
    np.savez_compressed(path, **arrays)


def test_image_series_lazy_frames(tmp_path):
    rng = np.random.default_rng(7)
    frames = [(rng.random((5, 8)) < 0.3).astype(np.uint16) * (i + 1)
              for i in range(3)]
    omega = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    path = tmp_path / 'panel_cache.npz'
    _write_frame_cache(path, frames, omega)

    ims = ImageSeries('p0', str(path))
    assert ims.panel == 'p0'
    assert len(ims) == 3
    assert np.allclose(ims.omega, np.radians(omega))
    assert ims._images is None                     # nothing decompressed yet

    images = ims.images
    assert len(images) == 3
    for image, frame in zip(images, frames):
        assert image.dtype == np.uint16
        assert np.array_equal(np.asarray(image.todense()), frame)
    assert ims.images is images                    # cached, not re-read


def test_roi_image_series_slices_parent(tmp_path):
    from hexrd.core.experiment import RoiImageSeries

    rng = np.random.default_rng(13)
    frames = [(rng.random((6, 8)) < 0.4).astype(np.uint16) * (i + 1)
              for i in range(2)]
    path = tmp_path / 'whole_panel.npz'
    _write_frame_cache(path, frames, [[0.0, 1.0], [1.0, 2.0]])
    parent = ImageSeries(None, str(path))

    top = RoiImageSeries('p_top', parent, roi=[0, 0], shape=(3, 8))
    bottom = RoiImageSeries('p_bottom', parent, roi=[3, 2], shape=(3, 6))
    assert len(top) == len(bottom) == 2
    assert np.array_equal(top.omega, parent.omega)
    for i, frame in enumerate(frames):
        assert np.array_equal(np.asarray(top.images[i].todense()), frame[:3, :])
        assert np.array_equal(np.asarray(bottom.images[i].todense()),
                              frame[3:6, 2:8])
    # the parent's frames were decompressed once and shared
    assert top._parent is bottom._parent

    # spawned multiprocessing workers must be able to unpickle the views
    top2, bottom2 = pickle.loads(pickle.dumps((top, bottom)))
    assert top2._parent is bottom2._parent
    for i, frame in enumerate(frames):
        assert np.array_equal(np.asarray(top2.images[i].todense()), frame[:3, :])
        assert np.array_equal(np.asarray(bottom2.images[i].todense()),
                              frame[3:6, 2:8])


# ---------------------------------------------------------------------------
# find-orientations config sections
# ---------------------------------------------------------------------------
def test_hkl_array_forms():
    assert _hkl_array(None, 'k') is None
    assert np.array_equal(_hkl_array([[1, 0, 0], [1, 1, 0]], 'k'),
                          [[1, 0, 0], [1, 1, 0]])
    # a flat list of ints is the legacy master-hkl-ID spelling
    assert np.array_equal(_hkl_array([0, 3, 5], 'k'), [0, 3, 5])
    assert _hkl_array('all', 'k') is None
    assert np.array_equal(_hkl_array(3, 'k'), [3])
    for bad in ([[1, 0]], [[1.5, 0.0, 0.0]], [0.5, 1.5], 'invalid'):
        with pytest.raises(ValueError):
            _hkl_array(bad, 'k')


def test_orientation_maps_from_dict():
    om = OrientationMaps.from_dict({'threshold': 25})
    assert om.threshold == 25.0
    assert om.active_hkls is None and om.file is None
    assert om.eta_step == 0.25
    assert om.filter_maps is False and om.filter_fwhm is None
    assert om.masked_eta_bins == 'exclude'
    assert OrientationMaps.from_dict({'masked_eta_bins': 'zero'}).masked_eta_bins == 'zero'
    with pytest.raises(ValueError, match='masked_eta_bins'):
        OrientationMaps.from_dict({'masked_eta_bins': 'include'})

    # a null threshold (as in the DAC example configs) means no thresholding
    assert OrientationMaps.from_dict({'threshold': None}).threshold == 0.0

    om = OrientationMaps.from_dict({
        'threshold': 1, 'active_hkls': [[1, 0, 0]], 'eta_step': 1.0,
        'file': 'maps.npz', 'filter_maps': True, 'filter_fwhm': 2.0})
    assert om.filter_maps is True and om.filter_fwhm == 2.0

    numeric = OrientationMaps.from_dict({'filter_maps': 2.0})
    assert numeric.filter_maps is True and numeric.filter_fwhm == 2.0
    assert OrientationMaps.from_dict({'filter_maps': None}).filter_maps is False
    with pytest.raises(ValueError, match='filter_maps: true'):
        OrientationMaps.from_dict({'filter_fwhm': 2.0})


def test_omega_scoring_range() -> None:
    assert Omega.from_dict({}).scoring_range is None
    np.testing.assert_allclose(Omega.from_dict({'scoring_range': [-90, 270]}).scoring_range,
                               [-np.pi / 2, 3 * np.pi / 2])
    for invalid in ([0], [90, 90], [90, 0], [0, 361], [0, np.nan]):
        with pytest.raises(ValueError, match='scoring_range'):
            Omega.from_dict({'scoring_range': invalid})


def test_seed_search_from_dict():
    ss = SeedSearch.from_dict({'hkl_seeds': [0, 1], 'fiber_step': 0.5,
                               'method': {'label': {'threshold': 5}}}, 0.25)
    assert ss.method is SeedSearchMethod.LABEL
    assert ss.method_kwargs == {'threshold': 5}
    assert np.array_equal(ss.hkl_seeds, [0, 1])
    assert np.isclose(ss.fiber_step, np.radians(0.5))
    assert ss.fiber_ndiv == 720

    # fiber_step falls back to the omega tolerance; method to plain label
    ss = SeedSearch.from_dict({'hkl_seeds': [0]}, 0.25)
    assert np.isclose(ss.fiber_step, np.radians(0.25))
    assert ss.method is SeedSearchMethod.LABEL and ss.method_kwargs == {}

    with pytest.raises(ValueError, match='hkl_seeds'):
        SeedSearch.from_dict({'hkl_seeds': [[0, 1]]}, 0.25)
    with pytest.raises(ValueError):
        SeedSearch.from_dict({'method': {'watershed': {}}}, 0.25)


def test_fiber_divisions_match_master():
    from dataclasses import replace
    from hexrd.core.config.root import RootConfig

    for step in (0.25, 0.35, 0.45, 0.75, 1.5, 3., np.nextafter(0.15, np.inf), np.float32(0.75)):
        for explicit in (False, True):
            config = {'find_orientations': {
                'omega': {'tolerance': step},
                'seed_search': {'hkl_seeds': [0]},
                'clustering': {'radius': 1., 'completeness': 0.85}}}
            if explicit:
                config['find_orientations']['seed_search']['fiber_step'] = step
            expected = RootConfig(config).find_orientations.seed_search.fiber_ndiv
            actual = FindOrientations.from_dict(config['find_orientations']).seed_search
            assert actual.fiber_ndiv == expected, (step, explicit)
    seed = SeedSearch.from_dict({'fiber_step': 1.0}, 0.5)
    assert replace(seed, fiber_step=np.radians(0.35)).fiber_ndiv == 1028


def test_eta_range_masks_rotation_axis():
    eta = Eta.from_dict({})
    assert np.isclose(eta.tolerance, np.radians(0.5))
    assert np.isclose(eta.mask, np.radians(5))
    lo, hi = np.degrees(eta.range)
    assert np.allclose(lo, [-85, 85]) and np.allclose(hi, [95, 265])

    unmasked = Eta.from_dict({'mask': None})
    assert unmasked.mask is None
    assert np.allclose(unmasked.range, [[-np.pi, np.pi]])


def test_clustering_from_dict():
    cl = Clustering.from_dict({'radius': 1.0, 'completeness': 0.85,
                               'algorithm': 'sph-dbscan'})
    assert cl.algorithm is ClusteringAlgorithm.SPH_DBSCAN
    assert Clustering.from_dict(
        {'radius': 1, 'completeness': 0.5}).algorithm is ClusteringAlgorithm.DBSCAN
    with pytest.raises(ValueError, match="(?s)completeness.*radius|radius.*completeness"):
        Clustering.from_dict({})
    with pytest.raises(ValueError):
        Clustering.from_dict({'radius': 1, 'completeness': 0.5,
                              'algorithm': 'kmeans'})


def test_find_orientations_from_dict():
    fo = FindOrientations.from_dict({
        'orientation_maps': {'threshold': 25},
        'seed_search': {'hkl_seeds': [0]},
        'clustering': {'radius': 1.0, 'completeness': 0.85},
        'omega': {'tolerance': 1.0},
    })
    assert fo.orientation_maps.threshold == 25.0
    assert np.isclose(fo.omega.tolerance, np.radians(1.0))
    # seed_search fiber_step defaults to the omega tolerance
    assert np.isclose(fo.seed_search.fiber_step, np.radians(1.0))
    assert fo.threshold == 1.0
    assert fo.use_quaternion_grid is None
    assert fo.direct_search is None
    assert isinstance(fo.eta, Eta) and isinstance(fo.omega, Omega)


def test_direct_search_from_dict():
    config = {'direct_search': {'average_angular_spacing': 5.0},
              'clustering': {'radius': 1.0, 'completeness': 0.85}}
    direct = FindOrientations.from_dict(config).direct_search
    assert direct == DirectSearch(5.0)
    with pytest.raises(ValueError, match='average_angular_spacing'):
        DirectSearch.from_dict({})
    assert DirectSearch.from_dict(
        {'average_angular_spacing': 3.0, 'point_group_number': 32}).point_group_number == 32
    with pytest.raises(ValueError, match='dictionary'):
        DirectSearch.from_dict(True)
    for spacing in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match='average_angular_spacing'):
            DirectSearch(average_angular_spacing=spacing)
    for group in (0, 33, 1.5, True):
        with pytest.raises(ValueError, match='point_group_number'):
            DirectSearch(3.0, point_group_number=group)
    for extra in ({'seed_search': {'hkl_seeds': [0]}},
                  {'use_quaternion_grid': 'grid.npy'}):
        with pytest.raises(ValueError, match='choose'):
            FindOrientations.from_dict(config | extra)


# ---------------------------------------------------------------------------
# Experiment / HedmExperiment on a synthetic config
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_config(tmp_path):
    """A tiny but complete experiment: one 4x6-pixel panel, three frames."""
    instrument = {
        'beam': {'energy': 80.0,
                 'vector': {'azimuth': 90.0, 'polar_angle': 90.0}},
        'oscillation_stage': {'chi': 0.01, 'translation': [0.0, 0.0, 0.0]},
        'detectors': {
            'p0': {
                'pixels': {'rows': 4, 'columns': 6, 'size': [0.2, 0.2]},
                'transform': {'tilt': [0.0, 0.0, 0.0],
                              'translation': [0.0, 0.0, -100.0]},
            },
        },
    }
    with open(tmp_path / 'instrument.yml', 'w') as f:
        yaml.safe_dump(instrument, f)

    frames = [np.zeros((4, 6), dtype=np.uint16) for _ in range(3)]
    frames[0][1, 2] = 40000
    frames[1][1, 2] = 40000
    frames[2][3, 5] = 7
    _write_frame_cache(tmp_path / 'p0_cache.npz', frames,
                       [[0.0, 120.0], [120.0, 240.0], [240.0, 360.0]])

    config = {
        'analysis_name': 'analysis',
        'multiprocessing': 1,
        'material': {'definitions': 'materials.h5', 'active': 'ruby',
                     'dmin': 1.0, 'tth_width': 0.2},
        'instrument': 'instrument.yml',
        'image_series': {'format': 'frame-cache',
                         'data': [{'file': 'p0_cache.npz', 'panel': 'p0'}]},
        'find_orientations': {
            'orientation_maps': {'threshold': 1, 'eta_step': 5.0},
            'seed_search': {'hkl_seeds': [0],
                            'method': {'label': {'threshold': 1}}},
            'clustering': {'radius': 1.0, 'completeness': 0.5},
        },
    }
    study = {'analysis_name': 'study1',
             'find_orientations': {'orientation_maps': {'eta_step': 10.0},
                                   'clustering': None}}
    path = tmp_path / 'config.yml'
    with open(path, 'w') as f:
        yaml.safe_dump_all([config, study], f, sort_keys=False)
    return path


def test_experiment_parses_synthetic_config(synthetic_config):
    from hexrd.hedm.workflow import _as_experiment

    exp = _as_experiment(synthetic_config)
    assert _as_experiment(exp) is exp
    assert list(exp.detectors) == ['p0']
    assert exp.beam_energy == 80.0
    assert exp.oscillation_stage.chi == 0.01
    assert exp.max_workers == 1
    assert exp.analysis_name == 'analysis'
    assert exp.analysis_dir == str(synthetic_config.parent / 'analysis')
    assert exp.analysis_id == 'analysis_ruby'
    assert exp.active_material.two_theta_width == 0.2
    assert exp.active_material.reset_exclusions is True

    (ims,) = exp.image_series_list
    assert len(ims) == 3
    assert np.isclose(ims.omega[0, 1], np.radians(120.0))

    fo = exp.find_orientations
    assert fo.orientation_maps.eta_step == 5.0
    assert fo.clustering.completeness == 0.5


@pytest.mark.parametrize('bound', [0., .25, 1., 1.6, 2.])
def test_near_field_experiment(synthetic_config, ruby_materials_file, monkeypatch, bound):
    from hexrd.core import rotations
    from hexrd.hedm.grainmap import experiment as nf
    from hexrd.hedm.grainmap.nfutil import gen_trial_exp_data

    def unexpected_grid(instr):
        pytest.fail('the supplied two-theta limit already determines the material cutoff')

    monkeypatch.setattr(nf.instrument, 'max_tth', unexpected_grid)
    grains = np.array([[19, 0.9, 1., 0.2, 0.3, 0.4], [1, 0.4, 0.5, 0.1, 0.1, 0.1],
                       [7, 0.6, 0.8, 0.7, 0.8, 0.9]])
    path = synthetic_config.parent / 'grains.out'
    np.savetxt(path, grains if bound else grains[:1])
    experiment, ids = gen_trial_exp_data(
        path, synthetic_config.parent / 'instrument.yml', ruby_materials_file, 'ruby',
        8., 0.4, 1.5, bound, 1., [(2., 9.)], 4, np.array([0., 0.]),
    )
    assert isinstance(experiment, nf.NearFieldExperiment)
    assert (experiment.nrows, experiment.ncols) == (4, 6)
    assert experiment.plane_data.tThMax == np.radians(8.)
    np.testing.assert_array_equal(experiment.ome_edges, np.arange(5) * (7./4*np.pi/180) + 2*np.pi/180)
    selected = [0, 2] if bound else [0]
    step = np.pi / 180
    angles = np.arange(-int(bound), int(bound) + 1) * step
    offsets = np.column_stack([v.ravel() for v in np.meshgrid(angles, angles, angles)])
    expected = np.concatenate([grains[i, 3:6] + offsets for i in selected])
    np.testing.assert_array_equal(experiment.exp_maps, expected)
    np.testing.assert_array_equal(experiment.rMat_c, rotations.rotMatOfExpMap(expected.T))
    np.testing.assert_array_equal(experiment.source_rows, np.repeat(selected, len(offsets)))
    np.testing.assert_array_equal(ids, grains[experiment.source_rows, 0])
    experiment.row_dilation = 1
    assert pickle.loads(pickle.dumps(experiment)).row_dilation == 1


def test_near_field_packed_simulation(synthetic_config: Path, ruby_materials_file: str) -> None:
    from unittest.mock import Mock, call, patch
    from hexrd.hedm.grainmap import nfutil

    directory = synthetic_config.parent
    instrument = directory / 'instrument.yml'
    geometry = yaml.safe_load(instrument.read_text())
    geometry['detectors']['p0']['pixels'].update(rows=8, columns=25, size=[4., 4.])
    instrument.write_text(yaml.safe_dump(geometry))
    np.savetxt(directory / 'grains.out', [[0, 1., .1, .1, .2, .3]])
    exp, _ = nfutil.gen_trial_exp_data(
        directory / 'grains.out', instrument, ruby_materials_file, 'ruby', 8., .5, 1.5,
        0., 1., [(0., 360.)], 36, [0., 0.],
    )
    grains = np.array([[.1, .2, .3, 0., 0., 0., 1., 1., 1., 0., 0., 0.]])
    path = directory / 'simulated.npy'
    packed = nfutil.get_simulate_diffractions(grains, exp, path)
    voxels = np.array([[0., 0., 0.], [8., 4., 0.], [-8., -4., 0.]])
    confidence = nfutil.test_orientations(packed, exp, voxels, nfutil.ProcessController())
    assert confidence[0, 0] == 1. and np.all(confidence[0, 1:] < confidence[0, 0])

    instrument_model = nfutil.load_instrument(instrument)
    _, _, angles, xy, _ = instrument_model.simulate_rotation_series(
        exp.plane_data, grains, ome_ranges=exp.ome_range, ome_period=exp.ome_period,
    )['p0']
    x, y, frame = np.floor((np.c_[xy[0], angles[0][:, 2]] - exp.base) * exp.inv_deltas).astype(int).T
    expected = np.zeros((exp.nframes, exp.nrows, exp.ncols), dtype=bool)
    expected[frame, y, x] = True
    assert expected.any()
    np.testing.assert_array_equal(packed, np.packbits(expected, axis=-1))
    with patch.object(nfutil, 'simulate_diffractions', side_effect=AssertionError('cache miss')):
        np.testing.assert_array_equal(nfutil.get_simulate_diffractions(grains, exp, path), packed)
    changed = grains.copy()
    changed[:, 3] += 20
    expected_changed = nfutil.simulate_diffractions(changed, exp, nfutil.ProcessController())
    assert not np.array_equal(packed, expected_changed)
    np.testing.assert_array_equal(nfutil.get_simulate_diffractions(changed, exp, path), expected_changed)
    np.testing.assert_array_equal(np.load(path), expected_changed)
    np.save(path, np.zeros_like(packed))
    np.testing.assert_array_equal(nfutil.get_simulate_diffractions(changed, exp, path), expected_changed)
    by_id = {4: grains[0], 9: grains[0]}
    progress = Mock(spec=nfutil.ProgressObserver)
    controller = nfutil.ProcessController(progress_observer=progress)
    from_values = nfutil.simulate_diffractions(by_id.values(), exp, controller)
    np.testing.assert_array_equal(from_values, packed)
    assert progress.method_calls == [
        call.start('simulate diffractions', 2), call.update(1), call.update(2), call.finish()
    ]


@pytest.mark.parametrize('estimate', [False, True])
def test_refine_empty_seeds(synthetic_config: Path, ruby_materials_file: str, estimate: bool) -> None:
    from hexrd.hedm import workflow
    from hexrd.hedm.grain_data import GrainData

    root = synthetic_config.parent
    (root / 'materials.h5').symlink_to(ruby_materials_file)
    doc = next(yaml.safe_load_all(synthetic_config.read_text()))
    doc['fit_grains'] = {'estimate': 'empty.out'} if estimate else {}
    synthetic_config.write_text(yaml.safe_dump(doc))
    exp = HedmExperiment(str(synthetic_config), working_dir=str(root))
    path = root / 'empty.out' if estimate else Path(exp.accepted_orientations_file)
    path.write_text('# No grains passed the cutoff\n')
    with pytest.warns(UserWarning, match='no data'):
        result = workflow.refine(exp)
    assert result is not None and result.quaternions.shape == (0, 4)
    assert GrainData.load(Path(exp.analysis_dir) / 'grains.npz').num_grains == 0


@pytest.mark.parametrize('section, setting', [
    ('omega', {'period': [0]}), ('omega', {'tolerance': -1}), ('eta', {'mask': 90}),
    ('eta', {'tolerance': float('inf')}), ('clustering', {'radius': 0}),
    ('clustering', {'completeness': float('nan')}), ('seed_search', {'method': ['label']}),
    ('orientation_maps', {'threshold': float('nan')}),
])
def test_invalid_indexing_settings(section: str, setting: dict) -> None:
    cfg = {'clustering': {'radius': 1, 'completeness': .9}}
    cfg.setdefault(section, {}).update(setting)
    with pytest.raises(ValueError):
        FindOrientations.from_dict(cfg)


@pytest.mark.parametrize('start_method', ['fork', 'spawn'])
def test_near_field_worker_context(start_method, monkeypatch):
    from argparse import Namespace
    import multiprocessing
    from hexrd.core.transforms import xfcapi
    from hexrd.hedm.grainmap import nfutil

    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f'{start_method} is unavailable on this platform')
    exp = Namespace(
        rMat_d=np.eye(3), rMat_c=np.eye(3)[None], tVec_d=np.array([0., 0., -100.]),
        tVec_s=np.zeros(3), base=np.array([-1., -1., 0.]), inv_deltas=np.array([5., 5., 1.]),
        clip_vals=np.array([10, 10]), bsp=np.array([0., 0.]), distortion=None,
        chi=0., n_grains=1, nframes=2, nrows=10, ncols=10,
        beam_vector=np.array([0., 0., -1.]), eta_vector=np.array([1., 0., 0.]),
    )
    angles = np.array([[.002, 0., 0.1], [.003, 1., 0.2]])
    sample = xfcapi.make_sample_rmat(0., angles[:, 2])
    theta, eta = angles[:, 0] / 2, angles[:, 1]
    lab = np.column_stack((np.cos(theta) * np.cos(eta), np.cos(theta) * np.sin(eta), np.sin(theta)))
    precomp = [(np.einsum('nji,nj->ni', sample, lab), sample)]
    coords = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.], [0., 0., .2], [.1, .2, 0.]])
    images = np.indices((2, 10, 10)).sum(axis=0) % 2
    args = (images, [angles], precomp, coords, exp)
    _, expected = nfutil._grand_loop_inner(*args)
    assert expected.max() > 0
    context = multiprocessing.get_context().get_start_method()
    with nfutil.grand_loop_pool(2, (1, *args), start_method) as pool:
        results = pool.map(nfutil.multiproc_inner_loop, range(len(coords)))
    np.testing.assert_array_equal(np.hstack([values for _, values in results]), expected)
    assert multiprocessing.get_context().get_start_method() == context

    if start_method == 'spawn':
        # The parent rank owns [1, 4). Spawned workers see all five voxels.
        monkeypatch.setattr(nfutil, 'get_offset_size', lambda total: (1, 3))
        monkeypatch.setattr(nfutil, 'evaluate_diffraction_angles', lambda exp, controller: [angles])
        controller = nfutil.ProcessController(nfutil.forgetful_result_handler(),
                                              nfutil.null_progress_observer(), ncpus=2, chunk_size=2)
        local = nfutil.test_orientations(images, exp, coords, controller, start_method)
        np.testing.assert_array_equal(local, expected[:, 1:4])
        serial = nfutil.ProcessController(ncpus=1)
        packed = np.packbits(images.astype('uint8'), axis=2)
        # All unused bits of the last byte are deliberately set.
        packed[:, :, -1] |= 0x3f
        with monkeypatch.context() as patch:
            patch.setattr(np, 'unpackbits', lambda *a, **kw: pytest.fail('expanded packed detector'))
            np.testing.assert_array_equal(nfutil.test_orientations(packed, exp, coords, serial), local)
        with pytest.raises(ValueError, match='image stack'):
            nfutil.test_orientations(images[:, :, :-1], exp, coords, serial)
        with pytest.raises(ValueError, match='chunk size'):
            nfutil.test_orientations(images, exp, coords, nfutil.ProcessController(chunk_size=-1))
        with pytest.raises(ValueError, match='coordinates'):
            nfutil.test_orientations(images, exp, coords[:, :2], serial)

    def shift(xy, offset, *, invert):
        assert invert
        return xy + offset

    exp.distortion = (shift, 10.)
    assert not nfutil._grand_loop_inner(*args)[1].any()
    exp.distortion = Namespace(apply_inverse=lambda xy: xy + 10.)
    assert not nfutil._grand_loop_inner(*args)[1].any()


def test_experiment_study_overlay(synthetic_config):
    base = HedmExperiment(str(synthetic_config))
    assert len(base.studies) == 1
    study = HedmExperiment(str(synthetic_config), study=0)
    # overlaid values change; everything else survives from the base document
    assert study.analysis_name == 'study1'
    assert study.find_orientations.orientation_maps.eta_step == 10.0
    assert study.find_orientations.clustering.radius == 1.0


@pytest.mark.parametrize('style', ['npz', 'fch5'])
def test_experiment_from_objects(synthetic_config, ruby_materials_file, monkeypatch, style):
    from copy import deepcopy
    from hexrd.core.material.material_data import Material
    from hexrd.hedm.find_orientations import build_eta_omega_maps

    source = HedmExperiment(str(synthetic_config))
    instrument, series = source.instrument, source.image_series
    if style == 'fch5':
        from hexrd.core import imageseries
        from hexrd.core.imageseries.omega import OmegaImageSeries

        filename = synthetic_config.parent / 'frames.fch5'
        frames = imageseries.open(str(synthetic_config.parent / 'p0_cache.npz'), 'frame-cache')
        imageseries.write(frames, str(filename), 'frame-cache', style='fch5', threshold=0)
        frames = imageseries.open(str(filename), 'frame-cache', style='fch5')
        series = {'p0': OmegaImageSeries(frames)}

        def no_bulk_load():
            pytest.fail('in-memory series must retain streaming FCH5 access')

        monkeypatch.setattr(frames._adapter, '_load_framelist', no_bulk_load)
    pd = Material('ruby', ruby_materials_file, dmin=1.6, beam_energy=80.)._material.planeData
    pd.exclusions = np.arange(pd.getNhklRef()) % 3 == 0
    exclusions = pd.exclusions.copy()
    config = deepcopy(source.config)
    config.pop('instrument')
    config.pop('image_series')
    config['material'].pop('definitions')
    config['working_dir'] = str(synthetic_config.parent)

    experiment = HedmExperiment.from_objects(instrument, series, pd, config)
    assert experiment.instrument is instrument
    assert experiment.image_series['p0'] is series['p0']
    assert experiment.get_active_material()._material.planeData is pd
    assert experiment.get_materials() == [experiment.get_active_material()]
    assert experiment.get_active_material().name == 'ruby'
    np.testing.assert_array_equal(pd.exclusions, exclusions)
    assert 'definitions' not in config['material']
    assert experiment.analysis_dir == source.analysis_dir
    np.testing.assert_array_equal(
        build_eta_omega_maps(experiment, experiment.get_active_material().plane_data).ring_maps,
        build_eta_omega_maps(source, experiment.get_active_material().plane_data).ring_maps)
    assert source.image_series_list[0]._images is None
    window = experiment.with_images(series, analysis_dir=synthetic_config.parent / 'window')
    assert experiment.analysis_dir == source.analysis_dir
    assert window.analysis_dir.endswith('window')
    assert window.image_series is not experiment.image_series
    assert window.image_series_list is not experiment.image_series_list
    assert window.image_series['p0'] is experiment.image_series['p0']
    assert window.instrument is instrument
    assert window.get_active_material() is experiment.get_active_material()
    assert window.fit_grains is experiment.fit_grains
    monkeypatch.undo()
    restored = pickle.loads(pickle.dumps(window.image_series_list[0]))
    np.testing.assert_array_equal(restored[0].toarray(), csr_array(window.image_series['p0'][0]).toarray())



@pytest.mark.parametrize('new_file_placement', [False, True])
def test_cli_workflow_paths(synthetic_config, tmp_path, monkeypatch, new_file_placement):
    from hexrd.hedm.cli import fit_grains
    from types import SimpleNamespace

    cwd = tmp_path / 'run'
    cwd.mkdir()
    documents = list(yaml.safe_load_all(synthetic_config.read_text()))
    documents[0]['new_file_placement'] = new_file_placement
    synthetic_config.write_text(yaml.safe_dump_all(documents))
    monkeypatch.chdir(cwd)
    # Input files are relative to cwd, just as in master's CLI.
    for name in ('instrument.yml', 'p0_cache.npz'):
        (cwd / name).symlink_to(synthetic_config.parent / name)
    def check_paths(*args, **kwargs):
        experiment = HedmExperiment(*args, **kwargs)
        assert experiment.analysis_dir == str(cwd / 'analysis')
        accepted = (cwd / 'analysis' / 'accepted-orientations-ruby.dat'
                    if new_file_placement else cwd / 'accepted_orientations_analysis_ruby.dat')
        assert experiment.accepted_orientations_file == str(accepted)
        raise KeyboardInterrupt

    monkeypatch.setattr(fit_grains, 'HedmExperiment', check_paths)
    with pytest.raises(KeyboardInterrupt):
        fit_grains.execute(SimpleNamespace(yml=str(synthetic_config), force=False, clean=False), None)


@pytest.mark.parametrize('workers', [1, 2])
def test_map_cancellation_stops_inside_large_frame(synthetic_config, monkeypatch, workers):
    from types import SimpleNamespace
    from hexrd.hedm import eta_omega as fo
    from hexrd.hedm._progress import Dashboard, stage

    experiment = HedmExperiment(str(synthetic_config))
    experiment.max_workers = workers
    series, = experiment.image_series_list
    n = 262145
    chunk = (np.zeros(n, dtype=np.int64), np.ones(n), np.array([0, n, n, n]), np.arange(3))
    monkeypatch.setattr(series, 'pixel_chunks', lambda *args, **kwargs: iter([chunk]))
    monkeypatch.setattr(fo, '_iter_panel_bins', lambda *args: iter([
        (series, (np.zeros(24, dtype=np.int32), np.ones((1, 24), dtype=np.int64),
                  np.ones((1, 72), dtype=bool), None))]))
    plane = SimpleNamespace(unexcluded_hkls=np.array([[1, 1, 1]]),
                            two_thetas=np.array([0.01]), exclusions=np.array([False]))
    dashboard = Dashboard()
    calls = []
    bin_pixels = fo._bin_pixels

    def cancel_after_first_block(*args):
        calls.append(len(args[1]))
        bin_pixels(*args)
        dashboard.cancelled.set()

    monkeypatch.setattr(fo, '_bin_pixels', cancel_after_first_block)
    dashboard.start()
    try:
        with pytest.raises(KeyboardInterrupt), stage('Eta/omega maps'):
            fo.build_eta_omega_maps(experiment, plane)
    finally:
        dashboard.close()
    assert calls == [262144]
    assert dashboard.stages['Eta/omega maps'].status == 'failed'


@pytest.mark.parametrize('repeated_rows', [False, True])
@pytest.mark.parametrize('style', ['npz', 'fch5'])
def test_parallel_maps_preserve_serial_bytes(synthetic_config, monkeypatch, repeated_rows, style):
    import threading
    from types import SimpleNamespace
    from hexrd.hedm import eta_omega as fo

    frames = np.zeros((3, 4, 6))
    frames[:, 1, 2] = [1e16, 1., 2.]
    _write_frame_cache(synthetic_config.parent / 'p0_cache.npz', frames,
                       [[0., 120.], [120., 240.], [240., 360.]])
    experiment = HedmExperiment(str(synthetic_config))
    if style == 'fch5':
        from hexrd.core import imageseries
        from hexrd.hedm.experiment import _AdapterImageSeries

        source = imageseries.open(str(synthetic_config.parent / 'p0_cache.npz'), 'frame-cache')
        cache = synthetic_config.parent / 'frames.fch5'
        imageseries.write(source, str(cache), 'frame-cache', style='fch5', threshold=0)
        experiment.image_series_list = [_AdapterImageSeries('p0', str(cache), 'frame-cache', {'style': 'fch5'})]
        monkeypatch.setattr('hexrd.hedm._images._FCH5_PARALLEL_MIN_PIXELS', 0)
    plane = SimpleNamespace(unexcluded_hkls=np.tile([1, 1, 1], (65, 1)),
                            two_thetas=np.full(65, 0.002), exclusions=np.zeros(65, bool))
    if repeated_rows:
        omega_grid = fo._omega_grid
        monkeypatch.setattr(fo, '_omega_grid', lambda series:
                            (np.zeros(3, dtype=int), *omega_grid(series)[1:]))
    expected = fo.build_eta_omega_maps(experiment, plane)
    threads, last_started = set(), threading.Event()
    histogram_prefix = fo.native._histogramPrefix

    def bin_concurrently(values, *args, **kwargs):
        threads.add(threading.get_ident())
        if not repeated_rows:
            if values.max() == 1e16:
                assert last_started.wait(5), 'completed frames must free worker slots'
            elif values.max() == 2.:
                last_started.set()
        return histogram_prefix(values, *args, **kwargs)

    monkeypatch.setattr(fo.native, '_histogramPrefix', bin_concurrently)
    experiment.max_workers = 2
    if style == 'fch5':
        experiment.image_series_list[0]._max_workers = 2
    actual = fo.build_eta_omega_maps(experiment, plane)
    assert actual.ring_maps.tobytes() == expected.ring_maps.tobytes()
    assert np.nanmax(actual.ring_maps) == (1e16 + 2. if repeated_rows else 1e16)
    if repeated_rows:
        assert threads == {threading.get_ident()}
    else:
        assert len(threads) == 2


@pytest.mark.parametrize('style', ['hdf5', 'fch5'])
def test_registered_image_series_and_metadata_panel(synthetic_config, style, monkeypatch):
    with open(synthetic_config) as stream:
        config = next(yaml.safe_load_all(stream))
    frames = np.zeros((3, 4, 6), dtype=np.uint16)
    frames[:, 1, 2] = 40_000
    omega = np.array([[0., 120.], [120., 240.], [240., 360.]])
    filename = synthetic_config.parent / 'images.h5'
    with h5py.File(filename, 'w') as stream:
        group = stream.create_group('entry')
        group['images'] = frames
        group.attrs['omega'] = omega
        group.attrs['panel'] = 'p0'
    config['image_series'] = {
        'format': 'hdf5',
        'data': [{'file': 'images.h5', 'args': {'path': 'entry'}}],
    }
    if style == 'fch5':
        from hexrd.core import imageseries

        source = imageseries.open(str(filename), 'hdf5', path='entry')
        cache = synthetic_config.parent / 'images.fch5'
        imageseries.write(source, str(cache), 'frame-cache', style='fch5', threshold=0)
        config['image_series'] = {
            'format': 'frame-cache',
            'data': [{'file': cache.name, 'args': {'style': 'fch5'}}],
        }
    with open(synthetic_config, 'w') as stream:
        yaml.safe_dump(config, stream)
    experiment = HedmExperiment(str(synthetic_config))
    (series,) = experiment.image_series_list
    assert series.panel == 'p0'
    assert len(series) == 3
    assert np.array_equal(series.omega, np.radians(omega))
    with monkeypatch.context() as patch:
        if style == 'fch5':
            def no_bulk_load():
                pytest.fail('streaming must not load the complete frame cache')
            patch.setattr(series._series._adapter, '_load_framelist', no_bulk_load)
        chunks = list(series.pixel_chunks(np.arange(3), max_pixels=2))
    assert series._images is None
    if style == 'fch5':
        assert not series._series._adapter._framelist_was_loaded
        assert series._series._adapter._framelist == []
        monkeypatch.setattr('hexrd.hedm._images._FCH5_PARALLEL_MIN_PIXELS', 0)
        series._max_workers = 2
        parallel = list(series.pixel_chunks(np.arange(3), threshold=1.))
        assert sorted(int(chunk[3][0]) for chunk in parallel) == [0, 1, 2]
        for ids, values, offsets, rows in parallel:
            np.testing.assert_array_equal(ids, [8])
            np.testing.assert_array_equal(values, [40_000.])
            np.testing.assert_array_equal(offsets, [0, 1])
        threads = set(threading.enumerate())
        with monkeypatch.context() as patch:
            def cancel():
                raise KeyboardInterrupt
            patch.setattr('hexrd.hedm._progress.check_cancelled', cancel)
            with pytest.raises(KeyboardInterrupt):
                list(series.pixel_chunks(np.arange(3)))
        assert set(threading.enumerate()) <= threads
    assert len(chunks) == 2
    for ids, values, offsets, rows in chunks:
        np.testing.assert_array_equal(ids, np.full(len(rows), 8))
        np.testing.assert_array_equal(values, np.full(len(rows), 40_000.))
        np.testing.assert_array_equal(offsets, np.arange(len(rows) + 1))
    np.testing.assert_array_equal(np.concatenate([chunk[3] for chunk in chunks]), np.arange(3))
    if style == 'fch5':
        with monkeypatch.context() as patch:
            patch.setattr(series._series._adapter, '_load_framelist', no_bulk_load)
            for i in range(len(series)):
                assert experiment.image_series['p0'].get_region(i, ((1, 2), (2, 3))).item() == 40_000
            assert not series._frames
            first = series[0]
            assert np.array_equal(first.toarray(), frames[0])
            assert series[0, 1:2, 2:3].item() == series[0, 1, 2] == 40_000
            assert series._images is None
        first.data[0] = 41_000
        assert series[0, 1, 2] == 41_000
        assert series.images[0] is first
        assert series[:1][0].data[0] == 41_000
    else:
        assert np.array_equal(series[0].toarray(), frames[0])
        assert series[0, 1:2, 2:3].item() == 40_000

    # Explicit null means a shared series, even when metadata names a panel.
    config['image_series']['data'][0]['panel'] = None
    with open(synthetic_config, 'w') as stream:
        yaml.safe_dump(config, stream)
    with pytest.raises(ValueError, match='pixels: roi'):
        HedmExperiment(str(synthetic_config))


@pytest.mark.parametrize('dtype', [np.uint16, np.float64])
@pytest.mark.parametrize('index_dtype', [np.uint16, np.float64])
def test_fch5_filter_coalesces_before_thresholding(tmp_path, dtype, index_dtype):
    from hexrd.hedm.experiment import _fch5_pixels

    indices = np.array([[0, 1], [0, 0], [0, 1], [0, 1]], dtype=index_dtype)
    data = np.array([40000, 5, 40000, 5] if dtype == np.uint16 else [np.nan, 0.5, 1., 1.], dtype=dtype)
    reference = csr_array((data, (indices[:, 0], indices[:, 1])), shape=(1, 2)).tocoo()
    with h5py.File(tmp_path / 'pixels.h5', 'w') as group:
        group['indices'], group['data'] = indices, data[:, None]
        for threshold in (None, 10000.):
            ids, values = _fch5_pixels(group['indices'][:, 0], group['indices'][:, 1],
                                       group['data'][:, 0], (1, 2), threshold)
            keep = np.ones(reference.nnz, bool) if threshold is None else ~(reference.data.astype(float) < threshold)
            np.testing.assert_array_equal(ids, reference.col[keep])
            np.testing.assert_array_equal(values, reference.data[keep])


def test_map_images_use_detector_shape(synthetic_config):
    from types import SimpleNamespace
    from hexrd.hedm.find_orientations import build_eta_omega_maps, _eta_bin_edges

    experiment = HedmExperiment(str(synthetic_config))
    plane = SimpleNamespace(unexcluded_hkls=np.array([[1, 0, 0]]),
                            exclusions=np.array([False]), two_thetas=np.radians([0.1]))
    series = experiment.image_series_list[0]
    frames = [frame.toarray().astype(float) + 1.1 for frame in series.images]
    tth, eta = experiment.instrument.detectors['p0'].pixel_angles()
    mask = (tth >= 0) & (tth <= np.radians(.2))
    edges = _eta_bin_edges(5.)
    expected = np.array([[np.histogram(eta[mask], bins=edges, weights=frame[mask])[0]
                          for frame in frames]])
    expected[:, :, np.histogram(eta[mask], bins=edges)[0] == 0] = np.nan
    frames = [np.pad(frame, ((0, 1), (0, 1)), constant_values=60_000) for frame in frames]
    path = synthetic_config.parent / 'padded.npz'
    _write_frame_cache(path, frames, np.degrees(series.omega))
    config = next(yaml.safe_load_all(synthetic_config.read_text()))
    config['image_series']['data'][0].update(file=str(path), panel=['p0'])
    synthetic_config.write_text(yaml.safe_dump(config))
    experiment = HedmExperiment(str(synthetic_config))
    np.testing.assert_array_equal(build_eta_omega_maps(experiment, plane).ring_maps, expected)
    assert experiment.image_series_list[0]._images is None


def test_grouped_panel_roi_config(synthetic_config):
    with open(synthetic_config) as stream:
        config = next(yaml.safe_load_all(stream))
    instrument_path = synthetic_config.parent / 'instrument.yml'
    with open(instrument_path) as stream:
        instrument = yaml.safe_load(stream)
    original = instrument['detectors'].pop('p0')
    instrument['detectors'] = {
        'left': {**original, 'group': 'p0',
                 'pixels': {'rows': 4, 'columns': 3, 'size': [0.2, 0.2], 'roi': [0, 0]}},
        'right': {**original, 'group': 'p0',
                  'pixels': {'rows': 4, 'columns': 3, 'size': [0.2, 0.2], 'roi': [0, 3]}},
    }
    with open(instrument_path, 'w') as stream:
        yaml.safe_dump(instrument, stream)
    experiment = HedmExperiment(str(synthetic_config))
    left, right = experiment.image_series_list
    assert [left.panel, right.panel] == ['left', 'right']
    assert left._parent is right._parent
    assert left.images[0].toarray()[1, 2] == 40_000
    assert not right.images[0].nnz


@pytest.mark.parametrize('panel', [None, 'physical-panel'])
def test_shared_image_series_requires_explicit_roi(synthetic_config, panel):
    with open(synthetic_config) as stream:
        config = next(yaml.safe_load_all(stream))
    config['image_series']['data'][0]['panel'] = panel
    with open(synthetic_config, 'w') as stream:
        yaml.safe_dump(config, stream)
    instrument_path = synthetic_config.parent / 'instrument.yml'
    with open(instrument_path) as stream:
        instrument = yaml.safe_load(stream)
    instrument['detectors']['p0']['group'] = 'physical-panel'
    with open(instrument_path, 'w') as stream:
        yaml.safe_dump(instrument, stream)
    with pytest.raises(ValueError, match='pixels: roi'):
        HedmExperiment(str(synthetic_config))
    instrument['detectors']['p0']['pixels']['roi'] = [0, 0]
    with open(instrument_path, 'w') as stream:
        yaml.safe_dump(instrument, stream)
    (series,) = HedmExperiment(str(synthetic_config)).image_series_list
    assert series[0, 1:2, 2:3].item() == 40_000


def test_eta_ome_maps_file_paths(synthetic_config, tmp_path):
    exp = HedmExperiment(str(synthetic_config))
    assert exp.eta_ome_maps_file == os.path.join(
        str(tmp_path), f'{exp.analysis_name}_ruby_eta-ome_maps.npz')

    exp.config['find_orientations']['orientation_maps']['file'] = 'my_maps.npz'
    relative = HedmExperiment.__new__(HedmExperiment)
    relative.__dict__.update(exp.__dict__)
    relative.find_orientations = FindOrientations.from_dict(
        exp.config['find_orientations'])
    assert relative.eta_ome_maps_file == str(tmp_path / 'my_maps.npz')

    path = str(tmp_path / 'absolute_maps.npz')
    exp.config['find_orientations']['orientation_maps']['file'] = path
    absolute = HedmExperiment.__new__(HedmExperiment)
    absolute.__dict__.update(exp.__dict__)
    absolute.find_orientations = FindOrientations.from_dict(
        exp.config['find_orientations'])
    assert absolute.eta_ome_maps_file == path


def test_quaternion_grid_file_paths(synthetic_config, tmp_path):
    exp = HedmExperiment(str(synthetic_config))
    assert exp.quaternion_grid_file is None

    exp.config['find_orientations']['use_quaternion_grid'] = 'grid.npy'
    relative = HedmExperiment.__new__(HedmExperiment)
    relative.__dict__.update(exp.__dict__)
    relative.find_orientations = FindOrientations.from_dict(
        exp.config['find_orientations'])
    assert relative.quaternion_grid_file == str(tmp_path / 'grid.npy')


# ---------------------------------------------------------------------------
# the material bridge, on the ruby materials file
# ---------------------------------------------------------------------------
@pytest.fixture
def ruby_materials_file(example_repo_path):
    return str(example_repo_path / 'NIST_ruby' / 'single_GE' / 'include'
               / 'materials.h5')


def test_load_materials(ruby_materials_file):
    from hexrd.core.material.material_data import Material, load_materials

    materials = load_materials(ruby_materials_file, dmin=1.6, beam_energy=80.725)
    assert 'ruby' in materials
    ruby = materials['ruby']
    assert isinstance(ruby, Material)
    assert ruby.plane_data.laue_group == 'd3d'
    assert ruby.plane_data.point_group_number == 20

    # an open h5py group works the same as a path
    with h5py.File(ruby_materials_file, 'r') as f:
        from_group = load_materials(f, dmin=1.6, beam_energy=80.725)
    assert list(from_group) == list(materials)
    assert np.array_equal(from_group['ruby'].plane_data.hkls,
                          ruby.plane_data.hkls)


def test_material_bridge_parameters(ruby_materials_file):
    from dataclasses import replace
    from hexrd.core.material.material_data import Material

    loose = Material('ruby', ruby_materials_file, dmin=1.6, beam_energy=80.725)
    assert replace(loose.plane_data, strain_magnitude=None).strain_magnitude is None
    tight = Material('ruby', ruby_materials_file, dmin=1.0, beam_energy=80.725)
    # a smaller dmin admits more reflections
    assert len(tight.plane_data.unexcluded_hkls) > len(loose.plane_data.unexcluded_hkls)

    softer = Material('ruby', ruby_materials_file, dmin=1.6, beam_energy=40.0)
    # wavelength scales inversely with the beam energy
    assert np.isclose(softer.plane_data.wavelength,
                      loose.plane_data.wavelength * 80.725 / 40.0, rtol=1e-6)

    # per-reflection symmetry data is consistent
    pd = loose.plane_data
    assert len(pd.symm_hkls) == len(pd.unexcluded_hkls)
    for symm, hkl in zip(pd.symm_hkls, pd.unexcluded_hkls):
        assert symm.shape[0] == 3
        assert any(np.array_equal(col, hkl) for col in symm.T)


def test_material_exclusions_match_master(synthetic_config, ruby_materials_file):
    from copy import deepcopy
    from hexrd.core.config.root import RootConfig

    base = next(yaml.safe_load_all(synthetic_config.read_text()))
    base['working_dir'] = str(synthetic_config.parent)
    base['material']['definitions'] = ruby_materials_file
    for selection in (
        None,
        {'sfacmin': 0.5}, {'dmax': 1.2}, {'tthmin': 0.1}, {'tthmax': 0.1},
        {'sfacmax': 0.5}, {'pintmin': 0.1}, {'pintmax': 0.1},
        {'min_sfac_ratio': 0.5}, {'min_sfac_ratio': 0.9, 'sfacmin': 0.1},
        {'min_sfac_ratio': 0.9, 'sfacmin': None},
        {'dmax': 1.5, 'tthmin': 0.05, 'tthmax': 0.14,
         'sfacmin': 0.01, 'sfacmax': 0.9, 'pintmin': 0.01, 'pintmax': 0.9},
    ):
        config = deepcopy(base)
        if selection is None:
            config['material'].pop('dmin')
        else:
            config['material'].update(selection)
        synthetic_config.write_text(yaml.safe_dump(config))
        expected = RootConfig(config).material.plane_data
        actual = HedmExperiment(str(synthetic_config)).get_active_material().plane_data
        np.testing.assert_array_equal(actual.exclusions, expected.exclusions, err_msg=str(selection))
        np.testing.assert_array_equal(actual.unexcluded_hkls, expected.hkls.T, err_msg=str(selection))


@pytest.mark.parametrize('with_dmin', [False, True])
def test_experiment_preserves_saved_material_selection(
        synthetic_config, ruby_materials_file, with_dmin):
    from hexrd.core.material.material_data import Material

    saved = Material('ruby', ruby_materials_file, dmin=1.6,
                     beam_energy=80.0)._material
    saved.planeData.exclusions = np.arange(saved.planeData.getNhklRef()) % 3 == 0
    saved.dump_material(str(synthetic_config.parent/'materials.h5'))
    documents = list(yaml.safe_load_all(synthetic_config.read_text()))
    documents[0]['material'].update(reset_exclusions=False, dmin=0.35,
                                     min_sfac_ratio=0.99, sfacmin=1.0, dmax=0.1,
                                     tthmax=0.01, sfacmax=0.0, pintmin=1.0, pintmax=0.0)
    if not with_dmin:
        documents[0]['material'].pop('dmin')
    synthetic_config.write_text(yaml.safe_dump_all(documents))

    experiment = HedmExperiment(str(synthetic_config))
    actual = experiment.get_active_material().plane_data
    assert experiment.active_material.reset_exclusions is False
    assert len(actual.hkls) == saved.planeData.getNhklRef()
    np.testing.assert_array_equal(actual.exclusions, saved.planeData.exclusions)
    np.testing.assert_array_equal(actual.unexcluded_hkls, saved.planeData.hkls.T)

    # Recover automatically from maps built while saved exclusions were ignored.
    from hexrd.hedm.find_orientations import (
        EtaOmegaMaps, load_or_build_eta_omega_maps,
    )
    os.makedirs(experiment.analysis_dir, exist_ok=True)
    edges = np.array([-np.pi, np.pi])
    stale = EtaOmegaMaps(np.zeros((1, 1, 1)), edges, edges, np.array([0.]),
                         edges, np.array([[0., 1.]]),
                         np.array([len(actual.unexcluded_hkls)]), 2*np.pi)
    np.savez(experiment.eta_ome_maps_file, ring_maps=stale.ring_maps,
             eta_edges=edges, omega_edges=edges, omegas=stale.omegas,
             omega_period=edges, two_theta_ranges=stale.two_theta_ranges,
             ring_ids=stale.ring_ids, eta_step=stale.eta_step)
    maps = load_or_build_eta_omega_maps(experiment, actual)
    np.testing.assert_array_equal(maps.ring_ids, np.arange(len(actual.unexcluded_hkls)))


def test_automatic_maps_follow_mask_policy(synthetic_config: Path, ruby_materials_file: str) -> None:
    from hexrd.core.material.material_data import Material
    from hexrd.hedm.eta_omega import load_or_build_eta_omega_maps

    experiment = HedmExperiment(str(synthetic_config))
    plane = Material('ruby', ruby_materials_file, dmin=1.6, beam_energy=80.).plane_data
    options = experiment.config['find_orientations']['orientation_maps']
    for policy in ('exclude', 'zero', 'zero', 'exclude'):
        options['masked_eta_bins'] = policy
        maps = load_or_build_eta_omega_maps(experiment, plane)
        assert (maps.masked_eta_bins or 'exclude') == policy
        with np.load(experiment.eta_ome_maps_file) as archive:
            assert ('masked_eta_bins' in archive.files) == (policy == 'zero')


def test_near_field_confidence_excludes_unobserved_angles_and_remaps_all_trials():
    from hexrd.hedm.grainmap import nfutil

    frames = np.array([[[1, 0]], [[0, 1]]], dtype=np.uint8)
    xy = np.array([[0., 0.], [1., 0.], [1., 0.], [1., 0.], [0., 0.]])
    omega = np.array([.5, 1.5, -.1, 2., np.nan])
    value = nfutil._quant_and_clip_confidence(xy, omega, frames, np.zeros(3), np.ones(3),
                                              np.array([2, 1]), np.zeros(2))
    assert value == 1.
    confidence = np.array([[.8, .1, .2], [.3, .9, .2]])
    ids, scores = nfutil.process_raw_confidence(confidence, id_remap=[19, 7], min_thresh=.25)
    np.testing.assert_array_equal(ids, [19, 7, -1])
    np.testing.assert_array_equal(scores, [.8, .9, .2])
    with pytest.raises(ValueError, match='every trial'):
        nfutil.process_raw_confidence(confidence, id_remap=[19])


def test_mpi_voxel_partition_and_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock
    from hexrd.hedm.grainmap import nfutil

    monkeypatch.setattr(nfutil, 'USE_MPI', True)
    monkeypatch.setattr(nfutil, 'world_size', 4, raising=False)
    expected = np.arange(14.).reshape(2, 7)
    shards = []
    for rank in range(4):
        monkeypatch.setattr(nfutil, 'rank', rank)
        start, count = nfutil.get_offset_size(7)
        assert count in (1, 2)
        shards.append(expected[:, start:start + count])

    def gather(send, receive, root):
        dst, counts = receive
        np.testing.assert_array_equal(send, shards[root].T)
        np.testing.assert_array_equal(counts, [s.size for s in shards])
        dst[:] = np.concatenate([s.T for s in shards])

    monkeypatch.setattr(nfutil, 'rank', 0)
    monkeypatch.setattr(nfutil, 'comm', Mock(Gatherv=gather), raising=False)
    result = nfutil.gather_confidence(nfutil.ProcessController(), shards[0], 2, 7)
    np.testing.assert_array_equal(result, expected)


def test_near_field_ties_are_between_physical_grains() -> None:
    from hexrd.hedm.grainmap.nfutil import process_raw_confidence

    scores = np.array([[1., .9, .1], [1., .9, .2], [1., .1, .2]])
    ids = np.array([19, 19, 7], dtype=np.uint16)
    for order in ([0, 1, 2], [2, 1, 0]):
        labels, peak = process_raw_confidence(scores[order], (1, 3), ids[order], min_thresh=.2)
        np.testing.assert_array_equal(labels, [[-1, 19, -1]])
        np.testing.assert_array_equal(peak, [[1., .9, .2]])
        legacy, _ = process_raw_confidence(scores[order], id_remap=ids[order], allow_ties=True)
        assert legacy[0] == ids[order[0]]
    with pytest.raises(ValueError, match='threshold'):
        process_raw_confidence(scores, min_thresh=np.nan)


@pytest.mark.parametrize('style', ['yaml', 'hdf5'])
@pytest.mark.parametrize('multiple_beams', [False, True])
def test_calibration_round_trip_preserves_angular_frame(synthetic_config, tmp_path, style, multiple_beams):
    from hexrd.core.instrument import HEDMInstrument
    from hexrd.hedm.experiment import HedmExperiment

    path = tmp_path / 'instrument.yml'
    geometry = yaml.safe_load(path.read_text())
    if multiple_beams:
        geometry['beam'] = {k: {'energy': energy, 'vector': {'azimuth': az, 'polar_angle': 90.}}
                            for k, energy, az in [('A', 70., 90.), ('B', 90., 80.)]}
        path.write_text(yaml.safe_dump(geometry))
        with pytest.raises(ValueError, match='active_beam'):
            HedmExperiment(str(synthetic_config))
    instrument = HEDMInstrument(instrument_config=geometry, active_beam_name='B' if multiple_beams else None)
    with pytest.raises(ValueError, match='unit vector'):
        instrument.eta_vector = [0., np.nan, 0.]
    instrument.eta_vector = [0., 1., 0.]
    target = tmp_path / ('calibration.yml' if style == 'yaml' else 'calibration.hexrd')
    instrument.write_config(file=str(target), style=style)
    config = next(yaml.safe_load_all(synthetic_config.read_text()))
    config['instrument'] = str(target)
    synthetic_config.write_text(yaml.safe_dump(config))
    experiment = HedmExperiment(str(synthetic_config))
    np.testing.assert_array_equal(experiment.eta_vector, instrument.eta_vector)
    assert experiment.instrument.active_beam_name == instrument.active_beam_name
    assert experiment.beam.energy == instrument.beam_energy
    np.testing.assert_allclose(experiment.beam.vector, instrument.beam_vector)
    xy = np.array([[.2, .4]])
    expected, _ = instrument.detectors['p0'].cart_to_angles(xy)
    observed, _ = experiment.instrument.detectors['p0'].cart_to_angles(xy)
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-14)


def test_named_panel_applies_its_roi_to_both_workflows(synthetic_config):
    path = synthetic_config.parent / 'instrument.yml'
    geometry = yaml.safe_load(path.read_text())
    geometry['detectors']['p0']['pixels'].update(rows=2, columns=3, roi=[1, 2])
    path.write_text(yaml.safe_dump(geometry))
    experiment = HedmExperiment(str(synthetic_config))
    view, = experiment.image_series_list
    expected = view._parent[0][1:3, 2:5].toarray()
    np.testing.assert_array_equal(view[0].toarray(), expected)
    np.testing.assert_array_equal(experiment.image_series['p0'][0].toarray(), expected)
    geometry['detectors']['p0']['pixels']['roi'] = [3, 4]
    path.write_text(yaml.safe_dump(geometry))
    with pytest.raises(ValueError, match='exceeds image shape'):
        HedmExperiment(str(synthetic_config))


def test_automatic_map_checks_inputs_and_filters_clean_and_cached(synthetic_config, ruby_materials_file):
    from hexrd.core.material.material_data import Material
    from hexrd.hedm.eta_omega import load_or_build_eta_omega_maps

    experiment = HedmExperiment(str(synthetic_config))
    planes = Material('ruby', ruby_materials_file, dmin=1.6, beam_energy=80.).plane_data
    # Put a synthetic ring over the small panel so changing the threshold changes measured counts.
    planes.two_thetas[:] = 0
    options = experiment.config['find_orientations']['orientation_maps']
    options.update(threshold=0, filter_maps=True)
    filtered = load_or_build_eta_omega_maps(experiment, planes, clean=True)
    with np.load(experiment.eta_ome_maps_file) as archive:
        raw = archive['dataStore']
    np.testing.assert_array_equal(filtered.ring_maps, raw - np.nanmedian(raw, axis=1, keepdims=True))
    assert np.any(np.nan_to_num(raw) != np.nan_to_num(filtered.ring_maps))
    cached = load_or_build_eta_omega_maps(experiment, planes)
    np.testing.assert_array_equal(cached.ring_maps, filtered.ring_maps)
    options.update(threshold=1e12, filter_maps=False)
    updated = load_or_build_eta_omega_maps(experiment, planes)
    assert np.nanmax(updated.ring_maps) == 0
    np.testing.assert_array_equal(np.isnan(updated.ring_maps), np.isnan(raw))


def test_staged_map_builder_rejects_nonplanar_panels(synthetic_config: Path) -> None:
    from hexrd.core.material import Material
    from hexrd.core.material.material_data import PlaneData
    from hexrd.hedm.find_orientations import build_eta_omega_maps, find_orientations

    experiment = HedmExperiment(str(synthetic_config))
    experiment._instrument_config['detectors']['p0']['detector_type'] = 'cylindrical'
    plane_data = PlaneData.from_plane_data(Material('test').planeData)
    with pytest.raises(NotImplementedError, match="'cylindrical'"):
        find_orientations(experiment)
    with pytest.raises(NotImplementedError, match="'cylindrical'"):
        build_eta_omega_maps(experiment, plane_data)
