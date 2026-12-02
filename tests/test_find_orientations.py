"""Regression coverage for the find-orientations launch-config workflow."""
from dataclasses import replace
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import numba
import numpy as np
import pytest
import yaml

from hexrd.core.experiment import Detector, ImageSeries
from hexrd.core.extensions import transforms as native
from hexrd.core.material.material_data import PlaneData, load_plane_data_cached
from hexrd.core.utils.npz import _NpzReader
from hexrd.hedm.experiment import HedmExperiment, Omega, SeedSearch
from hexrd.hedm.find_orientations import (
    _cached_panel_bin_data, _hit_status_maps, _load_or_generate_fibers, _pack_hit_status,
    _resolve_active_rings,
    find_orientations,
)

LAUE_GROUPS = ('Ci', 'C2h', 'D2h', 'C4h', 'D4h', 'C3i', 'D3d', 'C6h', 'D6h', 'Th', 'Oh')


def test_dbscan_shared_border_uses_first_core_cluster() -> None:
    from hexrd.hedm.find_orientations import _dbscan

    points = np.array([0., 1., -1., 1.9, -1.9, 1.9, -1.9, 1.9, -1.9, 5.])
    # Zero touches both clusters but lacks enough neighbors to connect them.
    labels = _dbscan(points[:, None], eps=1., min_samples=4)
    np.testing.assert_array_equal(labels, [0, 0, 1, 0, 1, 0, 1, 0, 1, -1])


def test_result_validation_preserves_array_storage():
    from dataclasses import replace
    from pydantic import ValidationError
    from hexrd.hedm.find_orientations import FindOrientationsResult

    quats = np.arange(24.).reshape(4, 6)[:, ::2]
    scores = np.ones(3)
    result = FindOrientationsResult(quats, quats, scores)
    assert result.grain_orientations is result.test_orientations is quats
    assert result.completeness is scores
    assert replace(result).test_orientations is quats
    with pytest.raises(ValidationError, match='completeness'):
        replace(result, completeness='invalid')


@pytest.fixture(params=['file', 'objects'])
def multiruby_experiment(example_repo_path, tmp_path, request):
    include = example_repo_path / 'NIST_ruby/multiruby_dexelas/include'
    config = next(yaml.safe_load_all((include / 'mruby_config_composite.yml').read_text()))
    config.update(working_dir=str(include), analysis_name=str(tmp_path / 'analysis'),
                  multiprocessing=1)
    filename = tmp_path / 'config.yml'
    filename.write_text(yaml.safe_dump(config))
    experiment = HedmExperiment(str(filename))
    if request.param == 'objects':
        experiment = HedmExperiment.from_objects(
            experiment.instrument, experiment.image_series,
            experiment.get_active_material()._material.planeData, config)
    return experiment


def test_scoring_uses_map_omega_period(multiruby_experiment: HedmExperiment) -> None:
    from hexrd.hedm.find_orientations import _load_eta_omega_maps, score_orientations

    experiment = multiruby_experiment
    results = Path(experiment.config['working_dir']).parent / 'results'
    name = 'results_mruby_composite_hexrd06_py27_ruby'
    plane_data = experiment.get_active_material().plane_data
    maps = _load_eta_omega_maps(
        str(results / f'{name}_eta-ome_maps.npz'), plane_data,
        experiment.active_material.two_theta_width)
    quats = np.loadtxt(results / f'accepted_orientations_{name}.dat', ndmin=2).T
    experiment.find_orientations = replace(
        experiment.find_orientations, omega=replace(
            experiment.find_orientations.omega, period=np.radians([-180., 180.])))

    # Each half of this nearly 0..360-degree scan must contribute to scoring.
    original = maps.ring_maps.copy()
    settings = experiment.find_orientations
    first_half = (maps.omega_edges[0], maps.omega_edges[len(maps.omegas) // 2])
    for i, half in enumerate(np.array_split(np.arange(len(maps.omegas)), 2)):
        experiment.find_orientations = settings
        maps.ring_maps = original.copy()
        maps.ring_maps[:, half] = 0
        scores = score_orientations(experiment, plane_data, maps, quats)
        np.testing.assert_allclose(scores, 0.5, atol=0.01)
        experiment.find_orientations = replace(settings, omega=replace(settings.omega, scoring_range=first_half))
        restricted = score_orientations(experiment, plane_data, maps, quats)
        np.testing.assert_allclose(restricted, i, atol=0.01)


@pytest.fixture(scope='module')
def multiruby_polar_reference(example_repo_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the independent full-scan histogram once for both input formats."""
    from hexrd.core import imageseries
    from hexrd.core.imageseries.omega import OmegaImageSeries

    include = example_repo_path / 'NIST_ruby/multiruby_dexelas/include'
    experiment = HedmExperiment(str(include / 'mruby_config_composite.yml'),
                                working_dir=str(include), load_images=False)
    experiment.max_workers = min(4, os.cpu_count() or 1)
    plane_data = experiment.get_active_material()._material.planeData
    settings = experiment.config['find_orientations']['orientation_maps']
    images = experiment.config['image_series']
    series = {spec['panel']: OmegaImageSeries(imageseries.open(
        str(include / spec['file']), images['format'], **spec['args'])) for spec in images['data']}
    reference, eta_edges = experiment.instrument.extract_polar_maps(
        plane_data, series,
        active_hkls=plane_data.getHKLID(settings['active_hkls'], master=True),
        threshold=settings['threshold'],
        tth_tol=experiment.active_material.two_theta_width)
    expected = np.zeros_like(next(iter(reference.values())))
    covered = np.zeros(expected.shape, dtype=bool)
    for panel in reference.values():
        measured = ~np.isnan(panel)
        np.add(expected, panel, out=expected, where=measured)
        covered |= measured
    expected[~covered] = np.nan
    expected.flags.writeable = eta_edges.flags.writeable = False
    return expected, eta_edges


def test_generate_eta_ome_maps(multiruby_experiment, multiruby_polar_reference):
    from hexrd.hedm.find_orientations import build_eta_omega_maps

    experiment = multiruby_experiment
    maps = build_eta_omega_maps(experiment, experiment.get_active_material().plane_data)
    expected, eta_edges = multiruby_polar_reference
    np.testing.assert_array_equal(maps.ring_maps, expected)
    np.testing.assert_array_equal(maps.eta_edges, eta_edges)

    # Angular grids are independent of the archive's older calibration.
    include = Path(experiment.config['working_dir'])
    with np.load(include.parent / 'results' /
                 'results_mruby_composite_hexrd06_py27_ruby_eta-ome_maps.npz') as ref:
        for actual, key in ((maps.eta_edges, 'etaEdges'),
                            (maps.omegas, 'omegas'), (maps.omega_edges, 'omeEdges')):
            np.testing.assert_array_equal(actual, ref[key])
        np.testing.assert_allclose(maps.eta_edges[:-1] + maps.eta_step / 2,
                                   ref['etas'], rtol=0, atol=1e-14)


def test_find_orientations(multiruby_experiment):
    from hexrd.core.rotations import misorientation

    experiment = multiruby_experiment
    results = Path(experiment.config['working_dir']).parent / 'results'
    name = 'results_mruby_composite_hexrd06_py27_ruby'
    experiment.find_orientations = replace(
        experiment.find_orientations,
        orientation_maps=replace(experiment.find_orientations.orientation_maps,
                                 file=str(results / f'{name}_eta-ome_maps.npz')))
    actual = find_orientations(experiment).grain_orientations
    expected = np.loadtxt(results / f'accepted_orientations_{name}.dat', ndmin=2).T
    assert actual.shape == expected.shape
    for quat in actual.T:
        angles, _ = misorientation(quat[:, None], expected)
        assert angles.min() <= np.radians(0.05)


def test_grid_sampler_preserves_legacy_order():
    from hexrd.core import constants
    from hexrd.hedm.sampleOrientations.conversions import cu2ro, ro2qu
    from hexrd.hedm.sampleOrientations.rfz import insideFZ
    from hexrd.hedm.sampleOrientations.sampleRFZ import _sample, _layers

    n = 3
    half = constants.cuA_2
    delta = half / n
    for group in (1, 3, 9, 16, 20, 27, 28, 32):
        for shift in (0., 0.5):
            expected = []
            for i in range(-n, n + 1):
                for j in range(-n, n + 1):
                    for k in range(-n, n + 1):
                        cube = (np.array([i, j, k]) + shift) * delta
                        if np.max(np.abs(cube)) <= half:
                            rod = cu2ro(cube)
                            if insideFZ(rod, group):
                                expected.append(ro2qu(rod))
            np.testing.assert_array_equal(
                _sample(group, n, delta, shift, half), np.array(expected).reshape(-1, 4))
    n = 64
    # An unpaired slab traversal includes each signed x coordinate independently.
    expected = []
    for i in range(-n, n + 1, 4):
        values, _, counts = _layers(32, n, half/n, 0., half, i, min(i+4, n+1), False)
        expected.extend(v[:count].copy() for v, count in zip(values, counts))
    assert _sample(32, n, half/n, 0., half).tobytes() == np.concatenate(expected).tobytes()


def test_cancelled_map_write_preserves_existing_archive(tmp_path, monkeypatch):
    from hexrd.hedm import find_orientations as fo
    from hexrd.hedm._progress import Dashboard

    path = tmp_path / 'maps.npz'
    path.write_bytes(b'existing archive')
    plane = SimpleNamespace(lattice_parameters=[3., 3., 3., 90., 90., 90.],
                            laue_group='Oh', wavelength=0.1, strain_magnitude=0.,
                            master_hkl_ids=np.array([0]), hkls=np.array([[1, 1, 1]]),
                            exclusions=np.array([False]))
    maps = SimpleNamespace(ring_maps=np.ones((1, 1, 1)), eta_edges=np.array([0., 1.]), masked_eta_bins=None,
                           ring_ids=np.array([0]), omegas=np.array([0.]), omega_edges=np.array([0., 1.]))
    dashboard = Dashboard()

    def cancel_during_write(stream, **arrays):
        stream.write(b'partial archive')
        dashboard.cancelled.set()
        stream.write(b'must not be written')

    monkeypatch.setattr(fo.np, 'savez_compressed', cancel_during_write)
    dashboard.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            fo._save_eta_omega_maps(maps, str(path), plane, 1.)
    finally:
        dashboard.close()
    assert path.read_bytes() == b'existing archive'
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('failure', [None, 'map', 'clustering', 'archive'])
def test_publish_index_after_concurrent_writers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                failure: str | None) -> None:
    from threading import Event
    from hexrd.hedm import eta_omega, find_orientations as fo, workflow

    output = tmp_path / 'results'
    output.mkdir()
    archive, grains, accepted = (output / name for name in ('scores.npz', 'grains.out', 'accepted.dat'))
    for path in (archive, grains, accepted):
        path.write_bytes(b'previous run')
    experiment = SimpleNamespace(analysis_dir=str(output), scored_orientations_file=archive,
        accepted_orientations_file=accepted, max_workers=2, active_material=SimpleNamespace(dmin=1.),
        find_orientations=SimpleNamespace(direct_search=None, orientation_maps=SimpleNamespace(
            eta_step=1., filter_maps=False, file=None, filter_fwhm=None)),
        eta_ome_maps_file=str(tmp_path / 'map.npz'), quaternion_grid_file=None, image_series_list=[])
    q = np.array([[1., 0., 0., 0.]]).T
    scores = np.array([.95])
    for name in ('_validate_planar_detectors', 'load_plane_data'):
        monkeypatch.setattr(fo, name, lambda *a, **k: None)
    monkeypatch.setattr(eta_omega, 'build_eta_omega_maps', lambda *a: SimpleNamespace(
        ring_maps=scores, eta_edges=np.linspace(-np.pi, np.pi, 361)))
    monkeypatch.setattr(fo, 'generate_trial_orientations', lambda *a: q)
    monkeypatch.setattr(fo, 'select_min_samples', lambda *a: 1)
    saving_map, scoring, writing, clustering = (Event() for _ in range(4))
    save = fo._save_scores

    def write_map(maps, path, *args) -> None:
        saving_map.set()
        assert scoring.wait(5)
        if failure == 'map':
            raise OSError('map')
        Path(path).write_bytes(b'map')

    def score(*args) -> np.ndarray:
        scoring.set()
        assert saving_map.wait(5)
        return scores

    def write(path: Path, trials: np.ndarray, values: np.ndarray) -> None:
        writing.set()
        assert clustering.wait(5)
        if failure == 'archive':
            raise OSError('archive')
        save(path, trials, values)

    def cluster(*args, **kwargs) -> np.ndarray:
        clustering.set()
        assert writing.wait(5)
        assert archive.read_bytes() == b'previous run'
        if failure == 'clustering':
            raise ValueError('clustering')
        return q

    monkeypatch.setattr(fo, '_save_scores', write)
    monkeypatch.setattr(fo, 'cluster_grains', cluster)
    monkeypatch.setattr(eta_omega, '_save_eta_omega_maps', write_map)
    monkeypatch.setattr(fo, 'score_orientations', score)
    if failure:
        with pytest.raises((OSError, ValueError), match=failure):
            workflow.index(experiment, clean=True)
        assert all(p.read_bytes() == b'previous run' for p in (archive, grains, accepted))
    else:
        workflow.index(experiment, clean=True)
        with np.load(archive) as saved:
            np.testing.assert_array_equal(saved['test_quaternions'], q)
            np.testing.assert_array_equal(saved['score'], scores)
        np.testing.assert_array_equal(np.loadtxt(accepted), q[:, 0])
        assert np.loadtxt(grains).shape == (21,)
    assert set(output.iterdir()) == {archive, grains, accepted}


@pytest.fixture(autouse=True)
def isolate_workflow_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))


@pytest.mark.parametrize('kind', ['default', 'special'])
def test_all_point_groups_against_exhaustive_cubochoric_grid(kind: str) -> None:
    from itertools import product
    from hexrd.hedm.sampleOrientations import sampleRFZ
    from hexrd.hedm.sampleOrientations.conversions import cu2ro, ro2qu
    from hexrd.hedm.sampleOrientations.rfz import insideFZ

    sampler = sampleRFZ(1, kind, 45.)
    edges = (np.arange(-sampler.cubN, sampler.cubN + 1) + sampler.shift) * sampler.delta
    rods = [cu2ro(np.asarray(xyz)) for xyz in product(edges, repeat=3) if max(map(abs, xyz)) <= sampler.ap_2]
    for group in range(1, 33):
        sampler.pgnum = group
        expected = np.asarray([ro2qu(r) for r in rods if insideFZ(r, group)]).reshape(-1, 4)
        np.testing.assert_allclose(sampler.orientations, expected, rtol=0, atol=2e-15)
    saved = sampler.orientations
    for name, value in [('pgnum', 0), ('pgnum', 33), ('avg_ang_spacing', .02), ('avg_ang_spacing', 300.)]:
        with pytest.raises(ValueError):
            setattr(sampler, name, value)
        assert sampler.orientations is saved and sampler.pgnum == 32 and sampler.avg_ang_spacing == 45.


def test_fundamental_zones_against_crystal_rotations() -> None:
    from scipy.spatial.transform import Rotation
    from hexrd.hedm.sampleOrientations.rfz import insideFZ

    rotations = Rotation.random(400, random_state=628)
    vectors = rotations.as_rotvec()
    angle = rotations.magnitude()
    rods = np.column_stack((vectors / angle[:, None], np.tan(angle / 2)))
    # In the identity zone no crystal-equivalent pose is closer to the identity.
    groups = (['C1']*2 + ['C2']*3 + ['D2']*3 + ['C4']*3 + ['D4']*4 + ['C3']*2 +
              ['D3']*3 + ['C6']*3 + ['D6']*4 + ['T', 'T', 'O', 'T', 'O'])
    for group, name in enumerate(groups, 1):
        symmetry = Rotation.create_group(name, axis='Y' if name == 'C2' else 'Z')
        distances = np.stack([(rotations * op).magnitude() for op in symmetry])
        expected = angle <= distances.min(axis=0) + 1e-13
        assert expected.any()
        np.testing.assert_array_equal([insideFZ(rod, group) for rod in rods], expected, err_msg=f'group {group}')


def test_direct_grid_matches_fundamental_zone_sampler():
    from hexrd.hedm.experiment import DirectSearch
    from hexrd.hedm.find_orientations import generate_orientation_grid
    from hexrd.hedm.sampleOrientations import sampleRFZ

    previous_threads = numba.get_num_threads()
    try:
        for group in (1, 20, 32):
            experiment = SimpleNamespace(max_workers=1, find_orientations=SimpleNamespace(
                direct_search=DirectSearch(30.0)))
            plane = SimpleNamespace(point_group_number=group)
            actual = generate_orientation_grid(experiment, plane)
            expected = sampleRFZ(group, average_angular_spacing=30.0).orientations.T
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(np.linalg.norm(actual, axis=0), 1., atol=1e-14)
            assert actual.shape[0] == 4 and actual.flags.f_contiguous
            assert numba.get_num_threads() == 1
        experiment.find_orientations.direct_search = DirectSearch(30.0, 20)
        np.testing.assert_array_equal(
            generate_orientation_grid(experiment, plane),
            sampleRFZ(20, average_angular_spacing=30.0).orientations.T)
    finally:
        numba.set_num_threads(previous_threads)


@pytest.mark.skipif('HEXRD_EXAMPLE_REPO_PATH' not in os.environ,
                    reason='requires the NIST ruby example data')
def test_direct_search_matches_saved_grid(example_repo_path, tmp_path, monkeypatch, caplog):
    import hexrd.hedm.find_orientations as fo
    from hexrd.hedm._progress import Dashboard

    def no_seeds(*args, **kwargs):
        pytest.fail('direct search must not generate fibers or estimate seed neighborhoods')

    monkeypatch.setattr(fo, '_load_or_generate_fibers', no_seeds)
    monkeypatch.setattr(fo, '_cached_min_samples', no_seeds)
    include = example_repo_path / 'NIST_ruby/single_GE/include'
    config = next(yaml.safe_load_all((include / 'cstudy.yml').read_text()))
    config['analysis_name'] = str(tmp_path / 'results')
    config['multiprocessing'] = 1
    config['find_orientations'].pop('seed_search')
    config['find_orientations']['direct_search'] = {'average_angular_spacing': 10.0}
    filename = tmp_path / 'config.yml'
    filename.write_text(yaml.safe_dump(config))
    previous_threads = numba.get_num_threads()
    try:
        experiment = HedmExperiment(str(filename), working_dir=str(include))
        dashboard = Dashboard()
        dashboard.start()
        try:
            direct = fo.find_orientations(experiment, clean=True)
        finally:
            dashboard.close()
        assert 'Seed' not in dashboard.hkls
        assert dashboard.stages['Fibers'].status == 'done'
        fibers = dashboard.stages['Fibers']
        assert fibers.count == fibers.total > 0
        assert fibers.unit == 'batch'
        assert dashboard.stages['Sampling'].status == 'done'
        assert dashboard.diagnostics['Grains'] == str(direct.num_grains)
        assert 'coarser than the eta/omega tolerances' in caplog.text
        assert direct.test_orientations.shape[1] > 0
        assert np.any(direct.completeness > 0)
        fo.write_results(direct, experiment)
        outputs = {p.name: p.read_bytes() for p in Path(experiment.analysis_dir).iterdir()}
        monkeypatch.setattr(experiment, 'get_active_material', no_seeds)
        cached = fo.find_orientations(experiment)
        np.testing.assert_array_equal(cached.test_orientations, direct.test_orientations)
        np.testing.assert_array_equal(cached.completeness, direct.completeness)
        grid = tmp_path / 'grid.npy'
        np.save(grid, direct.test_orientations)
        config['find_orientations'].pop('direct_search')
        config['find_orientations']['use_quaternion_grid'] = str(grid)
        config['find_orientations']['seed_search'] = {'hkl_seeds': [999]}
        filename.write_text(yaml.safe_dump(config))
        experiment = HedmExperiment(str(filename), working_dir=str(include))
        saved = fo.find_orientations(experiment)
        np.testing.assert_array_equal(saved.test_orientations, direct.test_orientations)
        np.testing.assert_array_equal(saved.completeness, direct.completeness)
        np.testing.assert_array_equal(saved.grain_orientations, direct.grain_orientations)
        fo.write_results(saved, experiment)
        assert {p.name: p.read_bytes() for p in Path(experiment.analysis_dir).iterdir()} == outputs
    finally:
        numba.set_num_threads(previous_threads)


@pytest.mark.parametrize('step', [0.1, 0.25, 1.0])
def test_eta_grid_preserves_master_arithmetic(step):
    from hexrd.core.instrument import PlanarDetector
    from hexrd.hedm.find_orientations import _eta_bin_edges

    expected = PlanarDetector().make_powder_rings(
        [5.], delta_tth=0.25, delta_eta=step, full_output=True)[-1]
    np.testing.assert_array_equal(_eta_bin_edges(step), expected)


@pytest.mark.parametrize('symmetry,divisions,b_matrix', [
    *((symmetry, 360, np.eye(3)) for symmetry in LAUE_GROUPS),
    ('Oh', 1440, np.array([[.2, .03, -.07], [0., .3, .04], [0., 0., .4]])),
])
def test_prepared_fibers_match_discrete_fiber(symmetry, divisions, b_matrix):
    from hexrd.core import rotations, matrixutil
    from hexrd.core.transforms import xfcapi
    from hexrd.hedm.find_orientations import _prepare_fiber, _fiber

    operators = rotations.quatProductMatrix(rotations.quatOfLaueGroup(symmetry), 'right')
    for angles in np.random.default_rng(0).uniform(-1., 1., size=(3, 3)):
        sample = xfcapi.angles_to_gvec(np.atleast_2d(angles), chi=0.2).T
        for hkl in (np.ones(3), sample.ravel(), -sample.ravel()):
            expected = rotations.discreteFiber(hkl, sample, B=b_matrix, ndiv=divisions, csym=symmetry)[0]
            prepared = _prepare_fiber(hkl, b_matrix, divisions)
            np.testing.assert_array_equal(_fiber(*prepared, *angles, 0.2, operators),
                                          matrixutil.uniqueVectors(expected))


@pytest.mark.parametrize('antipodal', [False, True])
def test_fiber_samples_one_turn_about_the_crystal_normal(antipodal: bool) -> None:
    """Check the fiber geometry independently of HEXRD's quaternion operations."""
    from scipy.spatial.transform import Rotation
    from hexrd.core.rotations import discreteFiber

    hkl = np.array([1., -2., 1.])
    basis = np.array([[0.2, 0.03, -0.07], [0., 0.3, 0.04], [0., 0., 0.4]])
    normal = basis @ hkl
    normal /= np.linalg.norm(normal)
    sample = -normal if antipodal else np.array([0.6, 0., 0.8])
    count = 24
    quats, = discreteFiber(hkl, sample, B=basis, ndiv=count)
    poses = Rotation.from_quat(np.roll(quats.T, -1, axis=1))
    np.testing.assert_allclose(poses.apply(normal), np.tile(sample, (count, 1)), atol=2e-14)
    # Include the last step back to the first orientation to check closure and order.
    steps = poses.inv() * poses[np.roll(np.arange(count), -1)]
    np.testing.assert_allclose(steps.as_rotvec(), np.tile(2 * np.pi / count * normal, (count, 1)),
                               atol=2e-14)


@pytest.mark.parametrize('n', [0, 1, 3, 5, 8])
def test_native_fiber_reduction_tails_and_views(n):
    from hexrd.core import rotations, matrixutil

    csym = rotations.quatOfLaueGroup('Oh')
    operators = rotations.quatProductMatrix(csym, 'right')
    fibers = np.random.default_rng(81).normal(size=(4, n))
    if n:
        fibers[:, 0] = [1., 0., 0., 0.]
    views = ((fibers, np.asfortranarray(fibers), fibers[:, ::-1], fibers[::-1])
             if n == 5 else (fibers,))
    for view in views:
        # Generated fibers and the native dot kernel use contiguous components.
        expected = (rotations.toFundamentalRegion(np.asfortranarray(view), csym)
                    if n else np.empty((4, 0)))
        if n > 1:
            expected = matrixutil.uniqueVectors(expected)
        np.testing.assert_array_equal(native._reduceFiber(view, operators), expected)


@pytest.mark.skipif(
    'HEXRD_EXAMPLE_REPO_PATH' not in os.environ,
    reason='requires the NIST ruby example data',
)
@pytest.mark.parametrize('custom_workflow', [False, True])
def test_ruby_pipeline(example_repo_path, test_data_dir, tmp_path, monkeypatch, custom_workflow):
    import hexrd.hedm.find_orientations as fo
    from hexrd.hedm._progress import Dashboard

    score = fo.score_orientations
    scored = []

    def check_scoring(*args, **kwargs):
        experiment, planes, maps, quaternions = args
        if not scored:
            # The historical ruby fixture used chi = 0 when scoring calibrated fibers.
            calibrated = _ruby_reference_scores(experiment, planes, maps, quaternions,
                                                experiment.oscillation_stage.chi)
            nominal = _ruby_reference_scores(experiment, planes, maps, quaternions, 0.)
            np.testing.assert_array_equal(nominal, expected_scores)
            from hexrd.core import rotations
            for scores, orientation in ((nominal, historical_qbar), (calibrated, expected_qbar)):
                above_threshold = scores > experiment.find_orientations.clustering.completeness
                center = rotations.quatAverageCluster(quaternions[:, above_threshold], planes.q_sym)
                np.testing.assert_allclose(center.reshape(4, 1), orientation, rtol=0, atol=1e-12)
            assert np.any(calibrated != nominal)
            reference_scores.append(calibrated)
        scored.append(1)
        return score(*args, **kwargs)

    monkeypatch.setattr(fo, 'score_orientations', check_scoring)
    workflow = find_orientations
    if custom_workflow:
        import runpy

        workflow = runpy.run_path(str(Path(__file__).parents[1] /
                                     'scripts/custom_find_orientations.py'))['find_orientations']
    include = example_repo_path / 'NIST_ruby/single_GE/include'
    with open(include / 'cstudy.yml') as stream:
        config = next(yaml.safe_load_all(stream))
    config['analysis_name'] = str(tmp_path / 'results')
    config['multiprocessing'] = 1
    filename = tmp_path / 'config.yml'
    filename.write_text(yaml.safe_dump(config))

    reference = test_data_dir / 'find_orientations_pipeline'
    expected_scores = np.load(reference / 'ruby_completeness.npy')
    reference_scores = []
    historical_qbar = np.load(reference / 'ruby_qbar.npy')
    expected_qbar = np.loadtxt(reference / 'ruby_calibrated_qbar.txt', ndmin=2)
    previous_threads = numba.get_num_threads()
    saved_outputs = None
    try:
        for clean in (True, False):
            experiment = HedmExperiment(str(filename), working_dir=str(include))
            load_material = experiment.get_active_material

            def check_workers():
                assert numba.get_num_threads() == 1
                return load_material()

            monkeypatch.setattr(experiment, 'get_active_material', check_workers)
            numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
            dashboard = Dashboard()
            dashboard.start()
            try:
                result = workflow(experiment, clean=clean)
            finally:
                dashboard.close()
            assert dashboard.hkls['Seed'] == ((0, 1, 2), (1, 0, 4), (1, 1, 0))
            assert (1, 1, 6) in dashboard.hkls['Map']
            assert set(dashboard.peaks) == (set(dashboard.hkls['Seed']) if clean else set())
            assert dashboard.diagnostics['Best trial'] == '100.0%'
            assert dashboard.diagnostics['Candidates'] == '129/13,680 (score > 85.0%)'
            assert dashboard.diagnostics['Grains'] == '1'
            map_stage = dashboard.stages['Eta/omega maps']
            assert map_stage.status == 'done'
            if clean:
                assert map_stage.count == map_stage.total == sum(
                    len(series) for series in experiment.image_series_list
                    if series.panel in experiment.detectors)
                assert map_stage.unit == 'frames'
            np.testing.assert_array_equal(result.completeness, reference_scores[0])
            np.testing.assert_allclose(result.grain_orientations, expected_qbar,
                                       rtol=0, atol=1e-12)
            fo.write_results(result, experiment)
            directory = Path(experiment.analysis_dir)
            assert {p.name for p in directory.iterdir()} == {
                Path(experiment.eta_ome_maps_file).name,
                Path(experiment.scored_orientations_file).name,
                Path(experiment.accepted_orientations_file).name, 'grains.out'}
            assert result.test_orientations.flags.f_contiguous
            with zipfile.ZipFile(experiment.scored_orientations_file) as archive:
                assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in archive.infolist())
            with zipfile.ZipFile(experiment.eta_ome_maps_file) as archive:
                assert archive.namelist() == [name + '.npy' for name in (
                    'dataStore', 'etas', 'etaEdges', 'iHKLList', 'omegas', 'omeEdges',
                    'planeData_args', 'planeData_hkls', 'planeData_excl')]
            outputs = {p.name: p.read_bytes() for p in directory.iterdir()}
            if not clean:
                assert outputs == saved_outputs
                assert experiment.image_series_list[0]._images is None
            saved_outputs = outputs
    finally:
        numba.set_num_threads(previous_threads)
    assert len(scored) == 2
    script = '''
import sys
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.find_orientations import find_orientations
from hexrd.core.utils.npz import _NpzReader
assert 'numba' not in sys.modules
read = _NpzReader.__getitem__
def metadata_only(self, name):
    assert name not in ('ring_maps', 'dataStore'), 'cached scoring must not decompress maps'
    return read(self, name)
_NpzReader.__getitem__ = metadata_only
experiment = HedmExperiment(sys.argv[1], working_dir=sys.argv[2])
result = find_orientations(experiment)
assert len(result.completeness) == 13680
assert 'numba' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', script, str(filename), str(include)], check=True)


def _reference_hit(eta, ome, de, do, ring, threshold):
    window = ring[max(0, ome-do):ome+do+1, max(0, eta-de):eta+de+1].ravel()
    events = window[(window > threshold) | np.isnan(window)]
    return (1 if events[0] > threshold else -1) if len(events) else 0


def test_cpp_predictor_analytic_bragg_solutions():
    angle = np.arcsin(0.05)
    first, second = native.oscillAnglesOfHKLs(
        np.array([[1., 0, 0]]), 0., np.eye(3), np.eye(3)*0.1, 1.,
        np.array([1., 1, 1, 0, 0, 0]), np.array([0., 0, -1]), np.array([1., 0, 0]))
    np.testing.assert_allclose(first, [[2*angle, 0., -angle]], atol=1e-15, rtol=0)
    np.testing.assert_allclose(second, [[2*angle, np.pi, np.pi+angle]], atol=1e-15, rtol=0)


def test_cpp_scoring_handles_no_reflections():
    args = _scoring_inputs(5, [0., 0., -1.])
    args[1] = np.empty((0, 3))
    args[11] = np.empty(0, dtype=np.intp)
    np.testing.assert_array_equal(native.scoreOrientations(*args), np.zeros(5))


def test_lazy_kernels_preserve_dispatcher_features():
    from hexrd.core.rotations import _rotmatofquat

    quaternion = np.array([[1.], [0.], [0.], [0.]])
    np.testing.assert_array_equal(_rotmatofquat.py_func(quaternion), [np.eye(3)])
    np.testing.assert_array_equal(_rotmatofquat(quaternion), [np.eye(3)])
    assert _rotmatofquat.signatures


def _ruby_reference_scores(experiment, planes, maps, quats, chi):
    """Predict ruby reflections with the independent C transform and bin by edge search."""
    from hexrd.core import rotations
    from hexrd.core.transforms import xfcapi

    settings = experiment.find_orientations
    families = [planes.symm_hkls[i].T for i in maps.ring_ids]
    hkls = np.ascontiguousarray(np.vstack(families), dtype=float)
    rings = np.repeat(np.arange(len(families)), [len(h) for h in families])
    eta, omega = maps.eta_edges, maps.omega_edges
    status = _hit_status_maps(maps.ring_maps, round(settings.eta.tolerance / np.diff(eta)[0]),
                              round(settings.omega.tolerance / np.diff(omega)[0]), settings.threshold)
    scores = []
    for batch in np.array_split(quats.T, 32):
        angles = np.array([xfcapi.oscill_angles_of_hkls(
            hkls, chi, rotation, planes.B, planes.wavelength, beam_vec=experiment.indexing_beam,
            eta_vec=experiment.eta_vector) for rotation in rotations.rotMatOfQuat(batch.T).reshape(-1, 3, 3)])
        e = (angles[..., 1] + np.pi) % (2 * np.pi) - np.pi
        o = (angles[..., 2] - omega[0]) % (2 * np.pi) + omega[0]
        ei, oi = np.searchsorted(eta, e, 'right') - 1, np.searchsorted(omega, o, 'right') - 1
        allowed = np.logical_or.reduce([(e - lo) % (2*np.pi) < hi - lo for lo, hi in settings.eta.range])
        visible = allowed & (o >= omega[0]) & (o < omega[-1]) & np.isfinite(angles[..., 0])
        hits = np.where(visible, status[rings, oi.clip(0, len(omega)-2), ei.clip(0, len(eta)-2)], -1)
        scores.extend((hits == 1).sum(axis=(1, 2)) / np.maximum(1, (hits >= 0).sum(axis=(1, 2))))
    return np.asarray(scores)


def _reference_scores(angles, args, return_bins=False):
    """Independent scalar oracle, using the established diffraction predictor."""
    scores = []
    bins = np.full(angles.shape[:3], -1, dtype=np.int32)
    for iq, solutions in enumerate(angles):
        hits = []
        for branch, solution in enumerate(solutions):
            for h, (tth, eta, ome) in enumerate(solution):
                if np.isnan(tth):
                    continue
                eta = (eta + np.pi) % (2*np.pi) - np.pi
                ome = (ome - args[9]) % (2*np.pi) + args[9]
                if any(not (spans[0] <= value < spans[-1] and
                            np.searchsorted(spans, value, side='right') % 2)
                       for value, spans in ((eta, args[7]), (ome, args[8]))):
                    continue
                e = np.searchsorted(args[5], eta, side='right') - 1
                o = np.searchsorted(args[6], ome, side='right') - 1
                if 0 <= e < args[10].shape[2] and 0 <= o < args[10].shape[1]:
                    bins[iq, branch, h] = (args[11][h]*args[10].shape[1]+o)*args[10].shape[2]+e
                    hit = _reference_hit(e, o, args[12], args[13],
                                         args[10][args[11][h]], args[14])
                    if hit >= 0:
                        hits.append(hit)
        scores.append(sum(hits) / len(hits) if hits else 0.)
    return (np.asarray(scores), bins) if return_bins else np.asarray(scores)


@pytest.mark.parametrize('dpix_eta,dpix_ome', [(0, 0), (0, 3), (2, 0), (1, 2), (40, 20)])
@pytest.mark.parametrize('shape', [(3, 13, 17), (3, 1, 17), (3, 13, 1), (3, 1, 1)])
def test_hit_status_preserves_nan_precedence(dpix_eta, dpix_ome, shape):
    rng = np.random.default_rng(4)
    maps = rng.random(shape)
    maps[rng.random(maps.shape) < 0.15] = np.nan
    maps[0].fill(0)
    maps[1].flat[:2] = [np.nan, 1.0][:min(2, maps[1].size)]
    maps[2].flat[:2] = [1.0, np.nan][:min(2, maps[2].size)]
    status = _hit_status_maps(maps, dpix_eta, dpix_ome, 0.7)
    packed = _pack_hit_status(status).view(np.uint8)
    tiled = np.unpackbits(packed, bitorder='little').reshape(
        shape[0], (shape[1]+7)//8, (shape[2]+7)//8, 8, 8, 2)
    decoded = tiled[..., 0].astype(np.int8) + tiled[..., 1].astype(np.int8) - 1
    decoded = decoded.transpose(0, 1, 3, 2, 4).reshape(
        shape[0], ((shape[1]+7)//8)*8, ((shape[2]+7)//8)*8)
    np.testing.assert_array_equal(decoded[:, :shape[1], :shape[2]], status)
    for r in range(len(maps)):
        for o, e in np.ndindex(maps.shape[1:]):
            assert status[r, o, e] == _reference_hit(
                e, o, dpix_eta, dpix_ome, maps[r], 0.7)


def _scoring_inputs(count, beam):
    rng = np.random.default_rng(52)
    quats = rng.normal(size=(count, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rmats = native.quaternionRotations(quats)
    hkls = np.array([[1., 0, 0], [0., 1, 0], [1., 1, 0], [1., 0, 1], [1., 1, 1]])
    maps = rng.random((2, 21, 32))
    maps[rng.random(maps.shape) < 0.1] = np.nan
    return [rmats, hkls, np.diag([0.12, 0.14, 0.15]), 0.15,
            np.asarray(beam, dtype=float), np.linspace(-np.pi, np.pi, 33),
            np.linspace(-np.pi, np.pi, 22), np.array([-np.pi, -0.4, 0.1, np.pi]),
            np.array([-np.pi, 0.9]), -np.pi, maps,
            np.array([0, 0, 1, 1, 1]), 1, 2, 0.65]


@pytest.mark.parametrize('chi,beam,eta', [
    (.34, [0., 0., -1.], [1., 0., 0.]),
    (-.23, [.17, -.11, -.97], [0., 1., 0.]),
    (.08, [1., 0., 0.], [0., 0., 1.]),
])
def test_calibrated_orientation_scores_against_c_transform(chi, beam, eta):
    from hexrd.core.transforms import xfcapi

    args = _scoring_inputs(61, beam)
    args[12:15] = [0, 0, .62]
    args[2][0, 1:] = [.037, -.092]  # oblique reciprocal lattice
    angles = np.array([xfcapi.oscill_angles_of_hkls(
        args[1], chi, rotation, args[2], args[3], beam_vec=args[4], eta_vec=np.array(eta))
        for rotation in args[0]])
    expected, cells = _reference_scores(angles, args, return_bins=True)
    assert np.unique(expected).size > 3
    bins = np.empty_like(cells)
    status = _hit_status_maps(args[10], *args[12:15])
    for lookup in (None, status, _pack_hit_status(status)):
        np.testing.assert_array_equal(native.scoreOrientations(*args, lookup, bins, None, chi, eta), expected)
        np.testing.assert_array_equal(bins, cells)


def test_omega_map_assigns_every_panel_frame_by_angle():
    from hexrd.core import imageseries
    from hexrd.hedm.eta_omega import _omega_grid, _eta_bin_edges

    def frames(starts):
        edges = np.column_stack((starts, np.asarray(starts) + 1.))
        return imageseries.open(None, 'array', data=np.zeros((len(edges), 2, 2)), meta={'omega': edges})

    rows, centers, edges, _ = _omega_grid(frames([358, 2, 0]), frames([-1, 1]))
    np.testing.assert_array_equal(rows, [0, 4, 2, 1, 3])
    np.testing.assert_allclose(np.degrees(centers), np.arange(358.5, 363.))
    np.testing.assert_allclose(np.degrees(edges), np.arange(358., 364.))
    for invalid in ([0, 360], [0, .5]):
        with pytest.raises(ValueError, match='aligned bins'):
            _omega_grid(frames(invalid))
    eta = _eta_bin_edges(.7)
    np.testing.assert_allclose(eta[[0, -1]], [-np.pi, np.pi])
    np.testing.assert_allclose(np.diff(eta), 2 * np.pi / (len(eta) - 1))


@pytest.mark.parametrize('group', LAUE_GROUPS)
@pytest.mark.parametrize('min_samples', [1, 4])
def test_large_search_clustering_agrees_with_pairwise_misorientation(group, min_samples):
    from scipy.spatial.distance import squareform
    from sklearn.cluster import dbscan
    from hexrd.core import rotations
    from hexrd.hedm.find_orientations import _symmetry_clusters

    rng = np.random.default_rng(3918)
    base = rng.normal(size=(4, 8))
    symmetry = rotations.quatOfLaueGroup(group)
    operators = rotations.quatProductMatrix(symmetry, 'right')
    points = np.column_stack([(operators[i % len(operators)] @ q) * (-1)**i
                              for q in base.T for i in range(5)])
    points += rng.normal(scale=.02, size=points.shape)
    points /= np.linalg.norm(points, axis=0)
    points = np.column_stack((points, points[:, 0], points[:, 3], [1., 0, 0, 0]))
    radius = np.radians(3)
    expected = 1 + dbscan(squareform(native._quatDistances(points.T, symmetry.T)), eps=radius,
                          min_samples=min_samples, metric='precomputed')[1]
    actual = _symmetry_clusters(points, symmetry, radius, min_samples)
    np.testing.assert_array_equal(actual, expected)


def test_requested_spherical_search_keeps_symmetry_above_switch_size(monkeypatch):
    from hexrd.core import rotations
    from hexrd.hedm import find_orientations as fo
    from hexrd.hedm.settings import Clustering, ClusteringAlgorithm

    sym = rotations.quatOfLaueGroup('c2h')
    trials = np.repeat(np.eye(4)[:, :1], 25002, axis=1)
    trials[:, -2] = -sym[:, 1]
    trials[:, -1] = [.5, .5, .5, .5]
    settings = Clustering(.5, .9, ClusteringAlgorithm.SPH_DBSCAN)
    experiment = SimpleNamespace(find_orientations=SimpleNamespace(clustering=settings))

    def check_groups(q, labels, symmetry):
        np.testing.assert_array_equal(labels[:-1], np.ones(len(labels)-1))
        assert labels[-1] == 0
        return q[:, :1]

    monkeypatch.setattr(fo, '_cluster_means', check_groups)
    result = fo.cluster_grains(experiment, SimpleNamespace(q_sym=sym), trials, np.ones(trials.shape[1]), 3)
    np.testing.assert_array_equal(result, trials[:, :1])


@pytest.mark.parametrize('count,beam,grid,drift,wavelength,paired', [
    (0, [0., 0., -1.], 'regular', 0., .15, False),
    (1, [0., 0., -1.], 'regular', 0., .15, False),
    (97, [0., 0., -1.], 'regular', 0., .15, False),
    (97, [0., 0., -1.], 'paired_regular', 0., .15, True),
    (97, [0., 0., -1.], 'shifted_regular', 0., .15, True),
    (97, [0., 0., -1.], 'shifted_period', 0., .15, True),
    (97, [0., 0., -1.], 'positive_maps', 0., .15, True),
    (97, [0., 0., -1.], 'masked', 0., .15, True),
    (97, [0., 0., -1.], 'nonuniform', 0., .15, True),
    (97, [-6e-17, -6e-17, -1.], 'on_edge', 0., .15, True),
    (97, [-6e-17, -6e-17, -1.], 'below_edge', 0., .15, True),
    (97, [-6e-17, -6e-17, -1.], 'above_edge', 0., .15, True),
    (97, [.2, -.1, -1.], 'regular', 0., .15, True),
    (97, [0., 0., -1.], 'paired_regular', 1e-15, .15, True),
    (97, [0., 0., -1.], 'paired_regular', 1e-12, .15, True),
    (97, [0., 0., -1.], 'regular', 0., 8., False),
    (97, [0., 0., -1.], 'masked', 0., 8., True),
    (97, [.2, -.1, -1.], 'nonuniform', 0., 8., True),
])
def test_native_scoring_matches_reference(count, beam, grid, drift, wavelength, paired):
    args = _scoring_inputs(count, beam)
    if grid in ('paired_regular', 'shifted_regular', 'shifted_period', 'positive_maps'):
        args[10] = args[10][:, :20].copy()
        args[6] = np.linspace(-np.pi, np.pi, 21)
        if grid.startswith('shifted'):
            args[9] = 0.6
        if grid == 'shifted_regular':
            args[6] = np.linspace(args[9], args[9]+2*np.pi, 21)
    if grid == 'positive_maps':
        args[6] = np.linspace(0., 2*np.pi, 21)
        args[8] = np.array([-np.pi, np.pi])
    if grid == 'masked':
        sine = np.abs(np.sin((args[5][:-1]+args[5][1:])/2))
        args[10][:, :, (sine < 0.35) | (sine > 0.85)] = np.nan
    if paired:
        args[1] = np.vstack([args[1], -args[1]])
        args[11] = np.tile(args[11], 2)
    args[3] = wavelength
    rmats, hkls, bmat, wavelength, beam = args[:5]
    rmats *= 1. + drift
    angles = np.empty((count, 2, len(hkls), 3))
    for i, rmat in enumerate(rmats):
        angles[i] = native.oscillAnglesOfHKLs(
            hkls, 0.0, rmat, bmat, wavelength,
            np.array([1., 1, 1, 0, 0, 0]), beam, np.array([1., 0, 0]))
    if grid == 'nonuniform':
        rng = np.random.default_rng(18)
        for index in (5, 6):
            args[index][1:-1] = np.sort(rng.uniform(-np.pi, np.pi, len(args[index])-2))
    elif grid.endswith('edge') and count:
        for index, coordinate in ((5, 1), (6, 2)):
            values = (angles[0, :, :, coordinate].ravel() + np.pi) % (2*np.pi) - np.pi
            values = values[np.isfinite(values)]
            if grid != 'on_edge':
                values = np.nextafter(values, -np.inf if grid == 'below_edge' else np.inf)
            args[index][1:1+len(values)] = values
            args[index].sort()
    expected, expected_bins = _reference_scores(angles, args, return_bins=True)
    np.testing.assert_array_equal(native.scoreOrientations(*args), expected)
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    np.testing.assert_array_equal(native.scoreOrientations(*args, status), expected)
    packed = _pack_hit_status(status)
    np.testing.assert_array_equal(native.scoreOrientations(*args, packed), expected)
    bins = np.empty((count, 2, len(hkls)), dtype=np.int32)
    np.testing.assert_array_equal(native.scoreOrientations(*args, status, bins), expected)
    np.testing.assert_array_equal(bins, expected_bins)
    np.testing.assert_array_equal(native.scoreOrientations(*args, packed, bins), expected)
    np.testing.assert_array_equal(bins, expected_bins)
    np.testing.assert_array_equal(native._scoreOrientationBins(bins, status), expected)
    args[14] = 0.9
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    np.testing.assert_array_equal(native._scoreOrientationBins(bins, status),
                                  _reference_scores(angles, args))


@pytest.mark.parametrize('size,wavelength', [(1, .15), (2, .15), (4, .15), (4, 8.)])
def test_scoring_unpaired_opposite_duplicate_and_zero_hkls(size, wavelength):
    args = _scoring_inputs(31, [0., 0., -1.])
    rng = np.random.default_rng(41)
    hkls = rng.integers(-3, 4, size=(17, 3)).astype(float)
    hkls[:4] = [[1, 0, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 0]]
    args[1] = hkls[:size]
    args[11] = np.arange(size, dtype=np.intp) % 2
    args[3] = wavelength
    args[6] = np.linspace(0., 2*np.pi, 22)
    angles = np.array([native.oscillAnglesOfHKLs(
        args[1], 0., r, args[2], wavelength, np.array([1., 1, 1, 0, 0, 0]),
        args[4], np.array([1., 0, 0])) for r in args[0]])
    expected, expected_bins = _reference_scores(angles, args, return_bins=True)
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    for lookup in (status, _pack_hit_status(status)):
        bins = np.empty_like(expected_bins)
        np.testing.assert_array_equal(native.scoreOrientations(*args, lookup, bins), expected)
        np.testing.assert_array_equal(bins, expected_bins)


@pytest.mark.parametrize('count,layout', [
    (0, 'C'), (1, 'C'), (97, 'C'), (97, 'F'), (97, 'slice'),
    (97, 'reverse'), (97, 'reverse_components'),
])
def test_scoring_quaternion_views_match_matrices(count, layout):
    q = np.random.default_rng(52).normal(size=(count, 4)).T.copy()
    q /= np.linalg.norm(q, axis=0)
    if layout == 'F':
        q = np.asfortranarray(q)
    elif layout == 'slice':
        storage = np.empty((8, 2*count))
        storage[::2, ::2] = q
        q = storage[::2, ::2]
    elif layout == 'reverse':
        q = q[:, ::-1]
    elif layout == 'reverse_components':
        q = q[::-1]
    args = _scoring_inputs(count, [0., 0., -1.])
    args[0] = native.quaternionRotations(np.ascontiguousarray(q.T))
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    expected_bins = np.empty((count, 2, len(args[1])), dtype=np.int32)
    expected = native.scoreOrientations(*args, status, expected_bins)
    args[0] = q
    bins = np.empty_like(expected_bins)
    for lookup in (status, _pack_hit_status(status)):
        np.testing.assert_array_equal(native.scoreOrientations(*args, lookup), expected)
        np.testing.assert_array_equal(native.scoreOrientations(*args, lookup, bins), expected)
        np.testing.assert_array_equal(bins, expected_bins)


@pytest.mark.parametrize('count,positive_maps,paired', [
    (3, False, False), (4, False, False), (5, False, True),
    (7, True, True), (8, True, False), (1001, True, True),
])
def test_four_orientation_scoring_matches_matrix_path(count, positive_maps, paired):
    args = _scoring_inputs(count, [0., 0., -1.])
    q = np.random.default_rng(52).normal(size=(count, 4)).T.copy()
    q /= np.linalg.norm(q, axis=0)
    if count >= 4:
        q[:, :2] = np.array([[1.], [0.], [0.], [0.]])
    args[0] = native.quaternionRotations(np.ascontiguousarray(q.T))
    if paired:
        args[1] = np.vstack((args[1], -args[1]))
        args[11] = np.tile(args[11], 2)
    # Include partial tiles in both directions, with an odd eta-bin count.
    rows, cols = (10, 13) if paired else (8, 8)
    args[10] = np.random.default_rng(14).random((2, rows, cols))
    args[10][:, ::3, ::2] = np.nan
    args[12] = args[13] = 0
    args[5] = np.linspace(-np.pi, np.pi, cols+1)
    args[6] = (np.linspace(0., 2*np.pi, rows+1) if positive_maps
               else np.linspace(-np.pi, np.pi, rows+1))
    args[7] = args[8] = np.array([-np.pi, np.pi])
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    expected = native.scoreOrientations(*args, status)
    args[0] = q
    np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status)), expected)
    from hexrd.hedm.find_orientations import _paired_hit_counts

    args[9] = args[6][0]
    args[7] = np.array([-np.pi + .1, -.3, 0., .5*np.pi])
    args[8] = args[6][[0, -1]]
    args[0] = native.quaternionRotations(np.ascontiguousarray(q.T))
    expected = native.scoreOrientations(*args, status)
    args[0] = q
    counts = _paired_hit_counts(status, *args[5:9])
    np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status), None, counts),
                                  expected)
    # Legacy callers may still pass one padded byte per (ring, omega, eta).
    erows, ecols = (rows+7)//8, (cols+7)//8
    tiles = np.stack((counts & 15, counts >> 4), axis=-1).reshape(2, erows, ecols, 8, 8)
    cells = tiles.transpose(0, 1, 3, 2, 4).reshape(2, erows*8, ecols*8)[:, :rows, :cols]
    legacy = np.pad(np.where(cells == 15, 32, cells).ravel(), (0, 3))
    np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status), None, legacy),
                                  expected)
    with pytest.raises(ValueError):
        native.scoreOrientations(*args, _pack_hit_status(status), None, counts[:, :-1])
    q *= 1. + 1e-12
    args[0] = native.quaternionRotations(np.ascontiguousarray(q.T))
    expected = native.scoreOrientations(*args, status)
    args[0] = q
    np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status)), expected)


@pytest.mark.parametrize('boundary', ['eta', 'omega', 'accepted_eta', 'accepted_omega'])
@pytest.mark.parametrize('positive_maps', [False, True])
def test_vector_scoring_recomputes_individual_boundaries(boundary, positive_maps):
    args = _scoring_inputs(97, [-6e-17, -6e-17, -1.])
    q = np.random.default_rng(52).normal(size=(97, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    args[1] = np.vstack((args[1], -args[1]))
    args[11] = np.tile(args[11], 2)
    if positive_maps:
        args[6] = np.linspace(0., 2*np.pi, 22)
    args[7] = args[8] = np.array([-np.pi, np.pi])
    args[12] = args[13] = 0
    angles = np.array([native.oscillAnglesOfHKLs(
        args[1], 0., r, args[2], args[3], np.array([1., 1, 1, 0, 0, 0]),
        args[4], np.array([1., 0, 0])) for r in args[0]])
    points = (angles[0].reshape(-1, 3)[:, 1:] + np.pi) % (2*np.pi) - np.pi
    point = points[points[:, 1] > 0][0]
    coordinate = 0 if boundary.endswith('eta') else 1
    value = point[coordinate]
    edges = args[5+coordinate].copy()
    step = edges[1]-edges[0]
    for edge in (np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf)):
        if boundary.startswith('accepted'):
            args[7+coordinate] = np.array([-np.pi, edge])
        else:
            args[5+coordinate] = edges + edge - (edges[0]+round((edge-edges[0])/step)*step)
        expected = _reference_scores(angles, args)
        args[0] = q.T
        status = _hit_status_maps(args[10], args[12], args[13], args[14])
        np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status)),
                                      expected)


@pytest.mark.parametrize('offset', [-np.pi, 17.])
def test_native_scoring_nonorthogonal_lattice(offset):
    b_matrix = np.array([[.2, .03, -.07], [0., .3, .04], [0., 0., .4]])
    args = _scoring_inputs(65, [0., 0., -1.])
    args[2] = b_matrix
    # Exercise both SIMD scoring and its multi-period wrapping fallback.
    args[6] = np.linspace(offset, offset+2*np.pi, 22)
    args[8] = np.array([offset, offset+2*np.pi])
    args[9] = offset
    args[12] = args[13] = 0
    angles = np.array([native.oscillAnglesOfHKLs(
        args[1], 0., r, b_matrix, args[3], np.array([1., 1, 1, 0, 0, 0]),
        args[4], np.array([1., 0, 0])) for r in args[0]])
    expected = _reference_scores(angles, args)
    q = np.random.default_rng(52).normal(size=(65, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    args[0] = q.T
    status = _hit_status_maps(args[10], args[12], args[13], args[14])
    np.testing.assert_array_equal(native.scoreOrientations(*args, _pack_hit_status(status)), expected)


@pytest.mark.parametrize('index,value', [
    (0, np.empty((2, 2, 3))), (1, np.empty((2, 2))), (2, np.empty((2, 3))),
    (4, np.empty(2)), (5, np.empty(2)), (7, np.empty(0)),
    (7, np.array([-np.pi, 0., np.pi])),
    (4, np.array([0., 0., 0.])), (4, np.array([1., 0., 0.])),
    (4, np.array([np.nan, 0., -1.])),
    (11, np.array([0, 0, 1, 1, 2])), (11, np.array([0])), (12, -1),
])
def test_native_scoring_rejects_invalid_shapes(index, value):
    args = _scoring_inputs(1, [0., 0, -1])
    args[index] = value
    with pytest.raises(ValueError):
        native.scoreOrientations(*args)


@pytest.mark.parametrize('symm_hkls', [[np.eye(3)], []])
def test_material_cache_invalidates_inputs_and_recovers(tmp_path, symm_hkls):
    definitions = tmp_path / 'material.h5'
    definitions.write_bytes(b'first material contents')
    cache = tmp_path / 'cache' / 'planes.npz'
    pd = PlaneData(np.array([[1, 0, 0]]), np.array([False]),
                   np.array([[1, 0, 0]]), np.array([0.1]), symm_hkls,
                   'Oh', np.array([[1.], [0], [0], [0]]), np.eye(3), 0.15,
                   master_hkl_ids=np.array([7]), lattice_parameters=np.array([1.]),
                   strain_magnitude=0.01, point_group_number=32)
    calls = []

    def load():
        calls.append(1)
        return SimpleNamespace(plane_data=pd)

    settings = {'dmin': 1.6, 'energy': 80.0}
    assert load_plane_data_cached(definitions, cache, settings, load) is pd
    restored = load_plane_data_cached(definitions, cache, settings, load)
    assert len(calls) == 1
    for name in ('hkls', 'exclusions', 'unexcluded_hkls', 'two_thetas', 'q_sym', 'B', 'master_hkl_ids', 'lattice_parameters'):
        np.testing.assert_array_equal(getattr(restored, name), getattr(pd, name))
    assert restored.strain_magnitude == pd.strain_magnitude
    assert restored.point_group_number == 32 and isinstance(restored.point_group_number, int)
    np.testing.assert_array_equal(_resolve_active_rings(np.array([7]), restored), [0])
    for actual, expected in zip(restored.symm_hkls, pd.symm_hkls, strict=True):
        np.testing.assert_array_equal(actual, expected)
    definitions.write_bytes(b'other material contents')
    load_plane_data_cached(definitions, cache, settings, load)
    assert len(calls) == 2
    load_plane_data_cached(definitions, cache, dict(settings, energy=90.0), load)
    assert len(calls) == 3
    cache.write_bytes(b'truncated archive')
    load_plane_data_cached(definitions, cache, settings, load)
    assert len(calls) == 4
    blocked = tmp_path / 'not_a_directory'
    blocked.write_bytes(b'file')
    assert load_plane_data_cached(definitions, blocked / 'cache.npz', settings, load) is pd


def test_unavailable_fingerprint_disables_cache(tmp_path):
    from hexrd.core.utils.npz import fingerprint, load_array_cache, save_array_cache

    key = fingerprint({}, files=[tmp_path / 'missing-source.py'])
    assert key is None
    path = tmp_path / 'cache.npz'
    save_array_cache(path, key, value=np.ones(1))
    assert not path.exists()
    assert load_array_cache(path, key) is None


@pytest.mark.parametrize('ranges', [[[.8, 1.], [0, .2]], [[0, .5], [.5, 1.]]])
def test_shared_ring_histogram_matches_numpy(ranges):
    from hexrd.hedm.eta_omega import _histogram_plan

    tth = np.resize([0., .1, .5, .8, 1.], (256, 256))
    eta = np.linspace(-np.pi, np.pi, tth.size).reshape(tth.shape)
    panel = SimpleNamespace(pixel_angles=lambda **kw: (tth, eta), panel_buffer=abs(eta) > .1, shape=tth.shape)
    edges = np.linspace(-np.pi, np.pi, 150)
    plan, coverage = _histogram_plan(panel, np.array(ranges), edges)
    assert len(plan.lookups) == (2 if ranges[0][1] == ranges[1][0] else 1)
    pixels = np.arange(0, tth.size, 3)
    for scale in (0.5, 0.1234, None):
        values = (pixels % 101) * (scale or .5)
        if scale is None:
            values[100] = np.nan
        result = np.full((2, 1, len(edges)-1), np.nan)
        plan.accumulate(pixels, values, np.array([0, len(pixels)]), np.array([0]), 2., coverage, result)
        dense = np.zeros(tth.size)
        dense[pixels] = np.where(values < 2., 0., values)
        for r, (lo, hi) in enumerate(ranges):
            selected = (lo <= tth) & (tth <= hi) & panel.panel_buffer
            expected = np.histogram(eta[selected], bins=edges, weights=dense.reshape(tth.shape)[selected])[0]
            expected[~coverage[r]] = np.nan
            np.testing.assert_array_equal(result[r, 0], expected)


@pytest.mark.parametrize('count_masked', [False, True])
def test_masked_eta_bins_preserve_signal_and_off_panel_gaps(count_masked: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from hexrd.hedm import eta_omega as fo

    tth = np.array([[1., 1., 1., 3.]])
    eta = np.array([[0., .5, 1., 2.]])
    valid = np.array([[True, False, False, True]])
    edges, rings = np.arange(4.), np.array([[.5, 1.5]])
    ids, values = np.arange(4), np.array([7., 9999., 9999., 9.])
    offsets, rows = np.array([0, 4]), np.array([0])
    expected = np.array([[[7., 0. if count_masked else np.nan, np.nan]]])

    panel = SimpleNamespace(pixel_angles=lambda **kw: (tth, eta), panel_buffer=valid, shape=tth.shape)
    plan, coverage = fo._histogram_plan(panel, rings, edges, count_masked)
    output = np.full(expected.shape, np.nan)
    plan.accumulate(ids, values, offsets, rows, 0., coverage, output)
    np.testing.assert_array_equal(output, expected)
    missing = values.copy()
    missing[0] = np.nan
    output.fill(np.nan)
    plan.accumulate(ids, missing, offsets, rows, 0., coverage, output)
    np.testing.assert_array_equal(output, [[[np.nan, expected[0, 0, 1], np.nan]]])

    monkeypatch.setattr(fo, '_panel_pixel_angles', lambda *args: (tth.ravel(), eta.ravel()))
    detector = SimpleNamespace(buffer=valid, buffer_mask=valid)
    bins, masks, coverage = fo._panel_bin_data(detector, np.array([0., 0., -1.]), rings, edges, count_masked)
    output = np.where(coverage[:, None, :], 0., np.nan)
    fo._bin_pixels(offsets, ids, values, rows, masks[0], bins, 0., output)
    np.testing.assert_array_equal(output, expected)


def test_geometry_cache_invalidates_inputs(tmp_path, monkeypatch):
    import hexrd.hedm.eta_omega as fo

    detector = Detector.from_dict('p', {
        'pixels': {'rows': 3, 'columns': 4, 'size': [0.2, 0.2]},
        'transform': {'translation': [0., 0, -100.]}})
    experiment = SimpleNamespace(detectors={'p': detector}, analysis_dir=str(tmp_path),
                                 eta_vector=np.array([1., 0, 0]), oscillation_stage=SimpleNamespace(translation=np.zeros(3)),
                                 beam=SimpleNamespace(vector=np.array([0., 0, -1.])))
    calls = []

    def build(*args):
        calls.append(1)
        return np.arange(12), np.ones((1, 12), dtype=np.int64), np.ones((1, 4), bool)

    monkeypatch.setattr(fo, '_panel_bin_data', build)
    ranges, edges = np.array([[0., 0.1]]), np.linspace(-np.pi, np.pi, 5)
    first = _cached_panel_bin_data(experiment, 'p', ranges, edges)
    second = _cached_panel_bin_data(experiment, 'p', ranges, edges)
    assert len(calls) == 1
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    detector.transform.translation[2] = -101
    _cached_panel_bin_data(experiment, 'p', ranges, edges)
    assert len(calls) == 2
    _cached_panel_bin_data(experiment, 'p', ranges + 0.01, edges)
    assert len(calls) == 3
    _cached_panel_bin_data(experiment, 'p', ranges + 0.01, edges, count_masked=True)
    assert len(calls) == 4


@pytest.mark.parametrize('unsorted', [False, True])
def test_streamed_pixels_match_frames_without_loading_images(tmp_path, unsorted):
    arrays = dict(shape=np.array([3, 4]), dtype=np.array(b'uint16'),
                  nframes=np.array(4), omega=np.array([[i, i + 1] for i in range(4)]))
    for i in range(4):
        order = [2, 0, 1] if unsorted else [0, 1, 2]
        arrays.update({f'{i}_row': np.array([0, 1, 2])[order],
                       f'{i}_col': np.array([2, 1, 3])[order],
                       f'{i}_data': np.array([i, 40000, 40000], dtype=np.uint16)[order]})
    file = tmp_path / 'frames.npz'
    np.savez_compressed(file, **arrays)
    series = ImageSeries('p', str(file), max_workers=2)
    chunks = list(series.pixel_chunks(np.arange(4), max_pixels=4))
    assert series._images is None
    assert len(chunks) == 4
    for i, (ids, values, offsets, rows) in enumerate(chunks):
        np.testing.assert_array_equal(ids, [2, 5, 11])
        np.testing.assert_array_equal(values, [i, 40000, 40000])
        np.testing.assert_array_equal(offsets, [0, 3])
        np.testing.assert_array_equal(rows, [i])
        assert values.dtype == np.float64


@pytest.mark.parametrize('value,threshold,expected', [
    (40000, 0., 80000), (40000, 70000., 80000), (5, 8., 10),
])
def test_streaming_preserves_duplicate_uint16_weights(tmp_path, value, threshold, expected):
    from hexrd.hedm.find_orientations import _bin_pixels

    path = tmp_path / 'duplicates.npz'
    np.savez_compressed(
        path, shape=np.array([1, 1]), dtype=np.array(b'uint16'), nframes=np.array(1),
        omega=np.array([[0., 1.]]), **{
            '0_data': np.array([value, value], dtype=np.uint16),
            '0_row': np.array([0, 0]), '0_col': np.array([0, 0])})
    series = ImageSeries('p', str(path), max_workers=1)
    result = np.zeros((1, 1, 1))
    for ids, values, offsets, rows in series.pixel_chunks(np.array([0])):
        _bin_pixels(offsets, ids, values, rows, np.array([1]), np.array([0]), threshold, result)
    assert result[0, 0, 0] == expected
    assert series._images is None


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.bool_])
def test_streamed_duplicate_pixels_preserve_csr_dtype_semantics(tmp_path, dtype):
    from scipy.sparse import csr_array
    from hexrd.hedm.find_orientations import _bin_pixels

    data = np.array([.1, .2], dtype=dtype)
    indices = np.array([0, 0])
    pixel = float(csr_array((data, (indices, indices)), shape=(1, 1)).data[0])
    path = tmp_path / 'duplicates.npz'
    np.savez(path, shape=[1, 1], dtype=np.array(data.dtype.name.encode()), nframes=1,
             omega=[[0., 1.]], **{'0_data': data, '0_row': indices, '0_col': indices})
    series = ImageSeries('p', str(path), max_workers=1)
    result = np.zeros((1, 1, 1))
    for ids, values, offsets, rows in series.pixel_chunks(np.array([0])):
        _bin_pixels(offsets, ids, values, rows, np.array([1]), np.array([0]),
                    np.nextafter(pixel, -np.inf), result)
    assert result.item() == pixel
    assert series._images is None


def test_package_import_and_legacy_aliases_are_lazy():
    script = '''
import importlib, sys
import hexrd
assert 'numba' not in sys.modules
assert 'scipy' not in sys.modules
for name, target in hexrd.module_aliases.items():
    assert importlib.import_module(name) is importlib.import_module(target)
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_fiber_cache_invalidates_search_and_maps(tmp_path, monkeypatch):
    import hexrd.hedm.find_orientations as fo

    seed = SeedSearch.from_dict({'hkl_seeds': [0]}, 1.0)
    experiment = SimpleNamespace(
        find_orientations=SimpleNamespace(seed_search=seed, threshold=1),
        indexing_beam=np.array([0., 0, -1.]), eta_vector=np.array([1., 0, 0]),
        oscillation_stage=SimpleNamespace(chi=0.0))
    pd = SimpleNamespace(laue_group='Oh', B=np.eye(3), q_sym=np.ones((4, 1)),
                         unexcluded_hkls=np.array([[1, 0, 0]]))
    maps = SimpleNamespace(ring_maps=np.ones((1, 3, 4)), eta_step=0.5,
                           eta_edges=np.arange(5.), omega_edges=np.arange(4.),
                           omegas=np.arange(3.), two_theta_ranges=np.array([[0., 0.1]]),
                           ring_ids=np.array([0]))
    calls = []

    def generate(*args):
        calls.append(1)
        return np.array([[1.], [0.], [0.], [0.]])

    monkeypatch.setattr(fo, 'generate_orientation_fibers', generate)
    cache = tmp_path / 'fibers.npz'
    first = _load_or_generate_fibers(experiment, pd, maps, cache)
    experiment.find_orientations.threshold = 2
    second = _load_or_generate_fibers(experiment, pd, maps, cache)
    np.testing.assert_array_equal(first, second)
    assert len(calls) == 1
    maps.ring_maps[0, 0, 0] += 1
    _load_or_generate_fibers(experiment, pd, maps, cache)
    assert len(calls) == 2
    experiment.find_orientations.seed_search = replace(seed, fiber_step=0.1)
    _load_or_generate_fibers(experiment, pd, maps, cache)
    assert len(calls) == 3
    pd.B[0, 0] = 2
    _load_or_generate_fibers(experiment, pd, maps, cache)
    assert len(calls) == 4


def test_saved_maps_preserve_crystallography(tmp_path):
    import hexrd.hedm.find_orientations as fo
    from hexrd.core.material.crystallography import PlaneData as LegacyPlaneData
    from hexrd.core.valunits import valWUnit

    pd = LegacyPlaneData(np.array([[1, 1, 1], [2, 0, 0]]).T, [3.6], 'Oh',
                         valWUnit('wavelength', 'length', .2, 'angstrom'), .0025)
    pd.exclusions = None
    original = PlaneData.from_plane_data(pd)
    edges = np.linspace(-np.pi, np.pi, 3)
    maps = fo.EtaOmegaMaps(np.ones((2, 2, 2)), edges, edges, np.array([-np.pi/2, np.pi/2]),
                           edges[[0, -1]], pd.getTThRanges(), np.arange(2), np.pi)
    path = tmp_path / 'maps.npz'
    fo._save_eta_omega_maps(maps, str(path), original, np.pi)
    current = replace(original, wavelength=.4, B=original.B*2,
                      exclusions=np.array([True, False]),
                      unexcluded_hkls=original.unexcluded_hkls[1:],
                      symm_hkls=original.symm_hkls[1:], master_hkl_ids=original.master_hkl_ids[1:])
    for _ in range(2):
        loaded = fo._load_eta_omega_maps(path, current, .25, tmp_path / 'map-source.npz')
        assert loaded.plane_data.wavelength == original.wavelength
        np.testing.assert_array_equal(loaded.plane_data.B, original.B)
        np.testing.assert_array_equal(loaded.plane_data.unexcluded_hkls, original.unexcluded_hkls)


def test_cluster_support_accounts_for_stage_translation(tmp_path):
    import hexrd.hedm.find_orientations as fo
    from hexrd.core import imageseries
    from hexrd.core.instrument import HEDMInstrument
    from hexrd.core.material.crystallography import PlaneData as LegacyPlaneData
    from hexrd.core.valunits import valWUnit

    pd = LegacyPlaneData(np.array([[3, 1, 1]]).T, [3.6], 'Oh',
                         valWUnit('wavelength', 'length', .2, 'angstrom'), .0025)
    pd.exclusions = None
    instrument = HEDMInstrument(instrument_config={
        'beam': {'energy': 62., 'vector': {'azimuth': 90., 'polar_angle': 90.}},
        'oscillation_stage': {'chi': 0., 'translation': [0., 0., 0.]},
        'detectors': {'panel': {'transform': {'tilt': [0., 0., 0.], 'translation': [0., 0., -100.]},
                                'pixels': {'rows': 100, 'columns': 100, 'size': [1., 1.]}}}},
        max_workers=1)
    series = imageseries.open(None, 'array', data=np.zeros((2, 100, 100)),
                              meta={'omega': np.array([[-180., 0.], [0., 180.]])})
    experiment = HedmExperiment.from_objects(instrument, {'panel': series}, pd, {
        'analysis_name': str(tmp_path), 'multiprocessing': 1, 'material': {'active': 'synthetic'},
        'find_orientations': {'seed_search': {'hkl_seeds': [0]},
                             'clustering': {'radius': .5, 'completeness': .9}}})
    plane = experiment.get_active_material().plane_data
    maps = SimpleNamespace(ring_ids=np.array([0]))
    for translation, expected in ((0., 19), (50., 9), (0., 19)):
        experiment.oscillation_stage.translation[0] = translation
        assert fo._cached_min_samples(experiment, plane, maps) == expected


@pytest.mark.parametrize('codec', [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED,
                                   zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_npz_reader_preserves_codecs_and_checksums(tmp_path, codec):
    stream = io.BytesIO()
    expected = np.arange(15).reshape(3, 5)
    np.save(stream, expected)
    path = tmp_path / 'archive.npz'
    with zipfile.ZipFile(path, 'w', compression=codec) as archive:
        archive.writestr('data.npy', stream.getvalue())
    with _NpzReader(path) as reader:
        restored = reader['data']
    np.testing.assert_array_equal(restored, expected)
    if codec == zipfile.ZIP_STORED:
        with zipfile.ZipFile(path) as archive:
            member = archive.getinfo('data.npy')
        corrupt = bytearray(path.read_bytes())
        last_byte = member.header_offset + 30 + len(member.filename) + member.compress_size - 1
        corrupt[last_byte] ^= 1
        path.write_bytes(corrupt)
        with _NpzReader(path) as reader, pytest.raises(zipfile.BadZipFile):
            reader['data']


def read_archived_npy(path: Path, raw: bytes, *, copy: bool) -> np.ndarray:
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('data.npy', raw)
    with _NpzReader(path, copy=copy) as reader:
        return reader['data']


@pytest.mark.parametrize('array', [
    np.array(3), np.array('text'), np.array(True), np.empty((0, 3)), np.ndarray((3,), dtype='S0'),
    np.arange(6, dtype='>i4').reshape(2, 3),
    np.asfortranarray(np.arange(6).reshape(2, 3)),
    np.zeros(2, dtype=[('x', 'f8'), ('y', 'i4')]),
])
@pytest.mark.parametrize('version', [(1, 0), (2, 0), (3, 0)])
@pytest.mark.parametrize('copy', [True, False])
def test_npz_member_preserves_numpy_format(tmp_path, array, version, copy):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, version=version)
    restored = read_archived_npy(tmp_path/'archive.npz', stream.getvalue(), copy=copy)
    np.testing.assert_array_equal(restored, array)
    assert restored.dtype == array.dtype
    assert restored.flags.writeable == copy


@pytest.mark.parametrize('copy', [True, False])
def test_npz_numeric_reader_never_unpickles(tmp_path, copy):
    stream = io.BytesIO()
    np.save(stream, np.array([{'unsafe': 'object'}], dtype=object))
    with pytest.raises(ValueError, match='allow_pickle=False'):
        read_archived_npy(tmp_path/'archive.npz', stream.getvalue(), copy=copy)


@pytest.mark.parametrize('copy', [True, False])
@pytest.mark.parametrize('shape', [b'(2,,3)', b'(-1,3)'])
def test_npz_member_rejects_malformed_shapes(tmp_path, copy, shape):
    stream = io.BytesIO()
    np.save(stream, np.arange(6).reshape(2, 3))
    malformed = stream.getvalue().replace(b'(2, 3)', shape)
    with pytest.raises(ValueError):
        read_archived_npy(tmp_path/'archive.npz', malformed, copy=copy)


@pytest.mark.parametrize('workers', [1, 2])
def test_dashboard_progress_preserves_scores(tmp_path, monkeypatch, workers):
    import hexrd.hedm.find_orientations as fo
    from hexrd.hedm._progress import Dashboard, stage

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    args = _scoring_inputs(0, [0., 0., -1.])
    quats = np.random.default_rng(52).normal(size=(4, 524291))
    quats /= np.linalg.norm(quats, axis=0)
    maps = SimpleNamespace(ring_maps=args[10], ring_ids=np.arange(2),
                           eta_edges=args[5], omega_edges=args[6])
    plane = SimpleNamespace(unexcluded_hkls=args[1][[0, 2]],
                            symm_hkls=[args[1][:2].T, args[1][2:].T],
                            B=args[2], wavelength=args[3])
    settings = SimpleNamespace(threshold=args[14],
        eta=SimpleNamespace(range=args[7].reshape(-1, 2), tolerance=2*np.pi/32),
        omega=Omega(period=np.array([-np.pi, np.pi]), tolerance=4*np.pi/21))
    experiment = SimpleNamespace(find_orientations=settings, max_workers=workers,
        indexing_beam=args[4], eta_vector=np.array([1., 0, 0]), oscillation_stage=SimpleNamespace(chi=0.),
        analysis_dir=str(tmp_path / 'quiet'))
    quiet = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', quiet)
    expected = fo.score_orientations(experiment, plane, maps, quats)
    assert quiet.getvalue() == ''
    terminal = Terminal()
    monkeypatch.setattr(sys, 'stderr', terminal)
    experiment.analysis_dir = str(tmp_path / 'terminal')
    dashboard = Dashboard()
    dashboard.start()
    try:
        with stage('Scoring'):
            actual = fo.score_orientations(experiment, plane, maps, quats)
    finally:
        dashboard.close()
    np.testing.assert_array_equal(actual, expected)
    assert dashboard.stages['Scoring'].count == quats.shape[1]
    assert dashboard.stages['Scoring'].status == 'done'
    assert terminal.getvalue() == ''


async def _wait_for_dashboard(pilot, condition):
    import asyncio

    async with asyncio.timeout(5):
        while not condition():
            await pilot.pause(0.01)


def test_dashboard_navigation_and_cancellation(monkeypatch):
    import asyncio
    import logging
    import threading
    from textual.widgets import Button, DataTable, ProgressBar, RichLog, Static
    from hexrd.hedm import _dashboard as ui
    from hexrd.hedm._dashboard import OrientationDashboard
    from hexrd.hedm._progress import Dashboard, progress_bar, quiet_progress, stage

    terminal = io.StringIO()
    monkeypatch.setattr(ui, '_memory_usage', lambda: (2 * 1024**3, 16 * 1024**3))
    dashboard = Dashboard()
    release = threading.Event()

    def workflow():
        dashboard.start()
        try:
            with stage('Scoring'), progress_bar(total=10, unit='orientations') as bar:
                dashboard.handle(logging.makeLogRecord({'msg': 'Scoring orientations'}))
                bar.update(3)
                release.wait(10)
                bar.update(7)
        finally:
            dashboard.close()

    app = OrientationDashboard(dashboard, workflow, 'test.yml')

    async def interact():
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                await _wait_for_dashboard(pilot, lambda:
                    'Scoring' in str(app.query_one('#stage-name', Static).render())
                    and app.query_one(RichLog).lines)
                memory = app.query_one('#memory-bar', ProgressBar)
                assert memory.progress / memory.total == 0.125
                assert '2.00 / 16.0 GiB' in str(app.query_one('#memory-label', Static).render())
                assert 'Scoring' in str(app.query_one('#stage-name', Static).render())
                assert app.query_one(RichLog).lines
                await pilot.click('#pause_log')
                assert not app.query_one(RichLog).auto_scroll
                await pilot.pause(0.25)
                await pilot.click('#pause_log')
                assert app.query_one(RichLog).auto_scroll
                await pilot.press('l')
                assert not app.query_one(RichLog).display
                app.query_one('#stages', DataTable).focus()
                await pilot.pause()
                app.query_one('#stages', DataTable).move_cursor(row=0)
                await pilot.press('enter')
                assert app.selected == 'Configuration'
                await pilot.press('f')
                assert app.selected is None
                await pilot.resize_terminal(80, 24)
                assert app.screen.has_class('compact')
                await pilot.press('q')
                assert dashboard.cancelled.is_set()
                release.set()
                await _wait_for_dashboard(pilot, lambda: app.sub_title == 'CANCELLED')
                assert app.is_running
                assert app.sub_title == 'CANCELLED'
                assert str(app.query_one('#cancel', Button).label) == 'Close'
                await pilot.click('#cancel')
        finally:
            release.set()

    asyncio.run(interact())
    assert isinstance(app.failure, KeyboardInterrupt)
    assert dashboard.stages['Scoring'].status == 'failed'
    monkeypatch.setattr(sys, 'stderr', terminal)
    with quiet_progress(True), progress_bar(total=1, desc='quiet', unit='item') as bar:
        bar.update(1)
        assert bar.disable
    assert terminal.getvalue() == ''
    with progress_bar(total=1, disable=True) as bar:
        assert bar is not dashboard


@pytest.mark.parametrize('fails', [False, True])
def test_dashboard_retains_completion_and_failure(fails):
    import asyncio
    from textual.widgets import Button, DataTable, RichLog, Static
    from hexrd.hedm._dashboard import OrientationDashboard
    from hexrd.hedm._progress import Dashboard, diagnostic, report_hkls, report_peaks, stage

    dashboard = Dashboard()

    def workflow():
        dashboard.start()
        try:
            with stage('Material'):
                report_hkls('Map', [[-1, 2, 3], [4, 0, 1]])
                report_hkls('Seed', [[-1, 2, 3]])
                report_peaks([-1, 2, 3], 0)
                if fails:
                    raise ValueError('Invalid material')
                diagnostic('Candidates', '2/3 (score > 50.0%)')
                diagnostic('Best trial', '100.0%')
                diagnostic('Grains', '1')
                dashboard.message = 'Found 3 grains'
        finally:
            dashboard.close()

    app = OrientationDashboard(dashboard, workflow, 'test.yml')

    async def interact():
        async with app.run_test(size=(80, 24)) as pilot:
            await _wait_for_dashboard(pilot, lambda:
                app.sub_title == ('FAILED' if fails else 'COMPLETE'))
            assert app.is_running and app.finished.is_set()
            assert app.sub_title == ('FAILED' if fails else 'COMPLETE')
            status = str(app.query_one('#status', Static).render())
            assert ('ValueError: Invalid material' if fails else 'Found 3 grains') in status
            elapsed = str(app.query_one('#elapsed', Static).render())
            await pilot.pause(0.2)
            app.refresh_progress()
            assert str(app.query_one('#elapsed', Static).render()) == elapsed
            assert str(app.query_one('#cancel', Button).label) == 'Close'
            if fails:
                log = ''.join(line.text for line in app.query_one(RichLog).lines)
                assert 'ValueError' in log and 'Invalid material' in log
            else:
                assert 'Candidates: 2/3 (score > 50.0%)' in str(app.query_one('#detail', Static).render())
                assert '100.0%' in str(app.query_one('#throughput', Static).render())
            app.query_one('#stages', DataTable).focus()
            app.query_one('#stages', DataTable).move_cursor(row=1)
            await pilot.press('enter')
            reflections = app.query_one('#reflections', DataTable)
            assert reflections.get_row('-1 2 3') == ['-1', '2', '3', '✓', '0']
            assert reflections.get_row('4 0 1') == ['4', '0', '1', '—', '—']
            assert reflections.row_count == 2
            assert 'HKLs:' not in str(app.query_one('#detail', Static).render())
            log = ''.join(line.text for line in app.query_one(RichLog).lines)
            assert 'Map HKLs:' not in log
            app.refresh_reflections(dashboard.hkls, {(-1, 2, 3): 12000})
            assert reflections.get_row('-1 2 3')[-1] == '12,000'
            assert reflections.row_count == 2
            await pilot.click('#reflections')
            assert app.selected == 'Material'
            await pilot.press('q')
    asyncio.run(interact())
    assert isinstance(app.failure, ValueError) if fails else app.failure is None


def test_scoring_caches_invalidate_maps_threshold_and_geometry(tmp_path, monkeypatch):
    import hexrd.hedm.find_orientations as fo

    args = _scoring_inputs(97, [0., 0., -1.])
    args[8] = np.array([-np.pi, np.pi])
    quats = np.random.default_rng(52).normal(size=(97, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    maps = SimpleNamespace(ring_maps=args[10], ring_ids=np.arange(2),
                           eta_edges=args[5], omega_edges=args[6])
    plane = SimpleNamespace(unexcluded_hkls=args[1][[0, 2]],
                            symm_hkls=[args[1][:2].T, args[1][2:].T],
                            B=args[2], wavelength=args[3])
    maps.plane_data = plane
    current = SimpleNamespace(**vars(plane))
    current.wavelength *= 2
    settings = SimpleNamespace(threshold=args[14],
        eta=SimpleNamespace(range=args[7].reshape(-1, 2), tolerance=2*np.pi/32),
        omega=Omega(period=np.array([-np.pi, np.pi]), tolerance=4*np.pi/21))
    experiment = SimpleNamespace(find_orientations=settings, max_workers=1,
        indexing_beam=args[4], eta_vector=np.array([1., 0, 0]), oscillation_stage=SimpleNamespace(chi=0.),
        analysis_dir=str(tmp_path))
    predict = native.scoreOrientations
    calls = []
    def record(*a):
        calls.append(1)
        return predict(*a)
    monkeypatch.setattr(native, 'scoreOrientations', record)
    for change in ('initial', 'cached', 'beam', 'tilt', 'eta', 'threshold', 'map', 'geometry', 'damaged', 'lazy'):
        if change == 'beam':
            experiment.indexing_beam = args[4] = np.array([.2, -.1, -1.])
        elif change == 'tilt':
            experiment.oscillation_stage.chi = .32
        elif change == 'eta':
            experiment.eta_vector = np.array([0., 1., 0.])
        elif change == 'threshold':
            settings.threshold = args[14] = 0.95
        elif change == 'map':
            args[10][:] = 1.
        elif change == 'geometry':
            plane.B[0, 0] *= 1.02
        elif change == 'damaged':
            (Path(fo._cache_dir(experiment))/'reflection-bins.npz').write_bytes(b'broken cache')
        elif change == 'lazy':
            (Path(fo._cache_dir(experiment))/'reflection-bins.npz').unlink()
            lazy = object.__new__(fo._LazyEtaOmegaMaps)
            lazy.__dict__.update(vars(maps))
            lazy._content_key = fo._map_key(maps)
            lazy.ring_maps = lambda: pytest.fail('cached scoring loaded dense maps')
            maps = lazy
        np.testing.assert_array_equal(fo.score_orientations(experiment, current, maps, quats.T),
                                      predict(*args, chi=experiment.oscillation_stage.chi,
                                              eta_reference=experiment.eta_vector))
        assert len(calls) == {'initial': 1, 'cached': 1, 'beam': 2, 'tilt': 3, 'eta': 4,
                              'threshold': 4, 'map': 4, 'geometry': 5, 'damaged': 6, 'lazy': 7}[change]


def test_cpp_ring_masks_preserve_multiple_blocks():
    tth = np.array([np.nan, 0., .1, .5, 1.])
    eta = np.array([-1, 0, 1, 2, 0])
    ranges = np.tile([0., .5], (130, 1))
    ranges[::3] = [.1, 1.]
    expected = np.zeros((3, len(tth)), dtype=np.int64)
    coverage = np.zeros((130, 3), dtype=bool)
    for ring, (lo, hi) in enumerate(ranges):
        for pixel, value in enumerate(tth):
            if eta[pixel] >= 0 and lo <= value <= hi:
                expected[ring//63, pixel] |= 1 << (ring%63)
                coverage[ring, eta[pixel]] = True
    masks, covered = native._ringMasks(tth, eta, ranges, 3)
    np.testing.assert_array_equal(masks, expected)
    np.testing.assert_array_equal(covered, coverage)


@pytest.mark.parametrize('extension', ['unicode', 'prefix', 'zip64', 'comment'])
def test_npz_index_reads_extended_archives(tmp_path, monkeypatch, extension):
    name = 'dátá' if extension == 'unicode' else 'data'
    expected = np.arange(8)
    stream = io.BytesIO()
    np.save(stream, expected)
    if extension == 'zip64':
        monkeypatch.setattr(zipfile, 'ZIP64_LIMIT', 20)
    path = tmp_path/'extended.npz'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(name+'.npy', stream.getvalue())
        if extension == 'comment':
            archive.comment = b'EOCD signature in a comment: PK\x05\x06'
    if extension == 'prefix':
        path.write_bytes(b'self-extracting-prefix'+path.read_bytes())
    with _NpzReader(path) as reader:
        np.testing.assert_array_equal(reader[name], expected)


def test_npz_reader_opens_empty_archive(tmp_path):
    path = tmp_path / 'empty.npz'
    np.savez(path)
    with _NpzReader(path) as reader:
        assert list(reader) == []


def test_npz_concurrent_frame_reads_keep_member_offsets(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / 'frames.npz'
    frames = {str(i): np.arange(1000) + i for i in range(16)}
    np.savez_compressed(path, **frames)
    names = list(frames) * 16
    with _NpzReader(path) as reader, ThreadPoolExecutor(4) as pool:
        for name, frame in zip(names, pool.map(reader.__getitem__, names)):
            np.testing.assert_array_equal(frame, frames[name])


def test_npz_reader_opens_frame_members_on_demand(tmp_path, monkeypatch):
    from hexrd.core.utils.npz import savez_compressed

    path = tmp_path/'frames.npz'
    savez_compressed(path, shape=np.array([2, 3]), dtype=np.array(b'uint16'),
                      nframes=np.array(1), omega=np.array([[0., 1.]]),
                      **{'0_data': np.array([40000], dtype=np.uint16)})
    opened = []
    original = zipfile.ZipExtFile.__init__

    def track(reader, stream, mode, member, *args, **kwargs):
        opened.append(member.filename)
        original(reader, stream, mode, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipExtFile, '__init__', track)
    with _NpzReader(path) as reader:
        assert '0_data' in reader and 'omega' in reader and opened == []
        np.testing.assert_array_equal(reader['omega'], [[0., 1.]])
        assert opened == ['omega.npy']
        np.testing.assert_array_equal(reader['0_data'], [40000])
        assert opened == ['omega.npy', '0_data.npy']
    with np.load(path) as reader:
        np.testing.assert_array_equal(reader['0_data'], [40000])


def test_scoring_cache_views_outlive_reader_and_support_unaligned_bins(tmp_path):
    from hexrd.core.utils.npz import load_array_cache, save_array_cache

    path = tmp_path/'cache.npz'
    expected = np.array([[[0, -1], [1, 2]]], dtype=np.int32)
    save_array_cache(path, 'key', bins=expected)
    data = load_array_cache(path, 'key', mmap=True)
    assert not data['bins'].flags.writeable
    np.testing.assert_array_equal(data['bins'], expected)
    # NPY data inside ZIP members need not satisfy native int32 alignment.
    raw = bytearray(1+expected.nbytes)
    bins = np.ndarray(expected.shape, dtype=np.int32, buffer=raw, offset=1)
    bins[:] = expected
    assert not bins.flags.aligned
    status = np.array([[[1, -1, 0]]], dtype=np.int8)
    np.testing.assert_array_equal(native._scoreOrientationBins(bins, status), [.5])
    np.testing.assert_array_equal(native._scoreOrientationBins(data['bins'], status), [.5])
