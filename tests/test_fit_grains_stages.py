"""Behavioral checks for the public fitting stages and execution boundaries."""

from contextlib import nullcontext
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
from time import sleep
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.material.crystallography import PlaneData
from hexrd.hedm.experiment import FitGrains, FitGrainsTolerance
from hexrd.hedm import fitgrains as fg
from hexrd.hedm.grain_data import GrainData, grains_from_orientations


@pytest.fixture
def context(tmp_path: Path) -> fg.FitGrainsContext:
    settings = FitGrains.from_dict(
        {
            'threshold': 25,
            'tolerance': {'tth': [1.0, 0.5], 'eta': [2.0, 1.0], 'omega': [3.0, 2.0]},
        },
        str,
    )
    instrument = MagicMock(spec=HEDMInstrument)
    instrument.detectors = {
        'panel': SimpleNamespace(
            saturation_level=100.0, pixel_size_col=0.1, pixel_size_row=0.2
        )
    }
    plane_data = MagicMock(spec=PlaneData)
    plane_data.latVecOps = {'B': np.eye(3)}
    plane_data.wavelength = 0.5
    series = MagicMock(spec=OmegaImageSeries)
    series.metadata = {'omega': np.array([[0.0, 1.0]])}
    series.omega = series.metadata['omega']
    series.nwedges = 1
    return fg.FitGrainsContext(
        plane_data,
        instrument,
        {'panel': series},
        settings,
        np.array([[-np.pi, np.pi]]),
        np.array([0.0, 2 * np.pi]),
        str(tmp_path),
        False,
        True,
    )


def spots(n: int = 14) -> fg.SpotResults:
    angles = np.zeros((n, 2, 3))  # predicted and measured, independently mutable
    xy = np.zeros((n, 2, 2))
    return {
        'panel': [[i, 0, np.ones(3), 10.0, 10.0, *angles[i], *xy[i]] for i in range(n)]
    }


@pytest.mark.parametrize('distorted', [False, True])
def test_fit_material_detector_cutoff(distorted: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from hexrd.core.distortion.ge_41rt import GE_41RT
    from hexrd.core.instrument import PlanarDetector

    panel = PlanarDetector(rows=19, cols=31, tilt=np.array([.1, .2, -.1]),
                           tvec=np.array([1., -2., -95.]),
                           distortion=GE_41RT([.1, .05, .02, 2., 2., 2.]) if distorted else None)
    instrument = MagicMock(spec=HEDMInstrument)
    instrument.detectors = {'panel': panel}
    limit = fg.max_tth(instrument)
    full = MagicMock(wraps=fg.max_tth)
    monkeypatch.setattr(fg, 'max_tth', full)
    planes = MagicMock(spec=PlaneData)
    for factors, calls in (([.4, .9], 0), ([.4, 1.], 1), ([.4, 1.1], 2)):
        angles = limit * np.array(factors)
        planes.getTTh.return_value = angles
        cutoff = fg._fit_tth_limit(instrument, planes)
        planes.getTTh.assert_called_with(allHKLs=True)
        np.testing.assert_array_equal(angles > cutoff, angles > limit)
        assert full.call_count == calls

    monkeypatch.setattr(panel, 'pixel_angles', lambda: (np.array([.01]), np.array([0.])))
    assert fg._fit_tth_limit(instrument, planes) == .01


@pytest.mark.parametrize(
    'selection, expected', [(None, [9, 2]), ([2, 9], [9, 2]), ([], [])]
)
def test_selection_owns_parameters(selection, expected) -> None:
    table = np.zeros((2, 21))
    table[:, 0] = [9, 2]
    selected = fg.select_grains(table, selection)
    assert selected[:, 0].tolist() == expected
    assert not np.shares_memory(selected, table)


@pytest.mark.parametrize(
    'column,value,selection,width',
    [
        (0, 9, None, 15),
        (0, 0.5, None, 15),
        (0, np.nan, None, 15),
        (3, np.nan, None, 15),
        (0, 2, [1], 15),
        (0, 2, None, 14),
    ],
    ids=['duplicate', 'fractional', 'nan_id', 'nan_parameter', 'missing', 'columns'],
)
def test_invalid_grain_inputs(
    column: int, value: float, selection: list | None, width: int
) -> None:
    table = np.zeros((2, width))
    table[:, 0] = [2, 9]
    table[0, column] = value
    with pytest.raises(ValueError):
        fg.select_grains(table, selection)


def test_empty_selection_does_not_load_data() -> None:
    from contextlib import closing
    from hexrd.hedm._progress import Dashboard

    experiment = MagicMock()
    with closing(Dashboard(fitting=True)) as dashboard:
        dashboard.start()
        for extra in (False, True):
            result = fg.fit_grains(experiment, np.zeros((0, 15)), return_pull_spots_data=extra)
            assert result == (([], {}) if extra else [])
        for name in ('Detector images', 'Predict reflections', 'Fit grains'):
            item = dashboard.stages[name]
            assert item.status == 'skipped' and item.started == item.elapsed == 0
    assert not experiment.mock_calls


@pytest.mark.parametrize(
    'model, settings',
    [
        (FitGrainsTolerance, {'tth': [], 'eta': [], 'omega': []}),
        (FitGrainsTolerance, {'tth': [1, 2], 'eta': [1], 'omega': [1]}),
        (FitGrainsTolerance, {'tth': [-1], 'eta': [1], 'omega': [1]}),
        (FitGrains, {'npdiv': 0}),
        (FitGrains, {'refit': [1]}),
        (FitGrains, {'image_cache': {'mode': 'unknown'}}),
    ],
)
def test_invalid_configuration(model, settings: dict) -> None:
    with pytest.raises(ValidationError):
        if model is FitGrains:
            model.from_dict(settings, str)
        else:
            model.from_dict(settings)


def test_missing_fit_settings_are_allowed_for_indexing() -> None:
    settings = FitGrains.from_dict({}, str)
    with pytest.raises(ValueError, match='requires'):
        settings.tolerance.iterations()
    assert (
        FitGrainsTolerance.from_dict({'tth': 1, 'eta': 2, 'omega': 3}).iterations()
        == [(1.0, 2.0, 3.0)] * 2
    )


def test_fit_schedule_and_input_ownership(context, monkeypatch) -> None:
    extracted = spots()
    context.instrument.pull_spots.return_value = ([True] * 14, extracted)
    parameters = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    initial = parameters.copy()

    def fit(values, *args):
        values[0] += 0.1
        return values

    monkeypatch.setattr(
        fg.FitGrainsContext,
        'problem',
        lambda *a: SimpleNamespace(fit=fit, chisq=lambda *a: 0.25),
    )
    result = fg.fit_grain(91, parameters, context)
    np.testing.assert_array_equal(parameters, initial)
    assert result.grain_id == 91 and result.chisq == 0.25 and result.completeness == 1.0
    assert result.parameters[0] == 0.2
    assert result.spots[1] == extracted
    calls = context.instrument.pull_spots.call_args_list
    assert [
        (c.kwargs['tth_tol'], c.kwargs['eta_tol'], c.kwargs['ome_tol']) for c in calls
    ] == [(1.0, 2.0, 3.0), (0.5, 1.0, 2.0)]
    assert all(c.kwargs['filename'] is None for c in calls)


@pytest.mark.parametrize('write_spots', [False, True])
def test_extract_exposes_filtered_and_raw_observations(
    context, write_spots: bool
) -> None:
    context = replace(context, write_spots_files=write_spots)
    records = spots()
    records['panel'][0][0], records['panel'][1][4] = -1, 100.0
    context.instrument.pull_spots.return_value = ([True] * 14, records)
    observations, raw = context.extract(91, np.ones(12), (1.0, 2.0, 3.0))
    assert observations.count == 12 and observations.detected_count == 13
    assert observations.predicted_count == 14 and raw[1] is records
    kwargs = context.instrument.pull_spots.call_args.kwargs
    assert kwargs['filename'] == ('spots_00091.out' if write_spots else None)


def test_later_pass_with_insufficient_spots_stops_refit(context, monkeypatch) -> None:
    context = replace(context, settings=replace(context.settings, refit=(2.0, 1.0)))
    context.instrument.pull_spots.side_effect = [
        ([True] * 14, spots()),
        ([True], spots(1)),
    ]
    fit = MagicMock(side_effect=lambda values, *a: values)
    score = MagicMock(return_value=0.25)
    monkeypatch.setattr(
        fg.FitGrainsContext,
        'problem',
        lambda *a: SimpleNamespace(fit=fit, chisq=score),
    )
    with pytest.warns(RuntimeWarning, match='Not enough'):
        result = fg.fit_grain(9, np.ones(12), context)
    assert result.chisq == np.inf
    assert fit.call_count == score.call_count == 1


def test_extraction_only_and_insufficient_eligible_observations(context, monkeypatch):
    parameters = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    settings = replace(context.settings, do_fit=False, refit=(2., 1.))
    context = replace(context, settings=settings)
    records = spots(15)
    context.instrument.pull_spots.return_value = ([True] * 15, records)
    problem = MagicMock()
    problem.chisq.return_value = .25
    monkeypatch.setattr(fg.FitGrainsContext, 'problem', lambda *args: problem)
    result = fg.fit_grain(9, parameters, context)
    np.testing.assert_array_equal(result.parameters, parameters)
    assert result.chisq == .25 and context.instrument.pull_spots.call_count == 2
    problem.fit.assert_not_called()
    for spot in records['panel'][3:]:
        spot[4] = 100
    with pytest.warns(RuntimeWarning, match='15 detected, 3 eligible'):
        result = fg.fit_grain(9, parameters, replace(context, settings=replace(settings, do_fit=True)))
    assert result.completeness == 1 and result.chisq == np.inf
    np.testing.assert_array_equal(result.parameters, parameters)
    problem.fit.assert_not_called()


def test_panels_use_their_own_omega_windows_and_refit_steps():
    from hexrd.core import imageseries
    from hexrd.hedm.fitting.grains import ReflectionData
    from hexrd.hedm.spots import predict_spots

    instrument = MagicMock(spec=HEDMInstrument)
    instrument.detectors = dict.fromkeys(('a', 'b'), SimpleNamespace(pixel_size_row=.1, pixel_size_col=.2))
    scans = {}
    for name, start, step in [('a', 0., 1.), ('b', 20., .25)]:
        edges = start + step * np.arange(3)
        scans[name] = OmegaImageSeries(imageseries.open(
            None, 'array', data=np.zeros((2, 2, 2)), meta={'omega': np.column_stack((edges[:-1], edges[1:]))}))

    def simulate(planes, grains, eta_ranges, ome_ranges, ome_period):
        values = np.asarray(ome_ranges)
        return dict.fromkeys(scans, tuple([values] for _ in range(5)))

    instrument.simulate_rotation_series.side_effect = simulate
    geometry, = predict_spots(instrument, MagicMock(), [np.ones(12)], scans, [], (0., 2*np.pi))
    for name, expected in [('a', [0., 2.]), ('b', [20., 20.5])]:
        np.testing.assert_allclose(np.degrees(geometry[name].angles[0]), expected)
    measured = ReflectionData(np.ones((3, 1)), np.zeros((1, 3)))
    observed = fg.GrainObservations(dict.fromkeys(scans, measured), 2, 2)
    calculated = dict.fromkeys(scans, np.array([[0., 0., np.radians(.5)]]))
    kept = fg.refine_valid_reflections(observed, calculated, instrument, scans, (1., 1.))
    assert len(kept.panels['a']) == 1 and len(kept.panels['b']) == 0


@pytest.mark.parametrize('omega,message', [
    ([[0., 1.], [1., 1.5]], 'one omega step'),
    ([[0., 1.], [360., 361.]], 'Repeated omega'),
    ([[0., 181.], [181., 362.]], 'one turn'),
])
def test_fit_rejects_ambiguous_frame_sampling(omega, message):
    from hexrd.core import imageseries
    from hexrd.hedm.spots import _omega_step
    series = OmegaImageSeries(imageseries.open(
        None, 'array', data=np.zeros((len(omega), 1, 1)), meta={'omega': np.asarray(omega)}))
    with pytest.raises(ValueError, match=message):
        _omega_step(series)


@pytest.mark.parametrize('eta', [[1., 0., 0.], [0., 1., 0.]])
def test_fit_samples_physical_rectangular_detector_pixels(eta):
    from hexrd.core.instrument import PlanarDetector
    from hexrd.hedm.xrdutil import make_reflection_patches

    panel = PlanarDetector(rows=128, cols=96, pixel_size=(.3, .7), tvec=[0., 0., -100.], evec=np.array(eta))
    cfg = panel.config_dict(chi=.13, tvec=np.zeros(3))
    angles = np.radians([[3., 23.], [4., -33.]])
    sizes = np.radians(np.full_like(angles, .08))
    options = dict(eta_vector=panel.evec, detector_edges=(panel.row_edge_vec, panel.col_edge_vec), npdiv=2)
    full = list(make_reflection_patches(cfg, angles, sizes, **options))
    fast = make_reflection_patches(cfg, angles, sizes, full_output=False, pixels_only=True, **options)
    for measured, shortcut in zip(full, fast, strict=True):
        xy = np.column_stack([v.ravel() for v in measured[4]])
        ij = panel.cartToPixel(xy, pixels=True)
        for patch in (measured, shortcut):
            np.testing.assert_array_equal(np.column_stack([v.ravel() for v in patch[-1]]), ij)


def test_refinement_recovers_known_oblique_lattice_and_calibrated_geometry():
    from scipy.spatial.transform import Rotation
    from hexrd.core.transforms import xfcapi
    from hexrd.hedm.fitting.grains import GrainFitProblem, ReflectionData

    instrument = HEDMInstrument()
    instrument.chi = .17
    instrument.tvec = np.array([.2, -.15, .1])
    instrument.beam_vector = np.array([84., 88.])
    instrument.eta_vector = np.array([0., 1., 0.])
    name, panel = next(iter(instrument.detectors.items()))
    panel.tilt = np.array([.02, -.03, .04])
    panel.tvec = np.array([11., -7., -260.])
    truth = np.array([.24, -.38, .17, .08, -.13, .05, 1.002, .997, 1.001, .0006, -.0007, .0008])
    bmat = np.array([[.29, -.035, .021], [0., .23, -.045], [0., 0., .27]])
    hkls = np.array([(h, k, l) for h in (-2, -1, 1, 2) for k in (-1, 1) for l in (-2, 0, 2)])
    crystal = Rotation.from_rotvec(truth[:3]).as_matrix()
    solutions = xfcapi.oscill_angles_of_hkls(hkls, instrument.chi, crystal, bmat, .16,
                                             truth[6:], instrument.beam_vector, instrument.eta_vector)
    angles, h = np.vstack(solutions), np.tile(hkls, (2, 1))
    visible = np.isfinite(angles).all(axis=1)
    tth, eta, omega = angles[visible].T
    beam = instrument.beam_vector
    x = instrument.eta_vector - (beam @ instrument.eta_vector) * beam
    x /= np.linalg.norm(x)
    y = np.cross(-beam, x)
    rays = (np.outer(np.sin(tth) * np.cos(eta), x) + np.outer(np.sin(tth) * np.sin(eta), y)
            + np.outer(np.cos(tth), beam))
    stage = Rotation.from_rotvec([instrument.chi, 0., 0.]) * Rotation.from_rotvec(
        np.column_stack([np.zeros_like(omega), omega, np.zeros_like(omega)]))
    origins = instrument.tvec + stage.apply(truth[3:6])
    normal = panel.rmat[:, 2]
    distance = ((panel.tvec - origins) @ normal) / (rays @ normal)
    xy = ((origins + distance[:, None] * rays - panel.tvec) @ panel.rmat)[:, :2]
    np.testing.assert_allclose(instrument._get_meas_xy(panel, angles[visible], crystal, truth[3:6]), xy, atol=1e-10)
    measured = ReflectionData(h[visible].T, np.column_stack((xy, omega)))
    problem = GrainFitProblem(instrument, {name: measured}, bmat, .16)
    np.testing.assert_allclose(problem.residual(truth), 0., atol=1e-10)
    seed = truth + np.random.default_rng(91).normal(scale=2e-4, size=12)
    np.testing.assert_allclose(problem.fit(seed), truth, rtol=0, atol=1e-8)


def test_overlap_saturation_and_completeness(context, tmp_path) -> None:
    extracted = spots(4)
    extracted['panel'][3][0] = -1
    extracted['panel'][2][4] = 100.0
    extracted['panel'][1][7] = np.array([0.1, 0.2])
    directory = tmp_path / 'panel'
    directory.mkdir()
    archive = directory / fg.OVERLAP_TABLE_FILE
    # Two different grains sharing a reflection ID must not affect each other.
    np.savez(archive, rings=np.array([[[9, 0], [3, 1]]]))
    filtered = fg.determine_valid_reflections(
        extracted, context.instrument, tmp_path, grain_id=9
    )
    np.testing.assert_array_equal(filtered.panels['panel'].xyo, [[0.1, 0.2, 0.0]])
    np.testing.assert_array_equal(filtered.panels['panel'].hkls, np.ones((3, 1)))
    assert filtered.detected_count == 3 and filtered.completeness == 0.75
    assert filtered.count == 1 and filtered.predicted_count == 4
    with pytest.raises(ValueError, match='grain_id'):
        fg.determine_valid_reflections(extracted, context.instrument, tmp_path)
    with pytest.raises(RuntimeError, match='reflections is 0'):
        fg.determine_valid_reflections(
            {'panel': []}, context.instrument, tmp_path, grain_id=9
        )
    for dtype, count in [(int, 0), (float, 0), (str, 2)]:
        np.savez(archive, rings=np.array([[[9, 0], [9, 1]]], dtype=dtype))
        assert fg.determine_valid_reflections(
            extracted, context.instrument, tmp_path, grain_id=9
        ).count == count
    np.savez(archive, first=np.array([[[9, 0], [3, 1]]], dtype=np.int8),
             second=np.array([[[3, 0], [9, 1]]], dtype=np.int64))
    assert fg.determine_valid_reflections(extracted, context.instrument, tmp_path, grain_id=9).count == 0
    np.savez(archive, rings=np.arange(4))
    with pytest.raises(IndexError):
        fg.determine_valid_reflections(extracted, context.instrument, tmp_path, grain_id=9)


def test_large_overlap_archives_stream(context, tmp_path, monkeypatch) -> None:
    directory = tmp_path / 'panel'
    directory.mkdir()
    archive = directory / fg.OVERLAP_TABLE_FILE
    np.savez_compressed(archive, rings=np.zeros((1, 4096, 2), dtype=int))
    monkeypatch.setattr(fg, '_OVERLAP_INDEX_BYTES', archive.stat().st_size)
    assert fg._overlap_index(archive.read_bytes()) is None
    monkeypatch.setattr(fg, '_OVERLAP_INDEX_BYTES', 1)
    monkeypatch.setattr(fg, '_overlap_index', MagicMock(side_effect=AssertionError))
    result = fg.determine_valid_reflections(spots(3), context.instrument, tmp_path, grain_id=0)
    assert result.count == 2


def test_refit_thresholds(context) -> None:
    extracted = spots(3)
    extracted = fg.GrainObservations(
        {k: fg.ReflectionData.from_spots(v) for k, v in extracted.items()}, 3, 3
    )
    calculated = {
        'panel': np.array([[0.0, 0.0, 0.0], [0.11, 0.0, 0.0], [0.0, 0.21, 0.0]])
    }
    filtered = fg.refine_valid_reflections(
        extracted, calculated, context.instrument, context.image_series, (1.0, 1.0)
    )
    assert filtered.count == 1 and len(filtered.panels['panel']) == 1
    assert filtered.completeness == 1.0 and filtered.detected_count == 3


@pytest.mark.parametrize('failure', [None, 'write', 'publish', 'publish without hardlinks'])
def test_fit_writers_overlap_and_preserve_previous_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None,
) -> None:
    from threading import Event
    from hexrd.core.instrument import GrainDataWriter

    experiment = SimpleNamespace(analysis_dir=str(tmp_path), max_workers=2,
                                 instrument=SimpleNamespace(detectors={}))
    params = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    fits = [(17, .9, .2, params), (4, .7, .3, params)]
    text, binary = tmp_path / 'fit.txt', tmp_path / 'fit.npz'
    for path in (text, binary):
        path.write_bytes(b'previous fit')
    archive_started, row_written = Event(), Event()
    dump, save, replace_file = GrainDataWriter.dump_row, GrainData.save, Path.replace

    def write_row(writer, row):
        assert archive_started.wait(5)
        row_written.set()
        return dump(writer, row)

    def write_archive(data: GrainData, path: Path) -> None:
        archive_started.set()
        assert row_written.wait(5)
        save(data, path)
        if failure == 'write':
            raise OSError('write')

    def publish(path: Path, dest: Path) -> Path:
        if failure and failure.startswith('publish') and dest == binary and path.name == binary.name:
            raise OSError(failure)
        return replace_file(path, dest)

    monkeypatch.setattr(GrainDataWriter, 'dump_row', write_row)
    monkeypatch.setattr(GrainData, 'save', write_archive)
    monkeypatch.setattr(Path, 'replace', publish)
    if failure == 'publish without hardlinks':
        monkeypatch.setattr(Path, 'hardlink_to', MagicMock(side_effect=OSError('hardlinks unavailable')))
    if failure:
        with pytest.raises(OSError, match=failure):
            fg.write_results(fits, experiment, text.name, 'fit')
        assert text.read_bytes() == binary.read_bytes() == b'previous fit'
    else:
        fg.write_results(fits, experiment, text.name, 'fit')
        assert GrainData.load(binary).id.tolist() == [17, 4]
        assert GrainData.from_grains_out(text).id.tolist() == [17, 4]
    assert set(tmp_path.iterdir()) == {text, binary}


@pytest.mark.parametrize('empty', [False, True])
def test_output_roundtrip(tmp_path, empty: bool) -> None:
    table = grains_from_orientations(np.array([[1.0], [0.0], [0.0], [0.0]]))
    experiment = SimpleNamespace(
        analysis_dir=str(tmp_path),
        instrument=SimpleNamespace(detectors={'panel': None}),
    )
    fg.write_results([] if empty else [(5, 1.0, 0.1, table[0, 3:15])], experiment)
    from_npz = GrainData.load(tmp_path / 'grains.npz')
    with pytest.warns(UserWarning, match='no data') if empty else nullcontext():
        from_text = GrainData.from_grains_out(tmp_path / 'grains.out')
    assert from_npz.id.tolist() == from_text.id.tolist() == ([] if empty else [5])
    if empty:
        assert from_npz.num_grains == 0 and from_npz.quaternions.shape == (0, 4)
    np.testing.assert_array_equal(from_npz.inv_Vs, from_text.inv_Vs)


@pytest.mark.parametrize('workers, cancel', [(1, False), (2, False), (2, True)])
def test_failure_and_cancellation_cleanup(
    context, monkeypatch, workers: int, cancel: bool
) -> None:
    if 'fork' not in mp.get_all_start_methods():
        pytest.skip('Mock instrument is inherited by fork workers')
    monkeypatch.setattr(fg.constants, 'mp_context', mp.get_context('fork'))
    context.instrument.pull_spots.side_effect = RuntimeError('bad frame')
    monkeypatch.setattr(fg, 'fit_image_series', lambda *args: context.image_series)
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    children = {p.pid for p in mp.active_children()}
    with nullcontext() if cancel else pytest.raises(RuntimeError, match='bad frame'):
        result = fg.fit_grains(
            SimpleNamespace(max_workers=workers, fit_grains=context.settings),
            np.c_[[1, 2], np.zeros((2, 14))],
            check_if_canceled_func=(lambda: True) if cancel else None,
        )
        assert result is None
    assert {p.pid for p in mp.active_children()} == children
    assert fg._worker_context is None


@pytest.mark.skipif('fork' not in mp.get_all_start_methods(), reason='Test uses an inherited instrument')
@pytest.mark.parametrize('mode', ['headless', 'dashboard', 'cancel'])
def test_inflight_worker_loss_or_cancellation(context, monkeypatch, mode: str) -> None:
    processes = mp.get_context('fork')
    started = processes.Event()
    children = {p.pid for p in mp.active_children()}

    def pull(*args, **kwargs) -> None:
        if mode == 'cancel':
            started.set()
            sleep(15)  # The coordinator must terminate this active fit.
        else:
            os._exit(27)

    def timed_out(*args) -> None:
        pytest.fail('Coordinator hung waiting for a worker')

    context.instrument.pull_spots.side_effect = pull
    monkeypatch.setattr(fg, 'fit_image_series', lambda *args: context.image_series)
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    monkeypatch.setattr(fg.constants, 'mp_context', processes)
    previous = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(10)
    try:
        with nullcontext() if mode == 'cancel' else pytest.raises(BrokenProcessPool):
            assert fg.fit_grains(
                SimpleNamespace(max_workers=2, fit_grains=context.settings), np.c_[[1, 2], np.zeros((2, 14))],
                check_if_canceled_func=started.is_set if mode != 'headless' else None,
            ) is None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    assert {p.pid for p in mp.active_children()} == children


class _StudyProbe(SimpleNamespace):
    def extract(self, grain_id: int, *args: object) -> tuple[fg.GrainObservations, None]:
        from ctypes import CDLL

        os.write(2, f'worker {os.getpid()} grain {grain_id}\n'.encode())
        CDLL('ucrtbase' if sys.platform == 'win32' else None).printf(f'buffered {grain_id}'.encode())
        if grain_id == 3:
            Path(self.analysis_dir, 'running').touch()
            sleep(15)
            raise AssertionError('The active study was not interrupted')
        return fg.GrainObservations({}, 0, 1), None


def test_sweep_worker_reuse_logs_and_cancellation(tmp_path: Path, context: fg.FitGrainsContext) -> None:
    scan = fg.SpotImageSeries(None, '', np.zeros(1, dtype=int))
    probe = _StudyProbe(image_series={'det': SimpleNamespace(_adapter=scan)}, settings=context.settings,
                        analysis_dir=tmp_path, return_pull_spots_data=False, prepare_output_row=False)
    children = {p.pid for p in mp.active_children()}
    with fg.FitGrainsSession() as session:
        pid = session.worker().submit(os.getpid).result(timeout=15)
        for grain_id in (1, 2, 3):
            log = tmp_path / f'study-{grain_id}.log'
            token = fg.study_log.set((str(log), ('stdout', 'stderr')))
            table = np.zeros((1, 15))
            table[0, 0] = grain_id
            try:
                with fg._fit_rows(table, probe, 1, (tmp_path / 'running').exists,
                                  mp.get_context('spawn'), session=session) as fits:
                    assert fits is not None
                    assert [row.grain_id for row in fits] == ([grain_id] if grain_id < 3 else [])
            finally:
                fg.study_log.reset(token)
            contents = log.read_text()
            assert f'worker {pid} grain {grain_id}\n' in contents and contents.count('worker ') == 1
            assert ('RuntimeWarning: Not enough valid reflections' in contents) == (grain_id < 3)
            if grain_id < 3:
                assert f'buffered {grain_id}' in contents
        assert {p.pid for p in mp.active_children()} == children
        # Some instrument plugins carry locks that can only be transferred at spawn.
        probe.lock = mp.get_context('spawn').Lock()
        table[0, 0] = 4
        with fg._fit_rows(table, probe, 1, lambda: False, mp.get_context('spawn'), session=session) as fits:
            assert fits is not None and [row.grain_id for row in fits] == [4]
        assert {p.pid for p in mp.active_children()} == children


def test_columnar_spots_match_records_and_text(context: fg.FitGrainsContext, tmp_path: Path) -> None:
    from hexrd.hedm.spots import SpotTable, _write_summaries

    ids = np.array([-100, 1, 2])
    intensity = np.array([np.nan, 11, 101])
    angles = np.arange(9, dtype=float).reshape(3, 3)
    xy = angles[:, :2]
    table = SpotTable(ids, ids + .5, angles - .25, intensity, intensity, angles,
                      angles, xy, xy, np.dtype(np.uint16))
    records = table.records()
    assert type(records[0][3]) is float and np.isnan(records[0][3])
    assert isinstance(records[1][3], np.uint64) and isinstance(records[1][4], np.uint16)
    for name, data in [('records', records), ('columns', table)]:
        _write_summaries(tmp_path / name, data)
    assert (tmp_path / 'columns').read_bytes() == (tmp_path / 'records').read_bytes()
    obs = fg.determine_valid_reflections({'panel': table}, context.instrument, tmp_path)
    assert obs.detected_count == 2 and obs.predicted_count == 3 and obs.count == 1
    np.testing.assert_array_equal(obs.panels['panel'].hkls.T, table.hkls[1:2])
    np.testing.assert_array_equal(obs.panels['panel'].xyo, table.measured_angles[1:2])
