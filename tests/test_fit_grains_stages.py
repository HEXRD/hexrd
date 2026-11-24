"""Behavioral checks for the public fitting stages and execution boundaries."""

from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.material.crystallography import PlaneData
from hexrd.hedm.experiment import FitGrains, FitGrainsTolerance, ImageCache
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
    return {
        'panel': [
            [
                i,
                0,
                np.ones(3),
                10.0,
                10.0,
                np.zeros(3),
                np.zeros(3),
                np.zeros(2),
                np.zeros(2),
            ]
            for i in range(n)
        ]
    }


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
    'case', ['duplicate', 'fractional', 'nan_id', 'nan_parameter', 'missing', 'columns']
)
def test_invalid_grain_inputs(case: str) -> None:
    table = np.zeros((2, 15))
    table[:, 0] = [2, 9]
    selection = None
    if case == 'duplicate':
        table[:, 0] = 2
    elif case == 'fractional':
        table[0, 0] = 0.5
    elif case == 'nan_id':
        table[0, 0] = np.nan
    elif case == 'nan_parameter':
        table[0, 3] = np.nan
    elif case == 'missing':
        selection = [1]
    else:
        table = table[:, :14]
    with pytest.raises(ValueError):
        fg.select_grains(table, selection)


def test_empty_selection_does_not_load_data() -> None:
    experiment = MagicMock()
    for extra in (False, True):
        result = fg.fit_grains(
            experiment, np.zeros((0, 15)), return_pull_spots_data=extra
        )
        assert result == (([], {}) if extra else [])
    assert not experiment.mock_calls


@pytest.mark.parametrize(
    'tolerances',
    [
        {'tth': [], 'eta': [], 'omega': []},
        {'tth': [1, 2], 'eta': [1], 'omega': [1]},
        {'tth': [-1], 'eta': [1], 'omega': [1]},
    ],
)
def test_invalid_tolerance_schedules(tolerances: dict) -> None:
    with pytest.raises(ValidationError):
        FitGrainsTolerance.from_dict(tolerances)


def test_missing_fit_settings_are_allowed_for_indexing() -> None:
    settings = FitGrains.from_dict({}, str)
    with pytest.raises(ValueError, match='requires'):
        settings.tolerance.iterations()
    assert (
        FitGrainsTolerance.from_dict({'tth': 1, 'eta': 2, 'omega': 3}).iterations()
        == [(1.0, 2.0, 3.0)] * 2
    )


@pytest.mark.parametrize(
    'settings', [{'npdiv': 0}, {'refit': [1]}, {'image_cache': {'mode': 'unknown'}}]
)
def test_pydantic_configuration_validation(settings: dict) -> None:
    with pytest.raises(ValidationError):
        FitGrains.from_dict(settings, str)


def test_fit_schedule_and_input_ownership(context, monkeypatch) -> None:
    extracted = spots()
    context.instrument.pull_spots.return_value = ([True] * 14, extracted)
    parameters = np.r_[np.zeros(6), np.ones(3), np.zeros(3)]
    initial = parameters.copy()

    def fit(values, *args):
        values[0] += 0.1
        return values

    monkeypatch.setattr(fg, 'fitGrain', fit)
    monkeypatch.setattr(fg, 'objFuncFitGrain', lambda *a, **k: 0.25)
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


def test_later_pass_with_insufficient_spots_stops_refit(context, monkeypatch) -> None:
    context = replace(context, settings=replace(context.settings, refit=(2.0, 1.0)))
    context.instrument.pull_spots.side_effect = [
        ([True] * 14, spots()),
        ([True], spots(1)),
    ]
    fit = MagicMock(side_effect=lambda values, *a: values)
    score = MagicMock(return_value=0.25)
    monkeypatch.setattr(fg, 'fitGrain', fit)
    monkeypatch.setattr(fg, 'objFuncFitGrain', score)
    with pytest.warns(RuntimeWarning, match='Not enough'):
        result = fg.fit_grain(9, np.ones(12), context)
    assert result.chisq == np.inf
    assert fit.call_count == score.call_count == 1


def test_overlap_saturation_and_completeness(context, tmp_path) -> None:
    extracted = spots(4)
    extracted['panel'][3][0] = -1
    extracted['panel'][2][4] = 100.0
    directory = tmp_path / 'panel'
    directory.mkdir()
    # Two different grains sharing a reflection ID must not affect each other.
    np.savez(directory / fg.OVERLAP_TABLE_FILE, rings=np.array([[[9, 0], [3, 1]]]))
    filtered, count, completeness = fg.determine_valid_reflections(
        extracted, context.instrument, tmp_path, grain_id=9
    )
    assert [spot[0] for spot in filtered['panel']] == [1]
    assert count == 3 and completeness == 0.75
    with pytest.raises(ValueError, match='grain_id'):
        fg.determine_valid_reflections(extracted, context.instrument, tmp_path)
    with pytest.raises(RuntimeError, match='reflections is 0'):
        fg.determine_valid_reflections(
            {'panel': []}, context.instrument, tmp_path, grain_id=9
        )


def test_refit_thresholds(context) -> None:
    extracted = spots(3)
    calculated = {
        'panel': {
            'calc_xy': np.array([[0.0, 0.0], [0.11, 0.0], [0.0, 0.21]]),
            'calc_omes': np.zeros(3),
        }
    }
    filtered, count = fg.refine_valid_reflections(
        extracted, calculated, context.instrument, context.image_series, (1.0, 1.0)
    )
    assert count == 1 and len(filtered['panel']) == 1


def test_single_grain_output_roundtrip(tmp_path) -> None:
    table = grains_from_orientations(np.array([[1.0], [0.0], [0.0], [0.0]]))
    experiment = SimpleNamespace(
        analysis_dir=str(tmp_path),
        instrument=SimpleNamespace(detectors={'panel': None}),
    )
    fg.write_results([(5, 1.0, 0.1, table[0, 3:15])], experiment)
    from_text = GrainData.from_grains_out(tmp_path / 'grains.out')
    from_npz = GrainData.load(tmp_path / 'grains.npz')
    assert from_text.id.tolist() == from_npz.id.tolist() == [5]
    np.testing.assert_array_equal(from_text.inv_Vs, from_npz.inv_Vs)


def test_empty_output_roundtrip(tmp_path) -> None:
    experiment = SimpleNamespace(
        analysis_dir=str(tmp_path), instrument=SimpleNamespace(detectors={})
    )
    fg.write_results([], experiment)
    empty = GrainData.load(tmp_path / 'grains.npz')
    assert empty.num_grains == 0 and empty.quaternions.shape == (0, 4)
    with pytest.warns(UserWarning, match='no data'):
        assert GrainData.from_grains_out(tmp_path / 'grains.out').num_grains == 0


def test_cancellation_joins_workers(context, monkeypatch) -> None:
    if 'fork' not in mp.get_all_start_methods():
        pytest.skip('Mock instrument is inherited by fork workers')
    monkeypatch.setattr(fg.constants, 'mp_context', mp.get_context('fork'))
    context.instrument.pull_spots.side_effect = RuntimeError(
        'worker should be canceled'
    )
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    experiment = SimpleNamespace(max_workers=2)
    initial_children = {p.pid for p in mp.active_children()}
    result = fg.fit_grains(
        experiment,
        np.c_[np.array([1, 2]), np.zeros((2, 14))],
        check_if_canceled_func=lambda: True,
    )
    assert result is None
    assert {p.pid for p in mp.active_children()} == initial_children


def test_serial_exception_does_not_leave_worker_state(context, monkeypatch) -> None:
    context.instrument.pull_spots.side_effect = RuntimeError('bad frame')
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    with pytest.raises(RuntimeError, match='bad frame'):
        fg.fit_grains(SimpleNamespace(max_workers=1), np.zeros((1, 15)))
    assert fg._worker_context is None


def test_worker_exception_joins_processes(context, monkeypatch) -> None:
    if 'fork' not in mp.get_all_start_methods():
        pytest.skip('Mock instrument is inherited by fork workers')
    monkeypatch.setattr(fg.constants, 'mp_context', mp.get_context('fork'))
    context.instrument.pull_spots.side_effect = RuntimeError('bad frame')
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    children = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match='bad frame'):
        fg.fit_grains(SimpleNamespace(max_workers=2), np.c_[[1, 2], np.zeros((2, 14))])
    assert {p.pid for p in mp.active_children()} == children


@pytest.mark.parametrize('initial_source', ['estimate', 'accepted', 'indexing'])
def test_cli_initialization_profile_and_overwrite(
    tmp_path, monkeypatch, initial_source
) -> None:
    from hexrd.hedm.cli import fit_grains as cli
    from hexrd.hedm import find_orientations as fo

    quaternions = np.array([[1.0], [0.0], [0.0], [0.0]])
    initial = grains_from_orientations(quaternions)
    estimate = tmp_path / 'estimate.out'
    np.savetxt(estimate, initial)
    experiment = SimpleNamespace(
        studies=[],
        analysis_name='fit',
        analysis_dir=str(tmp_path / 'fit'),
        accepted_orientations_file=str(tmp_path / 'accepted.dat'),
        scored_orientations_file=str(tmp_path / 'scored.npz'),
        instrument=SimpleNamespace(detectors={}),
        fit_grains=SimpleNamespace(estimate=str(estimate)),
    )
    if initial_source == 'accepted':
        np.savetxt(experiment.accepted_orientations_file, quaternions.T)
    find = MagicMock(
        return_value=fo.FindOrientationsResult(quaternions, quaternions, np.ones(1))
    )
    monkeypatch.setattr(fo, 'find_orientations', find)
    monkeypatch.setattr(cli, 'HedmExperiment', lambda *a, **k: experiment)
    pd = SimpleNamespace(exclusions=np.zeros(1, dtype=bool))
    material = SimpleNamespace(_material=SimpleNamespace(planeData=pd))
    monkeypatch.setattr(fg, 'load_fit_material', lambda experiment: material)

    def fit(experiment, table, material, **kwargs):
        np.testing.assert_array_equal(table, initial)
        return [(0, 0.75, 0.1, table[0, 3:15])]

    monkeypatch.setattr(fg, 'fit_grains', fit)
    args = SimpleNamespace(
        yml='unused.yml',
        quiet=True,
        debug=False,
        profile=True,
        grains=None,
        force=False,
        clean=initial_source != 'estimate',
    )
    cli.execute(args, None)
    assert find.call_count == (1 if initial_source == 'indexing' else 0)
    data = GrainData.load(Path(experiment.analysis_dir) / 'grains.npz')
    np.testing.assert_array_equal(data.completeness, [0.75])
    assert (
        'function calls'
        in (Path(experiment.analysis_dir) / 'fit-grains.log').read_text()
    )
    args.clean = False
    with pytest.raises(FileExistsError):
        cli.execute(args, None)
