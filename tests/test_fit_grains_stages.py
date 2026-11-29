"""Behavioral checks for the public fitting stages and execution boundaries."""

from contextlib import nullcontext
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import signal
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
    experiment = MagicMock()
    for extra in (False, True):
        result = fg.fit_grains(
            experiment, np.zeros((0, 15)), return_pull_spots_data=extra
        )
        assert result == (([], {}) if extra else [])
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
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    children = {p.pid for p in mp.active_children()}
    with nullcontext() if cancel else pytest.raises(RuntimeError, match='bad frame'):
        result = fg.fit_grains(
            SimpleNamespace(max_workers=workers),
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
    monkeypatch.setattr(fg, 'prepare_fit_grains', lambda *a, **k: context)
    monkeypatch.setattr(fg.constants, 'mp_context', processes)
    previous = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(10)
    try:
        with nullcontext() if mode == 'cancel' else pytest.raises(BrokenProcessPool):
            assert fg.fit_grains(
                SimpleNamespace(max_workers=2), np.c_[[1, 2], np.zeros((2, 14))],
                check_if_canceled_func=started.is_set if mode != 'headless' else None,
            ) is None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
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
