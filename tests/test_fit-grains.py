from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hexrd.core import rotations as rot
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.fitgrains import fit_grains


@pytest.fixture
def single_ge_path(example_repo_path: Path) -> Path:
    return example_repo_path / 'NIST_ruby' / 'single_GE'


@pytest.fixture
def single_ge_include_path(single_ge_path: Path) -> Path:
    return single_ge_path / 'include'


@pytest.fixture
def grains_reference_file_path(single_ge_path: Path) -> Path:
    return single_ge_path / 'results/ruby-b035e/scan-0/grains.out'


@pytest.fixture(params=['file', 'objects'])
def load_ruby(
    single_ge_include_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., HedmExperiment]:
    monkeypatch.chdir(single_ge_include_path)

    def load(filename: str, study: int | None = None) -> HedmExperiment:
        experiment = HedmExperiment(str(single_ge_include_path / filename), study=study)
        if request.param == 'file':
            return experiment
        return HedmExperiment.from_objects(
            experiment.instrument,
            experiment.image_series,
            experiment.get_active_material()._material.planeData,
            experiment.config,
        )

    return load


def test_fit_grains(
    load_ruby: Callable[..., HedmExperiment], grains_reference_file_path: Path, test_data_dir: Path,
) -> None:
    grains_table = np.loadtxt(grains_reference_file_path, ndmin=2)
    # Capture of the pre-refactor workflow at c40a4ab6. The old fitter mutated
    # grains_table, so comparing a view of it with the fit was a tautology.
    with np.load(test_data_dir / 'fit_grains_pipeline/ruby.npz') as baseline:
        np.testing.assert_array_equal(grains_table, baseline['initial'])
        expected = baseline['fitted']
    initial = grains_table.copy()
    gresults = fit_grains(
        load_ruby('ruby_config.yml'),
        grains_table,
        write_spots_files=False,
    )

    np.testing.assert_array_equal(grains_table, initial)
    actual = np.vstack([np.r_[row[:3], row[3]] for row in gresults])
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_single_ruby_saturated_spots(single_ge_include_path: Path, tmp_path: Path) -> None:
    from hexrd.hedm._fit_images import SpotImageSeries, foreground_cache
    from hexrd.hedm.fitgrains import load_fit_material, prepare_fit_grains
    from hexrd.hedm.grain_data import grains_from_orientations

    experiment = HedmExperiment(str(single_ge_include_path / 'cstudy.yml'), study=19,
                                working_dir=str(single_ge_include_path))
    experiment.analysis_dir = str(tmp_path)
    context = prepare_fit_grains(experiment, load_fit_material(experiment), write_spots_files=False)
    # Fresh indexing seed for d1p60-sf10. Only four first-pass spots survive saturation.
    q = np.array([.7622023776640213, .3062992412002135, -.4572780792255449, .34077128485728103])
    seed = grains_from_orientations(q[:, None])[0, 3:15]
    tol = context.settings.tolerance.iterations()[0]
    raw, _ = context.extract(0, seed, tol, return_records=False)
    with foreground_cache(context.image_series, context.settings.require_threshold(), False) as images:
        assert images is not None and isinstance(images['GE']._adapter, SpotImageSeries)
        indexed, _ = replace(context, image_series=images).extract(0, seed, tol, return_records=False)
    assert raw.detected_count == indexed.detected_count == 27
    assert raw.count == indexed.count == 4
    np.testing.assert_array_equal(raw.panels['GE'].hkls, indexed.panels['GE'].hkls)
    np.testing.assert_array_equal(raw.panels['GE'].xyo, indexed.panels['GE'].xyo)


@pytest.mark.parametrize('workers', [1, 2])
def test_fit_grains_noncontiguous_ids(
    load_ruby: Callable[..., HedmExperiment],
    grains_reference_file_path: Path,
    workers: int,
    test_data_dir: Path,
) -> None:
    from hexrd.core.instrument import GrainDataWriter

    # The 1.00 Å study uses the same frames and both tolerance passes with fewer HKLs.
    experiment = load_ruby('cstudy.yml', study=2)
    experiment.max_workers = workers
    reference = np.loadtxt(grains_reference_file_path, ndmin=2)[0]
    table = np.vstack([reference, reference])
    table[:, 0] = [7, 3]
    table[0, 3:6] = 0  # A decoy orientation distinguishes the two rows.

    expected = np.loadtxt(test_data_dir / 'fit_grains_pipeline/ruby_d1p00.txt')
    for selection, grain_ids in ((None, [7, 3]), ([3], [3]), ([3, 7, 3], [7, 3])):
        rows = []
        results = fit_grains(
            experiment, table.copy(), ids_to_refine=selection, write_spots_files=False, on_grain_row=rows.append,
        )
        assert [row[0] for row in results] == grain_ids
        np.testing.assert_array_equal(rows, [GrainDataWriter.grain_row(*fit) for fit in results])
        for grain_id, completeness, chisq, parameters in results:
            np.testing.assert_allclose(
                np.r_[completeness, chisq, parameters], expected[0 if grain_id == 7 else 1],
                rtol=1e-10, atol=1e-12,
            )


def test_fit_grains_return_pull_spots_data(
    load_ruby: Callable[..., HedmExperiment],
    grains_reference_file_path: Path,
) -> None:

    grains_table: np.ndarray = np.loadtxt(grains_reference_file_path, ndmin=2)

    result = fit_grains(
        load_ruby('ruby_config.yml'),
        grains_table,
        write_spots_files=False,
        return_pull_spots_data=True,
    )

    assert isinstance(result, tuple) and len(result) == 2
    fits, spots_data = result
    assert isinstance(fits, list) and fits
    assert isinstance(spots_data, dict) and len(spots_data) == len(fits)
    for grain_id, completeness, chisq, parameters in fits:
        assert isinstance(grain_id, (int, np.integer))
        assert isinstance(completeness, float)
        assert isinstance(parameters, np.ndarray) and parameters.shape == (12,)
    for grain_id, (signal, panels) in spots_data.items():
        assert isinstance(grain_id, (int, np.integer)) and isinstance(signal, list)
        assert isinstance(panels, dict) and panels
        for name, records in panels.items():
            assert isinstance(name, str) and isinstance(records, list) and records
            for spot in records:
                assert len(spot) == 9
                assert isinstance(spot[0], (int, np.integer))
                fields = {2: (3,), 5: (3,), 8: (2,)}
                if spot[0] >= 0:
                    fields.update({6: (3,), 7: (2,)})
                for index, shape in fields.items():
                    assert (
                        isinstance(spot[index], np.ndarray)
                        and spot[index].shape == shape
                    )


def test_fit_grains_spawn(
    load_ruby: Callable[..., HedmExperiment],
    grains_reference_file_path: Path,
    test_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import multiprocessing as mp
    from hexrd.hedm import fitgrains

    monkeypatch.setattr(fitgrains.constants, 'mp_context', mp.get_context('spawn'))
    experiment = load_ruby('ruby_config.yml')
    experiment.max_workers = 2
    table = np.repeat(np.loadtxt(grains_reference_file_path, ndmin=2), 2, axis=0)
    table[:, 0] = [7, 3]
    children = {p.pid for p in mp.active_children()}
    fits = fit_grains(experiment, table, write_spots_files=False)
    assert [r[0] for r in fits] == [7, 3]
    with np.load(test_data_dir / 'fit_grains_pipeline/ruby.npz') as reference:
        for row in fits:
            np.testing.assert_allclose(
                row[3], reference['fitted'][0, 3:15], rtol=1e-10, atol=1e-12
            )
    assert {p.pid for p in mp.active_children()} == children


@pytest.mark.parametrize('initial_source', ['estimate', 'accepted', 'indexing'])
def test_cli_initialization_profile_and_overwrite(
    load_ruby: Callable[..., HedmExperiment], grains_reference_file_path: Path,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial_source: str,
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from hexrd.hedm.cli import fit_grains as cli
    from hexrd.hedm import find_orientations as fo
    from hexrd.hedm import fitgrains as fg
    from hexrd.hedm.grain_data import GrainData

    experiment = load_ruby('ruby_config.yml')
    experiment.studies = []
    experiment.analysis_dir = str(tmp_path)
    experiment.config['new_file_placement'] = True
    if initial_source == 'indexing':
        # The single-GE example uses this legacy layout in a fresh working directory.
        experiment.config.update(working_dir=str(tmp_path), new_file_placement=False)
        experiment.analysis_name = 'ruby/scan-0'
    initial = np.loadtxt(grains_reference_file_path, ndmin=2)
    estimate = tmp_path / 'estimate.out'
    np.savetxt(estimate, initial)
    experiment.fit_grains = replace(experiment.fit_grains, estimate=str(estimate))
    quaternions = rot.quatOfExpMap(initial[:, 3:6].T).reshape(4, -1)
    if initial_source == 'accepted':
        np.savetxt(experiment.accepted_orientations_file, quaternions.T)
    find = MagicMock(
        return_value=fo.FindOrientationsResult(
            quaternions, quaternions, np.ones(len(initial))
        )
    )
    monkeypatch.setattr(fo, 'find_orientations', find)
    monkeypatch.setattr(cli, 'HedmExperiment', lambda *a, **k: experiment)

    def checked_fit(experiment, table, *args, **kwargs):
        if initial_source != 'estimate':
            np.testing.assert_array_equal(
                np.loadtxt(tmp_path / 'grains.out', ndmin=2), table
            )
        return fit_grains(experiment, table, *args, **kwargs)

    monkeypatch.setattr(fg, 'fit_grains', checked_fit)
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
    assert find.call_count == (initial_source == 'indexing')
    fitted = GrainData.load(tmp_path / 'grains.npz')
    assert fitted.num_grains == len(initial) and np.all(np.isfinite(fitted.chisq))
    assert 'function calls' in (tmp_path / 'fit-grains.log').read_text()
    args.clean = False
    with pytest.raises(FileExistsError):
        cli.execute(args, None)


def test_configured_workflow_from_path(
    single_ge_include_path: Path, grains_reference_file_path: Path, test_data_dir: Path,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml
    from hexrd.hedm import workflow
    from hexrd.hedm.fitgrains import load_fit_material
    from hexrd.hedm.grain_data import GrainData

    with (single_ge_include_path / 'cstudy.yml').open() as source:
        config = next(yaml.safe_load_all(source))
    config.update(working_dir=str(single_ge_include_path), analysis_name=str(tmp_path / 'run'),
                  new_file_placement=True, multiprocessing=1)
    estimate = np.repeat(np.loadtxt(grains_reference_file_path, ndmin=2), 2, axis=0)
    estimate[:, 0] = [21, 7]
    np.savetxt(tmp_path / 'estimate.out', estimate)
    config['fit_grains']['estimate'] = str(tmp_path / 'estimate.out')
    filename = tmp_path / 'study.yml'
    filename.write_text(yaml.safe_dump(config))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))

    indexed = workflow.index(filename, clean=True)
    expected = np.loadtxt(test_data_dir / 'find_orientations_pipeline/ruby_calibrated_qbar.txt', ndmin=2)
    np.testing.assert_allclose(indexed.grain_orientations, expected, rtol=0, atol=1e-12)
    experiment = HedmExperiment(str(filename))
    np.testing.assert_array_equal(np.loadtxt(experiment.accepted_orientations_file),
                                  indexed.grain_orientations[:, 0])
    fitted = workflow.refine(filename, grain_ids=[7], write_spots_files=False)
    assert fitted is not None and fitted.id.tolist() == [7]
    saved = GrainData.load(tmp_path / 'run' / 'grains.npz')
    row, = fit_grains(experiment, estimate[1:], load_fit_material(experiment), write_spots_files=False)
    np.testing.assert_array_equal(fitted.expmap[0], row[3][:3])
    np.testing.assert_array_equal(saved.expmap, fitted.expmap)
    assert workflow.refine(experiment, estimate, canceled=lambda: True) is None
    final = tmp_path / 'run' / 'grains.out'
    original = final.read_bytes()
    assert workflow.refine(experiment, clean=True, canceled=lambda: True) is None
    assert final.read_bytes() == original
    Path(experiment.accepted_orientations_file).unlink()
    assert workflow.refine(experiment, clean=True, canceled=lambda: True) is None
    assert final.read_bytes() == original
