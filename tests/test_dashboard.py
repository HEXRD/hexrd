"""Dashboard startup must work before multiprocessing has been initialized."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_memory_usage_counts_only_hexrd_process_tree(monkeypatch):
    from hexrd.hedm import _dashboard as ui

    process, child, exited = Mock(), Mock(), Mock()
    process.children.return_value = [child, exited]
    process.memory_full_info.return_value = SimpleNamespace(pss=100, rss=200)
    child.memory_full_info.side_effect = ui.psutil.AccessDenied()
    child.memory_info.return_value = SimpleNamespace(rss=50)
    exited.memory_full_info.side_effect = ui.psutil.NoSuchProcess(123)
    monkeypatch.setattr(ui.psutil, 'Process', lambda: process)
    monkeypatch.setattr(ui.psutil, 'virtual_memory', lambda: SimpleNamespace(total=1000))
    assert ui._memory_usage() == (150, 1000)
    process.children.assert_called_once_with(recursive=True)


def test_slow_worker_memory_sample_leaves_keyboard_responsive(monkeypatch) -> None:
    import asyncio
    from threading import Event
    from textual.widgets import RichLog
    from hexrd.hedm import _dashboard as ui
    from hexrd.hedm._progress import Dashboard

    release = Event()
    sampling = Event()

    def slow_sample() -> tuple[int, int]:
        sampling.set()
        release.wait(10)
        return 10, 100

    sample = Mock(side_effect=slow_sample)
    monkeypatch.setattr(ui, '_memory_usage', sample)
    dashboard = Dashboard(fitting=True)
    app = ui.WorkflowDashboard(dashboard, lambda: dashboard.cancelled.wait(10), 'study.yml')

    async def interact() -> None:
        try:
            async with app.run_test() as pilot:
                assert await asyncio.to_thread(sampling.wait, 2)
                app.refresh_memory()
                log = app.query_one(RichLog)
                initial = log.display
                await pilot.press('l', 'ctrl+c')
                assert log.display != initial and dashboard.cancelled.is_set()
                assert sample.call_count == 1
            # Either callback can already be queued when Textual unmounts the screen.
            app.refresh_progress()
            app._show_memory(10, 100)
        finally:
            release.set()

    asyncio.run(interact())


@pytest.mark.parametrize('start_method', ['default', 'spawn'])
def test_first_dashboard_run_initializes_multiprocessing(start_method):
    # An existing resource tracker hides the startup bug, so each case must
    # use a fresh interpreter and exercise Textual's real stderr capture.
    script = '''
import asyncio
import multiprocessing as mp
import sys

if sys.argv[1] != 'default':
    mp.set_start_method(sys.argv[1])

from hexrd.hedm._dashboard import OrientationDashboard
from hexrd.hedm._progress import Dashboard, stage

assert 'numba' not in sys.modules
dashboard = Dashboard()

def workflow():
    dashboard.start()
    try:
        with stage('Material'):
            assert sys.stderr.fileno() == -1, 'Textual must capture stderr'
            import numba
            numba.set_num_threads(1)
            assert numba.get_num_threads() == 1
            # Workflow locks must also work when Numba does not create its
            # own multiprocessing initialization lock (e.g. with spawn).
            with mp.get_context().RLock():
                pass
        with stage('Eta/omega maps'):
            import h5py
            import numpy as np
            from pathlib import Path
            from tempfile import TemporaryDirectory
            import hexrd.hedm._images as adapter
            from hexrd.hedm._images import _AdapterImageSeries

            adapter._FCH5_PARALLEL_MIN_PIXELS = 0
            with TemporaryDirectory() as directory:
                filename = str(Path(directory) / 'frames.fch5')
                with h5py.File(filename, 'w') as group:
                    group.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
                    group['shape'], group['nframes'], group['dtype'] = [1, 1], 2, b'uint16'
                    group.create_group('metadata')['omega'] = [[0., 1.], [1., 2.]]
                    group['frame_ids'] = [0, 1, 1, 2]
                    group['indices'], group['data'] = [[0, 0], [0, 0]], [[10], [20]]
                series = _AdapterImageSeries('p', filename, 'frame-cache', {'style': 'fch5'}, 2)
                chunks = list(series.pixel_chunks(np.arange(2), threshold=0.))
                assert sorted(int(chunk[1][0]) for chunk in chunks) == [10, 20]
    finally:
        dashboard.close()

app = OrientationDashboard(dashboard, workflow, 'test.yml')

async def interact():
    async with app.run_test() as pilot:
        while not app.finished.is_set():
            await asyncio.sleep(0.05)
        await pilot.pause(0.2)
        await pilot.press('q')

asyncio.run(interact())
assert app.finished.is_set(), 'Workflow must run on the first launch'
if app.failure is not None:
    raise app.failure
assert dashboard.stages['Material'].status == 'done'
'''
    result = subprocess.run(
        [sys.executable, '-c', script, start_method],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fit_dashboard_updates_between_studies() -> None:
    import asyncio
    from threading import Event

    from textual.widgets import DataTable, Static
    from hexrd.hedm._dashboard import WorkflowDashboard
    from hexrd.hedm._progress import Dashboard, activity, diagnostic, progress_bar, report_fit, skip_stage, stage

    dashboard = Dashboard(fitting=True)
    predictions = Event()
    advance = Event()

    def workflow() -> None:
        dashboard.start()
        try:
            for i in (1, 2):
                dashboard.begin_analysis(f'Study {i}')
                with stage('Initial grains'), stage('Clustering'):
                    pass  # Indexing can supply the initial table.
                if i == 1:
                    with stage('Detector images'):
                        activity('Reading frames', progress=(1, 4, 'frames'))
                        with stage('Predict reflections'), progress_bar(total=2, unit='seeds') as progress:
                            progress.update()
                            assert predictions.wait(10)
                            progress.update()
                else:
                    skip_stage('Predict reflections', 'Cached detector index')
                with stage('Fit grains'), progress_bar(total=i, unit='grain') as progress:
                    for grain in range(i):
                        report_fit(i * 10 + grain, 0.75, 1e-6)
                        progress.update()
                    if i == 1:
                        assert advance.wait(10)
                with stage('Write results'):
                    diagnostic('Mean completeness', '75.0%')
        finally:
            dashboard.close()

    app = WorkflowDashboard(dashboard, workflow, 'study.yml')

    async def interact() -> None:
        async with app.run_test(size=(90, 30)) as pilot:
            grains = app.query_one('#grains', DataTable)
            stages = app.query_one('#stages', DataTable)
            try:
                async with asyncio.timeout(10):
                    while stages.get_cell('Predict reflections', 'Progress') != '50%':
                        await pilot.pause(0.05)
                    assert stages.get_cell('Detector images', 'Progress') == '25%'
                    assert str(stages.get_cell('Fit grains', 'State')) == 'Waiting'
                    assert stages.get_cell('Fit grains', 'Elapsed') == '—'
                    stages.focus()
                    stages.move_cursor(row=stages.get_row_index('Fit grains'))
                    await pilot.press('enter')
                    assert 'Waiting for detector pixels' in str(app.query_one('#detail', Static).render())
                    assert not app.query_one('#progress').display
                    await pilot.press('f')
                    predictions.set()
                    while not grains.row_count:
                        await pilot.pause(0.05)
                assert app.sub_title == 'FIT GRAINS'
                assert grains.get_row_at(0) == ['10', '75.0%', '1e-06']
                assert '1 / 1 grain' in str(app.query_one('#counts', Static).render())
            finally:
                predictions.set()
                advance.set()
            async with asyncio.timeout(10):
                while not app.presented:
                    await pilot.pause(0.05)
            assert app.failure is None
            assert str(stages.get_cell('Predict reflections', 'State')) == 'Skipped'
            assert stages.get_cell('Predict reflections', 'Elapsed') == '—'
            assert [grains.get_row_at(i)[0] for i in range(grains.row_count)] == ['21', '20']
            assert 'Study 2' in str(app.query_one('#config', Static).render())
            assert '75.0%' in str(app.query_one('#throughput', Static).render())
            await pilot.press('q')

    asyncio.run(interact())


@pytest.mark.parametrize('quiet, plain, stdin, stderr, term', [
    (True, False, True, True, 'xterm'), (False, True, True, True, 'xterm'),
    (False, False, False, True, 'xterm'), (False, False, True, False, 'xterm'),
    (False, False, True, True, 'dumb'),
])
def test_fit_cli_batch_modes(monkeypatch, quiet, plain, stdin, stderr, term) -> None:
    from argparse import Namespace
    from hexrd.hedm.cli import fit_grains

    monkeypatch.setattr(sys.stdin, 'isatty', lambda: stdin)
    monkeypatch.setattr(sys.stderr, 'isatty', lambda: stderr)
    monkeypatch.setenv('TERM', term)
    workflow = Mock()
    monkeypatch.setattr(fit_grains, '_execute', workflow)
    args = Namespace(quiet=quiet, no_tui=plain)
    fit_grains.execute(args, None)
    workflow.assert_called_once_with(args, None)


@pytest.mark.parametrize('mode', ['dashboard', 'piped-stdout', 'no-tui'])
def test_study_console_output(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                              capfd: pytest.CaptureFixture[str]) -> None:
    from argparse import Namespace
    import logging
    import os

    from hexrd.hedm._dashboard import WorkflowDashboard
    from hexrd.hedm.cli import analysis_log, run_cli

    def render(app: WorkflowDashboard) -> None:
        print('dashboard frame', file=sys.__stderr__, flush=True)
        app.run_workflow()

    monkeypatch.setattr(WorkflowDashboard, 'run', render)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setenv('TERM', 'xterm')
    child = "import os, warnings; os.write(1, b'native stdout\\n'); warnings.warn('worker warning')"
    args = Namespace(no_tui=mode == 'no-tui', yml='study.yml')
    with open(1, 'w', closefd=False) as out, open(2, 'w', closefd=False) as err, monkeypatch.context() as patch:
        for name, stream in (('stdout', out), ('stderr', err)):
            patch.setattr(sys, name, stream)
            patch.setattr(sys, f'__{name}__', stream)
        patch.setattr(out, 'isatty', lambda: mode != 'piped-stdout')
        patch.setattr(err, 'isatty', lambda: True)
        external = logging.Logger('external')
        external.addHandler(logging.StreamHandler(err))  # Bound before the dashboard started.

        def workflow(*_) -> None:
            os.write(2, b'startup diagnostic\n')
            for study in ('first', 'second'):
                with analysis_log(tmp_path / study):
                    external.warning('omega window %s', study)
                    print('parent stdout', flush=True)
                    subprocess.run([sys.executable, '-c', child], check=True)
                    if study == 'second':
                        raise ValueError('failed study')

        with pytest.raises(ValueError, match='failed study'):
            run_cli(args, workflow, fitting=True)
        assert sys.stdout is sys.__stdout__ is out and sys.stderr is sys.__stderr__ is err
        os.write(1, b'restored stdout\n')
        os.write(2, b'restored stderr\n')
    stdout, stderr = capfd.readouterr()
    assert 'restored stdout' in stdout and 'restored stderr' in stderr
    assert 'startup diagnostic' in stderr
    assert ('dashboard frame' in stderr) == (mode != 'no-tui')
    for message in ('parent stdout', 'native stdout'):
        assert (message in stdout) == (mode != 'dashboard')
    for study in ('first', 'second'):
        log = (tmp_path / study).read_text()
        for message in ('worker warning', f'omega window {study}'):
            assert (message in stderr) == (mode == 'no-tui')
            assert (message in log) == (mode != 'no-tui')
        assert ('native stdout' in log) == (mode == 'dashboard')
