"""Dashboard startup must work before multiprocessing has been initialized."""

import subprocess
import sys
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
    from hexrd.hedm._progress import Dashboard, diagnostic, progress_bar, report_fit, stage

    dashboard = Dashboard(fitting=True)
    advance = Event()

    def workflow() -> None:
        dashboard.start()
        try:
            for i in (1, 2):
                dashboard.begin_analysis(f'Study {i}')
                with stage('Initial grains'), stage('Clustering'):
                    pass  # Indexing can supply the initial table.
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
            try:
                async with asyncio.timeout(10):
                    while not grains.row_count:
                        await pilot.pause(0.05)
                assert app.sub_title == 'FIT GRAINS'
                assert grains.get_row_at(0) == ['10', '75.0%', '1e-06']
                assert '1 / 1 grain' in str(app.query_one('#counts', Static).render())
            finally:
                advance.set()
            async with asyncio.timeout(10):
                while not app.presented:
                    await pilot.pause(0.05)
            assert app.failure is None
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
