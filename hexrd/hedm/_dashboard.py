"""Textual presentation, imported only for interactive HEDM workflows."""

from collections.abc import Callable
from dataclasses import replace
import multiprocessing as mp
import threading
from time import monotonic

import psutil
from rich.text import Text
from rich.traceback import Traceback
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Footer, Header, Label, ProgressBar, RichLog, Static

from hexrd.hedm._progress import Dashboard


def _memory_usage() -> tuple[int, int]:
    """Resident bytes for HEXRD and its children, apportioning shared pages when supported."""
    process = psutil.Process()
    used = 0
    for worker in [process, *process.children(recursive=True)]:
        try:
            try:
                memory = worker.memory_full_info()
            except psutil.AccessDenied:
                memory = worker.memory_info()
            used += getattr(memory, 'pss', memory.rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return used, psutil.virtual_memory().total


class WorkflowDashboard(App):
    TITLE = 'HEXRD'
    SUB_TITLE = 'FIND ORIENTATIONS'
    AUTO_FOCUS = '#events'
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        ('l', 'logs', 'Toggle log'),
        ('f', 'follow', 'Follow active stage'),
        ('space', 'pause_log', 'Pause log'),
        Binding('q,ctrl+c,ctrl+q', 'cancel', 'Cancel / close', key_display='q', priority=True),
    ]
    CSS = """
    Screen { background: #0b1120; color: #dbe7f5; }
    Header { background: #121e32; color: #6de0d2; }
    Footer { background: #121e32; }
    #config { height: 1; padding: 0 2; color: #91a5be; }
    #metrics { height: 3; margin: 0 1; }
    .metric { width: 1fr; padding: 0 2; border-left: tall #24425a; }
    .caption { color: #91a5be; }
    .value { text-style: bold; color: #6de0d2; }
    #panels { height: 11; margin: 0 1; }
    #panels.indexing { height: 12; }
    #workflow { width: 3fr; border: round #24425a; padding: 0 1; }
    DataTable { background: #0b1120; height: 1fr; }
    DataTable > .datatable--header { background: #121e32; color: #91a5be; }
    #inspection { width: 2fr; border: round #24425a; padding: 0 2; }
    #stage-name { color: #6de0d2; text-style: bold; margin-bottom: 1; }
    #detail { height: 1fr; color: #91a5be; overflow-y: auto; }
    #counts { height: 2; }
    ProgressBar { width: 100%; }
    ProgressBar Bar { width: 1fr; }
    ProgressBar Bar > .bar--bar { color: #24425a; }
    ProgressBar Bar > .bar--complete { color: #6de0d2; }
    #memory { height: 1; margin: 0 2; }
    #memory-label { width: auto; padding-right: 2; color: #91a5be; }
    #memory-bar { width: 1fr; }
    #data { height: 1fr; min-height: 5; margin: 0 1; }
    .results { width: 2fr; border: round #24425a; padding: 0 1; }
    #events { width: 3fr; height: 1fr; border: round #24425a; }
    RichLog { background: #0d1628; }
    #status { height: 1; padding: 0 2; color: #91a5be; }
    #status.success { color: #6de0d2; }
    #status.failed { color: #ff8080; }
    #controls { height: 3; padding: 0 1; }
    Button { width: auto; min-width: 12; margin-right: 1; }
    .compact #inspection { padding: 0 1; }
    .compact ProgressBar #eta { display: none; }
    .short #panels { height: 9; }
    """

    def __init__(self, dashboard: Dashboard, workflow: Callable[[], None], config: str) -> None:
        super().__init__()
        self._startup_lock = mp.get_context('spawn').RLock()
        self.dashboard = dashboard
        if dashboard.fitting:
            self.sub_title = 'FIT GRAINS'
        self.workflow = workflow
        self.config = config
        self.finished = threading.Event()
        self._memory_sampler: threading.Thread | None = None
        self.failure: BaseException | None = None
        self.selected: str | None = None
        self._progress_started = 0.
        self.ended: float | None = None
        self.presented = False
        self.recent_grains: tuple[tuple[int, float, float], ...] = ()
        self.reflection_rows: dict[tuple[int, ...], tuple[str, ...]] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True, icon='◆')
        yield Static(self.config, id='config', markup=False)
        with Horizontal(id='metrics'):
            for name, caption in (('elapsed', 'ELAPSED'), ('completed', 'STAGES COMPLETE'),
                                  ('throughput', 'THROUGHPUT')):
                with Vertical(classes='metric'):
                    yield Label(caption, id=name + '-caption', classes='caption')
                    yield Static('—', id=name, classes='value', markup=False)
        with Horizontal(id='panels', classes='' if self.dashboard.fitting else 'indexing'):
            with Vertical(id='workflow'):
                yield DataTable(id='stages', cursor_type='row')
            with Vertical(id='inspection'):
                yield Static('Preparing workflow', id='stage-name', markup=False)
                yield Static('', id='detail', markup=False)
                yield Static('', id='counts', markup=False)
                yield ProgressBar(id='progress', show_eta=True)
        with Horizontal(id='memory'):
            yield Static('HEXRD RAM', id='memory-label', markup=False)
            yield ProgressBar(id='memory-bar', total=100, show_eta=False)
        with Horizontal(id='data'):
            yield DataTable(id='grains' if self.dashboard.fitting else 'reflections', classes='results', cursor_type='none')
            yield RichLog(id='events', max_lines=500, wrap=True, min_width=1)
        yield Static('Select a stage to inspect it · f returns to live progress',
                     id='status', markup=False)
        with Horizontal(id='controls'):
            yield Button('Follow stage', id='follow')
            yield Button('Pause log', id='pause_log')
            yield Button('Hide log', id='logs')
            yield Button('Cancel run', id='cancel', variant='error')
        yield Footer()

    def on_mount(self) -> None:
        self.query_one('#workflow').border_title = 'WORKFLOW'
        self.query_one('#inspection').border_title = 'LIVE PROGRESS'
        self.query_one('#events').border_title = 'EVENT LOG'
        results = self.query_one('.results', DataTable)
        columns: tuple[str, ...]
        if self.dashboard.fitting:
            results.border_title = 'RECENT GRAINS'
            results.tooltip = ('Latest returned grains first. An infinite χ² can indicate '
                               'too few detected reflections for a fit.')
            columns = ('Grain ID', 'Completeness', 'χ²')
        else:
            columns = ('h', 'k', 'l', 'Seed', 'Peaks')
            results.border_title = 'REFLECTIONS'
            results.border_subtitle = 'Peaks: — not measured'
            results.tooltip = (
                'Miller indices (h k l). All listed rings are scored. Checked seed '
                'rings also generate trial orientations. Peaks are counted during '
                'seed peak finding and are unavailable when cached fibers are reused.')
        for column in columns:
            results.add_column(column, key=column)
        table = self.query_one('#stages', DataTable)
        for column in ('Stage', 'State', 'Elapsed'):
            table.add_column(column, key=column, width=9 if column == 'State' else None)
        if self.dashboard.fitting:
            table.add_column('Progress', key='Progress', width=8)
        for name in self.dashboard.stages:
            table.add_row(name, 'Waiting', '—', key=name)
        self.timer = self.set_interval(0.1, self.refresh_progress)
        self.query_one('#memory').tooltip = (
            'Resident RAM used by HEXRD and its child processes / total system RAM. '
            'Shared pages are apportioned where supported; otherwise RSS is summed.')
        self.refresh_memory()
        self.set_interval(2, self.refresh_memory)
        self.run_worker(self.run_workflow, thread=True, exit_on_error=False)

    def refresh_memory(self) -> None:
        # Reading the page tables of every fit worker can take seconds on Linux.
        if self._memory_sampler is not None and self._memory_sampler.is_alive():
            return

        def sample() -> None:
            try:
                self.call_later(self._show_memory, *_memory_usage())
            except (psutil.Error, OSError):
                pass  # Retry at the next interval.

        self._memory_sampler = threading.Thread(target=sample, daemon=True)
        self._memory_sampler.start()

    def _show_memory(self, used: int, total: int) -> None:
        self.query_one('#memory-label', Static).update(
            f'HEXRD RAM  {used / 1024**3:.2f} / {total / 1024**3:.1f} GiB')
        self.query_one('#memory-bar', ProgressBar).update(total=total, progress=used)

    def on_unmount(self) -> None:
        if not self.finished.is_set():
            self.dashboard.cancelled.set()

    def run_workflow(self) -> None:
        try:
            self.workflow()
        except BaseException as exc:
            self.failure = exc
        finally:
            self.ended = monotonic()
            self.finished.set()

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 90, 'compact')
        self.screen.set_class(event.size.height < 28, 'short')

    def refresh_progress(self) -> None:
        finished = self.finished.is_set()
        with self.dashboard.lock:
            stages = {name: replace(item, operation=replace(item.operation) if item.operation else None)
                      for name, item in self.dashboard.stages.items()}
            events = list(self.dashboard.events)
            self.dashboard.events.clear()
            diagnostics = dict(self.dashboard.diagnostics)
            hkls = dict(self.dashboard.hkls)
            peaks = dict(self.dashboard.peaks)
            recent = tuple(self.dashboard.recent)
            analysis = self.dashboard.analysis
        if self.dashboard.fitting:
            self.query_one('#config', Static).update(f'{analysis}   {self.config}' if analysis else self.config)
            if recent != self.recent_grains:
                grains = self.query_one('#grains', DataTable)
                grains.clear()
                for grain_id, completeness, chisq in recent:
                    grains.add_row(str(grain_id), f'{completeness:.1%}', f'{chisq:.4g}')
                self.recent_grains = recent
        else:
            self.refresh_reflections(hkls, peaks)
        now = self.ended or monotonic()
        active = next((name for name, item in stages.items() if item.status == 'running'), None)
        completed = sum(item.status == 'done' for item in stages.values())
        self.query_one('#elapsed', Static).update(f'{now - self.dashboard.started:,.1f} s')
        planned = sum(item.status != 'skipped' for item in stages.values())
        self.query_one('#completed', Static).update(f'{completed} / {planned}')
        table = self.query_one('#stages', DataTable)
        for name, item in stages.items():
            color = dict(pending='dim', skipped='dim', running='cyan', done='green', failed='red')[item.status]
            state = dict(pending='Waiting', skipped='Skipped', running='● Running',
                         done='✓ Done', failed='✗ Failed')[item.status]
            elapsed = now - item.started if item.status == 'running' else item.elapsed
            table.update_cell(name, 'State', Text(state, style=color))
            table.update_cell(name, 'Elapsed', f'{elapsed:.1f}s' if item.started else '—')
            if self.dashboard.fitting:
                table.update_cell(name, 'Progress', f'{item.count / item.total:.0%}' if item.total else '—')
        latest = next((name for name in reversed(stages) if stages[name].started), None)
        name = self.selected or active or latest or next(iter(stages))
        if self.selected is None and not table.has_focus:
            table.move_cursor(row=list(stages).index(name))
        item = stages[name]
        work = item.operation or item
        elapsed = now - work.started if item.status == 'running' else item.elapsed
        summary = finished and self.failure is None and self.selected is None
        detail = work.detail or item.status.capitalize()
        if name == 'Fit grains' and item.status == 'pending':
            if stages['Detector images'].status == 'running':
                detail = 'Waiting for detector pixels before measuring spots'
            elif stages['Predict reflections'].status == 'running':
                detail = 'Waiting for first-pass reflection predictions'
        if summary:
            # Keep the grain and completeness results visible above the longer timing details.
            entries = sorted(diagnostics.items(), key=lambda entry: entry[0] in ('Score workload', 'Scoring rate'))
            detail = '\n'.join(f'{key}: {value}' for key, value in entries)
            detail = detail or self.dashboard.message or 'Workflow complete'
        heading = 'FIT SUMMARY' if self.dashboard.fitting else 'INDEXING SUMMARY'
        self.query_one('#stage-name', Static).update(heading if summary else name)
        self.query_one('#detail', Static).update(detail)
        counts = self.query_one('#counts', Static)
        counts.display = not summary
        count_text = f'{work.count:,} / {work.total:,} {work.unit}' if work.total else '—'
        since_update = now - (work.updated or work.started)
        if item.status == 'running' and since_update >= 5:
            count_text += f'\nLast update {since_update:,.0f} s ago'
        counts.update(count_text)
        bar = self.query_one('#progress', ProgressBar)
        bar.display = not summary and item.status not in ('pending', 'skipped') and not (
            finished and not work.total and item.status != 'done')
        if work.started != self._progress_started:
            bar.update(total=None, progress=0)
            self._progress_started = work.started
        bar.update(
            total=work.total or (1 if item.status == 'done' else None),
            progress=work.count if work.total else int(item.status == 'done'))
        rate = work.count / elapsed if elapsed > 0 and work.count else 0
        metric, caption = (('Mean completeness', 'MEAN COMPLETENESS') if self.dashboard.fitting
                           else ('Best trial', 'BEST COMPLETENESS'))
        self.query_one('#throughput-caption', Label).update(caption if finished else 'THROUGHPUT')
        throughput = '—'
        if rate:
            throughput = (f'{rate:,.0f} {work.unit}/s' if rate >= 1 else f'{1 / rate:,.1f} s/{work.unit}')
        self.query_one('#throughput', Static).update(diagnostics.get(metric, '—') if finished else throughput)
        log = self.query_one(RichLog)
        for event in events:
            log.write(Text(event))
        if finished and not self.presented:
            self.presented = True
            self.timer.pause()
            failed = self.failure is not None
            self.sub_title = 'FAILED' if failed else 'COMPLETE'
            status = self.query_one('#status', Static)
            status.add_class('failed' if failed else 'success')
            if isinstance(self.failure, KeyboardInterrupt):
                self.sub_title = 'CANCELLED'
                message = 'Workflow cancelled'
            elif failed:
                message = f'{type(self.failure).__name__}: {self.failure}'
                if isinstance(self.failure, Exception):
                    log.display = True
                    self.query_one('#logs', Button).label = 'Hide log'
                    log.write(Traceback.from_exception(
                        type(self.failure), self.failure, self.failure.__traceback__),
                        scroll_end=True)
            else:
                message = self.dashboard.message or 'Workflow complete'
            status.update(f'q to close · {message}')
            button = self.query_one('#cancel', Button)
            button.label, button.variant, button.disabled = 'Close', 'primary', False

    def refresh_reflections(self, hkls: dict[str, tuple[tuple[int, ...], ...]],
                            peaks: dict[tuple[int, ...], int]) -> None:
        rings = tuple(dict.fromkeys(hkl for group in hkls.values() for hkl in group))
        seeds = set(hkls.get('Seed', ()))
        rows = {hkl: (*(str(index) for index in hkl), '✓' if hkl in seeds else '—',
                      f'{peaks[hkl]:,}' if hkl in peaks else '—') for hkl in rings}
        if rows == self.reflection_rows:
            return
        table = self.query_one('#reflections', DataTable)
        if self.reflection_rows is None or rings != tuple(self.reflection_rows):
            table.clear()
            for row in rows.values():
                table.add_row(*row, key=' '.join(row[:3]))
        else:
            for row in rows.values():
                key = ' '.join(row[:3])
                table.update_cell(key, 'Peaks', row[-1], update_width=True)
                table.update_cell(key, 'Seed', row[-2])
        table.border_title = f'REFLECTIONS · {len(rings)} rings' if hkls else 'REFLECTIONS'
        table.border_subtitle = 'Peaks: — not measured' if hkls else 'Awaiting ring selection'
        self.reflection_rows = rows

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != 'stages':
            return
        self.selected = str(event.row_key.value)
        self.query_one('#inspection').border_title = 'STAGE DETAILS'
        self.refresh_progress()

    def action_follow(self) -> None:
        self.selected = None
        self.set_focus(None)
        self.query_one('#inspection').border_title = 'LIVE PROGRESS'
        self.refresh_progress()

    def action_logs(self) -> None:
        log = self.query_one(RichLog)
        log.display = not log.display
        self.query_one('#logs', Button).label = 'Hide log' if log.display else 'Show log'

    def action_pause_log(self) -> None:
        log = self.query_one(RichLog)
        log.auto_scroll = not log.auto_scroll
        self.query_one('#pause_log', Button).label = 'Pause log' if log.auto_scroll else 'Follow log'
        if log.auto_scroll:
            log.scroll_end(animate=False)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id:
            await self.run_action(event.button.id)

    def action_cancel(self) -> None:
        if self.finished.is_set():
            self.exit()
            return
        self.dashboard.cancelled.set()
        self.query_one('#cancel', Button).disabled = True
        self.query_one('#status', Static).update('Cancelling · waiting for current work to finish…')


OrientationDashboard = WorkflowDashboard
