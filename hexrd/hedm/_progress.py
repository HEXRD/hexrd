"""Terminal progress shared by indexing and grain fitting."""

from __future__ import annotations

from _thread import LockType
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from contextvars import ContextVar, Token
import logging
import os
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryFile
import threading
from types import SimpleNamespace
from time import monotonic
from typing import Any, Iterable, Iterator, Literal, Protocol, TextIO

from pydantic.dataclasses import dataclass


logger = logging.getLogger('hexrd.hedm')
_dashboard: ContextVar[Dashboard | Literal[False] | None] = ContextVar('hedm_dashboard', default=None)
_active: ContextVar[_Progress | None] = ContextVar('hedm_stage', default=None)
_abort: ContextVar[threading.Event | None] = ContextVar('orientation_abort', default=None)
StudyLog = tuple[str, tuple[str, ...]]
study_log: ContextVar[StudyLog | None] = ContextVar('hedm_study_log', default=None)
FIT_STAGES = ('Configuration', 'Initial grains', 'Fit material', 'Detector images',
              'Predict reflections', 'Fit grains', 'Write results')
STAGES = ('Configuration', 'Material', 'Eta/omega maps', 'Fibers',
          'Sampling', 'Scoring', 'Clustering', 'Write trial grid', 'Write results')


@dataclass
class _Progress:
    started: float = 0.
    updated: float = 0.
    count: int = 0
    total: int = 0
    unit: str = ''
    detail: str = ''


@dataclass
class _Stage(_Progress):
    status: str = 'pending'
    elapsed: float = 0.
    operation: _Progress | None = None


@contextmanager
def _handler(handler: logging.Handler, level: int, fmt: str, datefmt: str) -> Iterator[None]:
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt, datefmt))
    logger = logging.getLogger('hexrd')
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


@contextmanager
def redirect_console(streams: dict[str, TextIO], destination: TextIO) -> Iterator[None]:
    """Route Python streams, native writes and inherited worker descriptors together."""
    with ExitStack() as stack:
        for name, stream in streams.items():
            fd = stream.fileno()
            inherit = os.get_inheritable(fd)
            saved = os.dup(fd)
            stack.callback(os.close, saved)
            os.dup2(destination.fileno(), fd, inheritable=inherit)
            stack.callback(os.dup2, saved, fd, inheritable=inherit)
            stack.enter_context((redirect_stdout if name == 'stdout' else redirect_stderr)(destination))
        yield


@contextmanager
def worker_console(output: StudyLog | None) -> Iterator[None]:
    """Rebind a persistent worker's diagnostics for the duration of one study."""
    if output is None:
        yield
        return
    from ctypes import CDLL

    path, names = output
    with open(path, 'a', buffering=1) as log, redirect_console({n: getattr(sys, n) for n in names}, log):
        try:
            yield
        finally:
            # C stdio may retain text until process exit when writing to a file.
            CDLL('ucrtbase' if sys.platform == 'win32' else None).fflush(None)


@contextmanager
def analysis_log(path: str | Path) -> Iterator[logging.FileHandler]:
    # Both the workflow and its reusable worker append to this study's fresh log.
    file = logging.FileHandler(path, mode='w', delay=True)
    file.stream = open(file.baseFilename, 'w', opener=lambda name, flags: os.open(name, flags | os.O_APPEND))
    dashboard = _dashboard.get()
    with (
        _handler(file, logging.getLogger('hexrd').level, '%(asctime)s - %(name)s - %(message)s', '%m-%d %H:%M:%S'),
        redirect_console(dashboard._terminal_streams, file.stream) if dashboard else nullcontext(),
    ):
        streams = tuple(dashboard._terminal_streams) if dashboard else ()
        token = study_log.set((file.baseFilename, streams) if streams else None)
        try:
            yield file
        finally:
            study_log.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    dashboard = _dashboard.get()
    started = monotonic()
    logger.info('%s started', name)
    item = None
    if dashboard:
        dashboard.check_cancelled()
        with dashboard.lock:
            # Initial grains can invoke indexing inside the fitting workflow.
            item = dashboard.stages.get(name) or _Stage()
            token = _active.set(item)
            item.status, item.started, item.updated = 'running', started, started
            item.count = item.total = 0
            item.detail = ''
    try:
        yield
        if dashboard:
            dashboard.check_cancelled()
    except BaseException as exc:
        logger.error('%s failed: %s', name, str(exc) or type(exc).__name__)
        if dashboard and item:
            with dashboard.lock:
                item.status = 'failed'
        raise
    else:
        logger.info('%s complete (%.2fs)', name, monotonic() - started)
    finally:
        if dashboard and item:
            _active.reset(token)
            with dashboard.lock:
                item.elapsed = monotonic() - started
                if item.status == 'running':
                    item.status = 'done'


def skip_stage(name: str, detail: str) -> None:
    dashboard = _dashboard.get()
    if dashboard:
        dashboard.check_cancelled()
        with dashboard.lock:
            if name in dashboard.stages:
                dashboard.stages[name] = _Stage(status='skipped', detail=detail)
    logger.info('%s skipped: %s', name, detail)


@contextmanager
def operation(detail: str) -> Iterator[None]:
    """Show temporary work with its own clock and counter inside a dashboard stage."""
    dashboard, parent = _dashboard.get(), _active.get()
    if not dashboard or not isinstance(parent, _Stage):
        yield
        return
    dashboard.check_cancelled()
    work = _Progress(started=monotonic(), detail=detail)
    with dashboard.lock:
        parent.operation = work
    token = _active.set(work)
    try:
        yield
    finally:
        _active.reset(token)
        with dashboard.lock:
            parent.operation = None


class _ProgressBar(Protocol):
    disable: bool
    def update(self, count: int = 1) -> object: ...


@contextmanager
def progress_bar(**kwargs: Any) -> Iterator[_ProgressBar]:
    dashboard = _dashboard.get()
    if not dashboard:
        from tqdm import tqdm

        if dashboard is False:
            kwargs['disable'] = True
        with tqdm(**kwargs) as bar:
            yield bar
    else:
        item = _active.get()
        assert item is not None
        with dashboard.lock:
            item.total = kwargs['total']
            item.unit = kwargs['unit']
        def update(count: int = 1) -> None:
            dashboard.check_cancelled()
            with dashboard.lock:
                item.count += count
                if count:
                    item.updated = monotonic()

        yield SimpleNamespace(update=update, disable=False)


@contextmanager
def cancel_sibling_on_error() -> Iterator[None]:
    """Signal background work when a concurrent stage fails or is interrupted."""
    event = threading.Event()
    token = _abort.set(event)
    try:
        yield
    except BaseException:
        event.set()
        raise
    finally:
        _abort.reset(token)


def check_cancelled() -> None:
    event = _abort.get()
    if event is not None and event.is_set():
        raise KeyboardInterrupt
    dashboard = _dashboard.get()
    if dashboard:
        dashboard.check_cancelled()


def activity(message: str, *, progress: tuple[int, int, str] | None = None) -> None:
    dashboard = _dashboard.get()
    if dashboard:
        dashboard.check_cancelled()
        with dashboard.lock:
            if (item := _active.get()) is not None:
                item.detail = message
                item.updated = monotonic()
                if progress is not None:
                    item.count, item.total, item.unit = progress


def report_hkls(role: str, indices: Iterable[Iterable[int]]) -> None:
    hkls = tuple(map(tuple, indices))
    text = ', '.join('[' + ' '.join(map(str, hkl)) + ']' for hkl in hkls)
    logger.info('%s HKLs: %s', role, text or 'none', extra={'reflection': True})
    dashboard = _dashboard.get()
    if dashboard:
        with dashboard.lock:
            dashboard.hkls[role] = hkls


def report_peaks(hkl: Iterable[int], count: int) -> None:
    logger.info('Seed HKL %s: %d peaks', hkl, count, extra={'reflection': True})
    dashboard = _dashboard.get()
    if dashboard:
        with dashboard.lock:
            dashboard.peaks[tuple(hkl)] = count


def report_fit(grain_id: int, completeness: float, chisq: float) -> None:
    dashboard = _dashboard.get()
    if dashboard:
        with dashboard.lock:
            dashboard.recent.appendleft((grain_id, completeness, chisq))


def diagnostic(name: str, value: object) -> None:
    logger.info('%s: %s', name, value)
    dashboard = _dashboard.get()
    if dashboard:
        with dashboard.lock:
            dashboard.diagnostics[name] = str(value)


@contextmanager
def quiet_progress(quiet: bool) -> Iterator[None]:
    token = _dashboard.set(False if quiet else _dashboard.get())
    try:
        yield
    finally:
        _dashboard.reset(token)


class Dashboard(logging.Handler):
    """Thread-safe progress shared by the workflow and the terminal app."""

    disable = False  # Same progress interface as tqdm.
    lock: LockType  # logging.Handler creates this when initialized.

    @staticmethod
    def supported(stream: TextIO) -> bool:
        return stream.isatty() and os.environ.get('TERM') != 'dumb'

    def __init__(self, *, fitting: bool = False) -> None:
        super().__init__()
        self.fitting = fitting
        self.stages = {name: _Stage() for name in (FIT_STAGES if fitting else STAGES)}
        self.analysis = ''
        self.recent: deque[tuple[int, float, float]] = deque(maxlen=12)
        self.message = ''
        self.diagnostics: dict[str, str] = {}
        self.hkls: dict[str, tuple[tuple[int, ...], ...]] = {}
        self.peaks: dict[tuple[int, ...], int] = {}
        self.events: deque[str] = deque(maxlen=500)
        self.started = monotonic()
        self.cancelled = threading.Event()
        self.token: Token[Dashboard | Literal[False] | None] | None = None
        self._terminal_streams: dict[str, TextIO] = {}

    @contextmanager
    def terminal(self) -> Iterator[None]:
        """Give Textual its own terminal handles before it constructs its driver."""
        with ExitStack() as stack:
            stack.callback(self._terminal_streams.clear)
            for name in ('stdout', 'stderr'):
                attr = f'__{name}__'
                stream = getattr(sys, attr)
                if stream is None or not stream.isatty():
                    continue
                stream.flush()
                screen = stack.enter_context(open(os.dup(stream.fileno()), 'w', buffering=1,
                                                  encoding=stream.encoding, errors=stream.errors))
                stack.callback(setattr, sys, attr, stream)
                setattr(sys, attr, screen)
                self._terminal_streams[name] = stream
            # Diagnostics emitted outside a study still have somewhere to go
            # when startup fails before an analysis log exists.
            with TemporaryFile(mode='w+', encoding='utf-8', errors='replace') as pending:
                try:
                    with redirect_console(self._terminal_streams, pending):
                        yield
                finally:
                    pending.seek(0)
                    copyfileobj(pending, sys.stderr)

    def begin_analysis(self, name: str) -> None:
        with self.lock:
            self.analysis = name
            self.recent.clear()
            self.diagnostics.clear()
            self.stages.update((key, _Stage()) for key in FIT_STAGES[1:])

    def start(self) -> None:
        self.started = monotonic()
        self.token = _dashboard.set(self)

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise KeyboardInterrupt

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, 'reflection', False):
            return
        with self.lock:
            self.events.append(self.format(record))
            message = ' '.join(record.getMessage().split())
            if not message.startswith('==='):
                self.message = message

    def close(self) -> None:
        if self.token is not None:
            _dashboard.reset(self.token)
            self.token = None
        super().close()
