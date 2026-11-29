"""Terminal progress shared by indexing and grain fitting."""

from __future__ import annotations

from _thread import LockType
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar, Token
import logging
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from time import monotonic
from typing import Any, Iterable, Iterator, Literal, Protocol, TextIO

from pydantic.dataclasses import dataclass


logger = logging.getLogger('hexrd.hedm')
_dashboard: ContextVar[Dashboard | Literal[False] | None] = ContextVar('hedm_dashboard', default=None)
_active: ContextVar[_Stage | None] = ContextVar('hedm_stage', default=None)
_abort: ContextVar[threading.Event | None] = ContextVar('orientation_abort', default=None)
FIT_STAGES = ('Configuration', 'Initial grains', 'Fit material', 'Detector images', 'Fit grains', 'Write results')
STAGES = ('Configuration', 'Material', 'Eta/omega maps', 'Fibers',
          'Sampling', 'Scoring', 'Clustering', 'Write results')


@dataclass
class _Stage:
    status: str = 'pending'
    started: float = 0.
    elapsed: float = 0.
    count: int = 0
    total: int = 0
    unit: str = ''
    detail: str = ''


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
def analysis_log(path: str | Path) -> Iterator[logging.FileHandler]:
    file = logging.FileHandler(path, mode='w')
    with _handler(file, logging.getLogger('hexrd').level, '%(asctime)s - %(name)s - %(message)s', '%m-%d %H:%M:%S'):
        yield file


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
            item.status, item.started = 'running', started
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

        yield SimpleNamespace(update=update, disable=False)


@contextmanager
def cancel_sibling_on_error() -> Iterator[None]:
    """Stop background grid generation when reading maps fails or is interrupted."""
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


def activity(message: str) -> None:
    dashboard = _dashboard.get()
    if dashboard:
        dashboard.check_cancelled()
        with dashboard.lock:
            if (item := _active.get()) is not None:
                item.detail = message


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

    def __init__(self, *, fitting: bool = False, realtime: bool = False) -> None:
        super().__init__()
        self.fitting = fitting
        self.realtime = realtime
        stages = ('Configuration', 'Acquisition', 'Rolling fit') if realtime else (FIT_STAGES if fitting else STAGES)
        self.stages = {name: _Stage() for name in stages}
        self.analysis = ''
        self.fit_window = ''
        self.ring_intensities: tuple[tuple[tuple[int, int, int], float], ...] = ()
        self.recent: deque[tuple[int, float, float]] = deque(maxlen=12)
        self.message = ''
        self.diagnostics: dict[str, str] = {}
        self.hkls: dict[str, tuple[tuple[int, ...], ...]] = {}
        self.peaks: dict[tuple[int, ...], int] = {}
        self.events: deque[str] = deque(maxlen=500)
        self.started = monotonic()
        self.cancelled = threading.Event()
        self.token: Token[Dashboard | Literal[False] | None] | None = None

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
