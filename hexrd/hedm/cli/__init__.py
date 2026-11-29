"""Shared terminal and file logging for the HEDM workflows."""

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager, ExitStack
import logging
from pathlib import Path
import sys

from hexrd.hedm._progress import Dashboard, quiet_progress

logger = logging.getLogger('hexrd')


def analysis_parser(
    sub_parsers: argparse._SubParsersAction, name: str, description: str, *,
    clean_help: str, epilog: str | None = None,
) -> argparse.ArgumentParser:
    """Register the arguments shared by indexing and fitting."""
    parser = sub_parsers.add_parser(name, description=description, help=description, epilog=epilog)
    parser.add_argument('yml', help='YAML configuration file')
    parser.add_argument('--no-tui', action='store_true', help='use plain logs and exit on completion')
    for short, flag, help_text in (
        ('q', 'quiet', "don't report progress in terminal"),
        ('f', 'force', 'overwrites existing analysis'),
        ('c', 'clean', clean_help),
        ('p', 'profile', 'runs the analysis with cProfile enabled'),
    ):
        parser.add_argument(f'-{short}', f'--{flag}', action='store_true', help=help_text)
    return parser


@contextmanager
def _handler(handler: logging.Handler, level: int, fmt: str, datefmt: str) -> Iterator[None]:
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt, datefmt))
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


@contextmanager
def analysis_log(path: str | Path) -> Iterator[logging.FileHandler]:
    file = logging.FileHandler(path, mode='w')
    with _handler(file, logger.level, '%(asctime)s - %(name)s - %(message)s', '%m-%d %H:%M:%S'):
        yield file


def run_cli(
    args: argparse.Namespace, workflow: Callable[[argparse.Namespace, Dashboard | None], None],
    *, fitting: bool = False,
) -> None:
    quiet = getattr(args, 'quiet', False)
    plain = getattr(args, 'no_tui', False)
    interactive = not (quiet or plain) and sys.stdin.isatty() and Dashboard.supported(sys.stderr)
    dashboard = Dashboard(fitting=fitting, realtime=bool(getattr(args, 'realtime', None))) if interactive else None

    def run() -> None:
        level = logging.ERROR if quiet else (
            logging.DEBUG if getattr(args, 'debug', False) else logging.INFO
        )
        with ExitStack() as stack:
            stack.callback(logger.setLevel, logger.level)
            stack.callback(setattr, logger, 'propagate', logger.propagate)
            logger.setLevel(level)
            logger.propagate = False
            stack.enter_context(_handler(
                dashboard or logging.StreamHandler(), logging.CRITICAL if quiet else level,
                '%(asctime)s - %(message)s', '%y-%m-%d %H:%M:%S',
            ))
            if dashboard:
                dashboard.start()
            with quiet_progress(quiet or plain):
                workflow(args, dashboard)

    if dashboard is None:
        return run()
    from hexrd.hedm._dashboard import WorkflowDashboard

    app = WorkflowDashboard(dashboard, run, args.yml)
    app.run()
    if dashboard.message:
        print(dashboard.message, file=sys.stderr)
    if app.failure is not None:
        raise app.failure
