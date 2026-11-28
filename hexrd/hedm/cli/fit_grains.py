"""Command-line orchestration for the independently callable grain-fitting stages."""

from __future__ import annotations

import argparse
import cProfile
from contextlib import ExitStack, contextmanager, nullcontext
import logging
import os
from pathlib import Path
import pstats
from typing import Any, Iterator, TYPE_CHECKING

import numpy as np

from hexrd.hedm.experiment import HedmExperiment

if TYPE_CHECKING:
    from hexrd.hedm.grain_data import GrainData, write_results


def __getattr__(name: str) -> Any:
    # Preserve historical imports without loading the solver for CLI help.
    if name in ('GrainData', 'write_results'):
        from hexrd.hedm import grain_data

        return getattr(grain_data, name)
    raise AttributeError(name)


__all__ = ['GrainData', 'write_results', 'configure_parser', 'execute']

descr = 'Extracts G vectors, grain position and strain'
example = "hexrd fit-grains configuration.yml"


def configure_parser(sub_parsers: argparse._SubParsersAction) -> None:
    p = sub_parsers.add_parser('fit-grains', description=descr, help=descr)
    p.add_argument('yml', type=str, help='YAML configuration file')
    p.add_argument('-g', '--grains', help='comma-separated list of IDs to refine, defaults to all')
    for short, name, help_text in (
        ('q', 'quiet', "don't report progress in terminal"),
        ('c', 'clean', 'overwrites existing analysis, uses initial orientations'),
        ('f', 'force', 'overwrites existing analysis'),
        ('p', 'profile', 'runs the analysis with cProfile enabled'),
    ):
        p.add_argument(f'-{short}', f'--{name}', action='store_true', help=help_text)
    p.set_defaults(func=execute)


def _initial_grains(
    experiment: HedmExperiment, clean: bool, orientations: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    estimate = experiment.fit_grains.estimate
    if estimate is not None and not clean:
        return np.loadtxt(estimate, ndmin=2), orientations
    from hexrd.hedm.find_orientations import _write_grains_out, find_orientations, write_results

    path = Path(experiment.analysis_dir) / 'grains.out'
    accepted = Path(experiment.accepted_orientations_file)
    if orientations is None and not accepted.exists():
        result = find_orientations(experiment)
        write_results(result, experiment)
        orientations = result.grain_orientations
    else:
        if orientations is None:
            orientations = np.loadtxt(accepted, ndmin=2).T
        _write_grains_out(str(path), orientations)
    return np.loadtxt(path, ndmin=2).reshape(-1, 21), orientations


@contextmanager
def _log_to(
    logger: logging.Logger, handler: logging.Handler, level: int, fmt: str, datefmt: str,
) -> Iterator[None]:
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt, datefmt))
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser | None) -> None:
    from hexrd.hedm.fitgrains import fit_grains, load_fit_material, write_results

    base = HedmExperiment(args.yml, working_dir=os.getcwd())
    experiments = [base] + [
        HedmExperiment(args.yml, study=i, working_dir=os.getcwd())
        for i in range(len(base.studies))
    ]
    logger = logging.getLogger('hexrd')
    level = (
        logging.ERROR if args.quiet else (logging.DEBUG if args.debug else logging.INFO)
    )
    orientations = None
    with ExitStack() as stack:
        stack.callback(logger.setLevel, logger.level)
        logger.setLevel(level)
        stack.enter_context(_log_to(
            logger, logging.StreamHandler(), logging.CRITICAL if args.quiet else level,
            '%(asctime)s - %(message)s', '%y-%m-%d %H:%M:%S',
        ))
        for experiment in experiments:
            directory = Path(experiment.analysis_dir)
            if (directory / 'grains.out').exists() and not (args.force or args.clean):
                raise FileExistsError(
                    f'Analysis "{experiment.analysis_name}" already exists; '
                    'specify --force or --clean to overwrite it'
                )
            directory.mkdir(parents=True, exist_ok=True)
            logfile = logging.FileHandler(directory / 'fit-grains.log', mode='w')
            with _log_to(logger, logfile, level, '%(asctime)s - %(name)s - %(message)s',
                         '%m-%d %H:%M:%S'):
                logger.info('*** begin analysis "%s" ***', experiment.analysis_name)
                with cProfile.Profile() if args.profile else nullcontext() as profiler:
                    table, orientations = _initial_grains(
                        experiment, args.clean, orientations
                    )
                    material = load_fit_material(experiment)
                    logger.info(
                        'using %d HKLs',
                        np.count_nonzero(~material._material.planeData.exclusions),
                    )
                    ids = None if args.grains is None else list(map(int, args.grains.split(',')))
                    fits = fit_grains(
                        experiment,
                        table,
                        material,
                        show_progress=not args.quiet,
                        ids_to_refine=ids,
                    )
                    assert isinstance(fits, list)
                    write_results(fits, experiment)
                if profiler is not None:
                    pstats.Stats(profiler, stream=logfile.stream).sort_stats(
                        'cumulative'
                    ).print_stats(50)
                logger.info('*** end analysis "%s" ***', experiment.analysis_name)
