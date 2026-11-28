"""Command-line orchestration for the independently callable grain-fitting stages."""

from __future__ import annotations

import argparse
import cProfile
from contextlib import nullcontext
import logging
import os
from pathlib import Path
import pstats
from typing import Any, TYPE_CHECKING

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
    p.add_argument(
        '-g',
        '--grains',
        type=str,
        default=None,
        help="comma-separated list of IDs to refine, defaults to all",
    )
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
    if orientations is None:
        path = Path(experiment.accepted_orientations_file)
        if path.exists():
            orientations = np.loadtxt(path, ndmin=2).T
        else:
            from hexrd.hedm.find_orientations import find_orientations, write_results

            result = find_orientations(experiment)
            write_results(result, experiment)
            orientations = result.grain_orientations
    from hexrd.hedm.grain_data import GrainData, grains_from_orientations

    path = Path(experiment.analysis_dir) / 'grains.out'
    GrainData.from_array(grains_from_orientations(orientations)).write_grains_out(path)
    return np.loadtxt(path, ndmin=2).reshape(-1, 21), orientations


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser | None) -> None:
    from hexrd.hedm.fitgrains import fit_grains, load_fit_material, write_results

    base = HedmExperiment(args.yml, working_dir=os.getcwd())
    experiments = [base] + [
        HedmExperiment(args.yml, study=i, working_dir=os.getcwd())
        for i in range(len(base.studies))
    ]
    logger = logging.getLogger('hexrd')
    previous_level = logger.level
    level = (
        logging.ERROR if args.quiet else (logging.DEBUG if args.debug else logging.INFO)
    )
    logger.setLevel(level)
    console = logging.StreamHandler()
    console.setLevel(logging.CRITICAL if args.quiet else level)
    console.setFormatter(
        logging.Formatter('%(asctime)s - %(message)s', '%y-%m-%d %H:%M:%S')
    )
    logger.addHandler(console)
    orientations = None
    try:
        for experiment in experiments:
            directory = Path(experiment.analysis_dir)
            if (directory / 'grains.out').exists() and not (args.force or args.clean):
                raise FileExistsError(
                    f'Analysis "{experiment.analysis_name}" already exists; '
                    'specify --force or --clean to overwrite it'
                )
            directory.mkdir(parents=True, exist_ok=True)
            for name in experiment.instrument.detectors:
                (directory / name).mkdir(exist_ok=True)
            logfile = logging.FileHandler(directory / 'fit-grains.log', mode='w')
            logfile.setLevel(level)
            logfile.setFormatter(
                logging.Formatter(
                    '%(asctime)s - %(name)s - %(message)s', '%m-%d %H:%M:%S'
                )
            )
            logger.addHandler(logfile)
            try:
                logger.info('*** begin analysis "%s" ***', experiment.analysis_name)
                profiler = cProfile.Profile() if args.profile else None
                with profiler if profiler is not None else nullcontext():
                    table, orientations = _initial_grains(
                        experiment, args.clean, orientations
                    )
                    material = load_fit_material(experiment)
                    logger.info(
                        'using %d HKLs',
                        np.count_nonzero(~material._material.planeData.exclusions),
                    )
                    ids = (
                        None
                        if args.grains is None
                        else [int(i) for i in args.grains.split(',')]
                    )
                    fits = fit_grains(
                        experiment,
                        table,
                        material,
                        show_progress=not args.quiet,
                        ids_to_refine=ids,
                    )
                    if fits is not None:
                        assert isinstance(fits, list)
                        write_results(fits, experiment)
                if profiler is not None:
                    pstats.Stats(profiler, stream=logfile.stream).sort_stats(
                        'cumulative'
                    ).print_stats(50)
                logger.info('*** end analysis "%s" ***', experiment.analysis_name)
            finally:
                logger.removeHandler(logfile)
                logfile.close()
    finally:
        logger.removeHandler(console)
        console.close()
        logger.setLevel(previous_level)
