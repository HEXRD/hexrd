"""Command-line orchestration for the independently callable grain-fitting stages."""

from __future__ import annotations

import argparse
import cProfile
from contextlib import nullcontext
import os
from pathlib import Path
import pstats
from typing import Any, TYPE_CHECKING

import numpy as np

from hexrd.hedm._progress import Dashboard, activity, diagnostic, stage
from hexrd.hedm.cli import analysis_log, logger, run_cli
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
    p.add_argument('--realtime', metavar='ENDPOINT', help='fit rolling windows from an EIGER ZeroMQ stream')
    p.add_argument('--channel', help='Stream2 threshold channel (automatic for a single channel)')
    p.add_argument('--window', type=int, default=360, metavar='FRAMES', help='frames per rolling fit (default 360)')
    p.add_argument('--stride', type=int, default=100, metavar='FRAMES', help='minimum frames between rolling fits')
    p.add_argument('--no-tui', action='store_true', help='use plain logs and exit on completion')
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
        activity(f'Reading estimate from {estimate}')
        return np.loadtxt(estimate, ndmin=2), orientations
    from hexrd.hedm.find_orientations import _write_grains_out, find_orientations, write_results

    path = Path(experiment.analysis_dir) / 'grains.out'
    accepted = Path(experiment.accepted_orientations_file)
    if orientations is None and not accepted.exists():
        activity('Finding initial orientations')
        result = find_orientations(experiment)
        write_results(result, experiment)
        orientations = result.grain_orientations
    else:
        if orientations is None:
            activity(f'Reading orientations from {accepted}')
            orientations = np.loadtxt(accepted, ndmin=2).T
        _write_grains_out(str(path), orientations)
    return np.loadtxt(path, ndmin=2).reshape(-1, 21), orientations


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser | None) -> None:
    if getattr(args, 'realtime', None):
        from hexrd.hedm.realtime import run_realtime
        run_cli(args, run_realtime, fitting=True)
    else:
        run_cli(args, _execute, fitting=True)


def _execute(args: argparse.Namespace, dashboard: Dashboard | None) -> None:
    from hexrd.hedm.fitgrains import fit_grains, load_fit_material, write_results

    with stage('Configuration'):
        base = HedmExperiment(args.yml, working_dir=os.getcwd())
        experiments = [base] + [
            HedmExperiment(args.yml, study=i, working_dir=os.getcwd())
            for i in range(len(base.studies))
        ]
        ids = None if args.grains is None else list(map(int, args.grains.split(',')))
    orientations = None
    for i, experiment in enumerate(experiments, 1):
        directory = Path(experiment.analysis_dir)
        if dashboard:
            dashboard.begin_analysis(f'{i}/{len(experiments)} · {experiment.analysis_name}')
        if (directory / 'grains.out').exists() and not (args.force or args.clean):
            raise FileExistsError(
                f'Analysis "{experiment.analysis_name}" already exists; '
                'specify --force or --clean to overwrite it'
            )
        directory.mkdir(parents=True, exist_ok=True)
        with analysis_log(directory / 'fit-grains.log') as logfile:
            logger.info('*** begin analysis "%s" ***', experiment.analysis_name)
            with cProfile.Profile() if args.profile else nullcontext() as profiler:
                with stage('Initial grains'):
                    table, orientations = _initial_grains(experiment, args.clean, orientations)
                with stage('Fit material'):
                    material = load_fit_material(experiment)
                    count = np.count_nonzero(~material._material.planeData.exclusions)
                    activity(f'{material.name} · {count} HKLs')
                    logger.info('using %d HKLs', count)
                fits = fit_grains(
                    experiment, table, material, show_progress=not args.quiet, ids_to_refine=ids,
                    check_if_canceled_func=dashboard.cancelled.is_set if dashboard else None,
                )
                if dashboard:
                    dashboard.check_cancelled()
                assert isinstance(fits, list)
                with stage('Write results'):
                    write_results(fits, experiment)
                    if dashboard:
                        diagnostic('Grains written', len(fits))
                        mean = f'{np.mean([r[1] for r in fits]):.1%}' if fits else '—'
                        diagnostic('Mean completeness', mean)
                        diagnostic('Output directory', directory)
            if profiler is not None:
                pstats.Stats(profiler, stream=logfile.stream).sort_stats('cumulative').print_stats(50)
            logger.info('Wrote %d grains to %s', len(fits), directory)
