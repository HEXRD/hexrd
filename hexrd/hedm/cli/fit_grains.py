"""Command-line orchestration for the independently callable grain-fitting stages."""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

from hexrd.hedm._progress import Dashboard, diagnostic, stage
from hexrd.hedm.cli import analysis_log, analysis_parser, logger, profile_run, run_cli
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
    p = analysis_parser(sub_parsers, 'fit-grains', descr,
                        clean_help='overwrites existing analysis, uses initial orientations')
    p.add_argument('-g', '--grains', help='comma-separated list of IDs to refine, defaults to all')
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser | None) -> None:
    run_cli(args, _execute, fitting=True)


def _execute(args: argparse.Namespace, dashboard: Dashboard | None) -> None:
    from hexrd.hedm.fitgrains import FitGrainsSession
    from hexrd.hedm.workflow import _initial_grains, refine

    with stage('Configuration'):
        experiment = HedmExperiment(args.yml, working_dir=os.getcwd())
        total = 1 + len(experiment.studies)
        experiments = deque([experiment])
        experiments.extend(
            HedmExperiment(args.yml, study=i, working_dir=os.getcwd())
            for i in range(total - 1)
        )
        ids = None if args.grains is None else list(map(int, args.grains.split(',')))
    with FitGrainsSession() as session:
        orientations = None
        for i in range(1, total + 1):
            experiment = experiments.popleft()  # Release completed scans and their decoded frames.
            directory = Path(experiment.analysis_dir)
            if dashboard:
                dashboard.begin_analysis(f'{i}/{total} · {experiment.analysis_name}')
            if (directory / 'grains.out').exists() and not (args.force or args.clean):
                raise FileExistsError(
                    f'Analysis "{experiment.analysis_name}" already exists; '
                    'specify --force or --clean to overwrite it'
                )
            directory.mkdir(parents=True, exist_ok=True)
            with analysis_log(directory / 'fit-grains.log') as logfile:
                logger.info('*** begin analysis "%s" ***', experiment.analysis_name)
                with profile_run(args.profile, logfile):
                    table, orientations = _initial_grains(experiment, args.clean, orientations)
                    grains = refine(experiment, table, grain_ids=ids, show_progress=not args.quiet,
                                    canceled=dashboard.cancelled.is_set if dashboard else None,
                                    session=session if total > 1 else None)
                    if dashboard:
                        dashboard.check_cancelled()
                    assert grains is not None
                    if dashboard:
                        diagnostic('Grains written', grains.num_grains)
                        mean = f'{np.mean(grains.completeness):.1%}' if grains.num_grains else '—'
                        diagnostic('Mean completeness', mean)
                        diagnostic('Output directory', directory)
                logger.info('Wrote %d grains to %s', grains.num_grains, directory)
