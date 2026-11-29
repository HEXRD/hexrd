"""The ``hexrd find-orientations`` command."""

import argparse
import os
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace

import numpy as np

from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.find_orientations import find_orientations, write_results
from hexrd.hedm._progress import Dashboard, stage
from hexrd.hedm.cli import analysis_log, analysis_parser, logger, run_cli

descr = 'Process rotation image series to find grain orientations'
example = """
examples:
    hexrd find-orientations configuration.yml
"""


def configure_parser(sub_parsers: argparse._SubParsersAction) -> None:
    p = analysis_parser(
        sub_parsers, 'find-orientations', descr,
        clean_help='overwrites existing analysis, including cached eta-omega maps',
        epilog='Interactive terminals show a live stage dashboard; redirected output uses plain logs.',
    )
    p.add_argument(
        '--hkls',
        metavar='HKLs',
        type=str,
        default=None,
        help="""\
          list hkl entries in the materials file to use for fitting;
          if None, defaults to list specified in the yml file""",
    )
    p.add_argument(
        '--study',
        type=int,
        default=None,
        help='apply the Nth study overlay of a multi-document config',
    )
    p.set_defaults(func=execute)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser | None) -> None:
    run_cli(args, _execute)


def _execute(args: argparse.Namespace, dashboard: Dashboard | None) -> None:
    with ExitStack() as stack:
        logger.info('=== begin find-orientations ===')

        with stage('Configuration'):
            experiment = HedmExperiment(
                args.yml,
                study=getattr(args, 'study', None),
                working_dir=os.getcwd(),
                new_file_placement=False,
            )
            if experiment.active_material.dmin is None:
                experiment.active_material.dmin = 0.5
            hkls = getattr(args, 'hkls', None)
            if isinstance(hkls, str):
                hkls = [int(i) for i in hkls.split(',') if i]
            if hkls:
                fo = experiment.find_orientations
                experiment.find_orientations = replace(
                    fo,
                    orientation_maps=replace(
                        fo.orientation_maps, active_hkls=np.asarray(hkls, dtype=int)
                    ),
                )

            accepted = experiment.accepted_orientations_file
            if os.path.exists(accepted) and not (args.force or args.clean):
                logger.error(
                    '%s already exists. Change yml file or specify "force" or "clean"',
                    accepted,
                )
                sys.exit()

            os.makedirs(experiment.analysis_dir, exist_ok=True)
            logfile = experiment.find_orientations_logfile
            logger.info('logging to %s', logfile)
            stack.enter_context(analysis_log(logfile))

        if getattr(args, 'profile', False):
            import cProfile
            import io
            import pstats

        with cProfile.Profile() if getattr(args, 'profile', False) else nullcontext() as profile:
            results = find_orientations(experiment, clean=args.clean)
            with stage('Write results'):
                output_dir = write_results(results, experiment)
        if profile is not None:
            summary = io.StringIO()
            pstats.Stats(profile, stream=summary).sort_stats('cumulative').print_stats(50)
            logger.info('%s', summary.getvalue())
        logger.info(
            'found %d grain(s); results written to %s',
            results.num_grains, output_dir,
        )

        logger.info('=== end find-orientations ===')
