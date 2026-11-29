"""Run the configured HEDM analyses and write their standard result files.

Pass a YAML path or an existing HedmExperiment to either workflow.
Use find_orientations.find_orientations and fitgrains.fit_grains for control
over individual numerical stages and output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import replace
import logging
from pathlib import Path

import numpy as np

from hexrd.hedm._progress import activity, stage
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.find_orientations import FindOrientationsResult
from hexrd.hedm.grain_data import GrainData, load_grain_seeds

__all__ = ['HedmExperiment', 'index', 'refine']
logger = logging.getLogger('hexrd.hedm')


def _as_experiment(source: HedmExperiment | str | Path, *, load_images: bool = True) -> HedmExperiment:
    if isinstance(source, (str, Path)):
        return HedmExperiment(str(source), load_images=load_images)
    return source


def index(experiment: HedmExperiment | str | Path, *, clean: bool = False) -> FindOrientationsResult:
    """Find orientations and write accepted orientations, trial scores and seed grains."""
    from hexrd.hedm.find_orientations import find_orientations, write_results

    experiment = _as_experiment(experiment)
    Path(experiment.analysis_dir).mkdir(parents=True, exist_ok=True)
    if experiment.active_material.dmin is None:
        experiment = copy(experiment)
        experiment.active_material = replace(experiment.active_material, dmin=0.5)
    result = find_orientations(experiment, clean=clean)
    with stage('Write results'):
        output = write_results(result, experiment)
    logger.info('found %d grain(s); results written to %s', result.num_grains, output)
    return result


@stage('Initial grains')
def _initial_grains(
    experiment: HedmExperiment, clean: bool, orientations: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resolve the estimate or accepted orientations, carrying quaternions between studies."""
    directory = Path(experiment.analysis_dir)
    directory.mkdir(parents=True, exist_ok=True)
    table, orientations = load_grain_seeds(experiment, clean, orientations, output=directory / 'grains.out')
    if table is None:
        from hexrd.hedm.find_orientations import _write_index_results, find_orientations

        activity('Finding initial orientations')
        result = find_orientations(experiment)
        table, orientations = _write_index_results(result, experiment), result.grain_orientations
    return table, orientations


def refine(
    experiment: HedmExperiment | str | Path, grains: np.ndarray | None = None, *,
    grain_ids: Sequence[int] | None = None, clean: bool = False,
    write_spots_files: bool = True, show_progress: bool = False,
    canceled: Callable[[], bool] | None = None,
) -> GrainData | None:
    """Fit a grain table, write grains.out and grains.npz, and return the saved data.

    Without a table, use the YAML estimate, accepted orientations, or run indexing.
    A clean run skips the YAML estimate. Selected IDs keep their input table order.
    Cancellation returns None before writing a final fit table.
    """
    from hexrd.hedm.fitgrains import fit_grains, load_fit_material, write_results

    experiment = _as_experiment(experiment)
    if grains is None:
        grains, _ = _initial_grains(experiment, clean)
    with stage('Fit material'):
        material = load_fit_material(experiment)
        count = np.count_nonzero(~material._material.planeData.exclusions)
        activity(f'{material.name} · {count} HKLs')
        logger.info('using %d HKLs', count)
    fits = fit_grains(
        experiment, grains, material, ids_to_refine=grain_ids, write_spots_files=write_spots_files,
        show_progress=show_progress, check_if_canceled_func=canceled,
    )
    if fits is None or (canceled and canceled()):
        return None
    assert isinstance(fits, list)
    with stage('Write results'):
        return write_results(fits, experiment)
