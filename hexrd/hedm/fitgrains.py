"""Refine grain orientations, positions, and inverse stretches from detector images.

The stages are independently callable: prepare inputs, fit a grain, and write
results. Multiprocessing only schedules grains; it uses the same fit as serial
execution. The established ``fit_grains`` tuple return format is preserved.
"""

from __future__ import annotations

import logging
from multiprocessing import TimeoutError
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence, cast
import warnings

import numpy as np
from pydantic.dataclasses import dataclass
from tqdm import tqdm

from hexrd.core import constants, rotations
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.material.material_data import Material
from hexrd.hedm.experiment import FitGrains, HedmExperiment
from hexrd.hedm.fitting.grains import (
    Reflections,
    SimulatedReflections,
    SpotResults,
    fitGrain,
    gFlag_ref,
    objFuncFitGrain,
)
from hexrd.hedm.grain_data import (
    GrainData as GrainData,
    GrainFit,
    write_results as write_results,
)

logger = logging.getLogger(__name__)
OVERLAP_TABLE_FILE = 'overlap_table.npz'
SPOTS_OUT_FILE = 'spots_%05d.out'
PullSpotsData = tuple[list[bool], SpotResults]
FitResults = list[GrainFit]


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class FitGrainsContext:
    """Shared, explicit inputs for every grain; angles follow pull_spots units.

    Tolerances are in degrees; eta ranges and the omega period are in radians.
    The legacy PlaneData object is confined to the pull_spots boundary.
    """

    plane_data: PlaneData
    instrument: HEDMInstrument
    image_series: dict[str, OmegaImageSeries]
    settings: FitGrains
    eta_ranges: np.ndarray
    omega_period: np.ndarray
    analysis_dir: str
    write_spots_files: bool = True
    return_pull_spots_data: bool = False


@dataclass(config={'arbitrary_types_allowed': True})
class GrainFitResult:
    """One fitted grain and, when requested, its final extracted reflections."""

    grain_id: int
    completeness: float
    chisq: float
    parameters: np.ndarray
    spots: PullSpotsData | None = None

    def as_tuple(self) -> GrainFit:
        return self.grain_id, self.completeness, self.chisq, self.parameters


def prepare_fit_grains(
    experiment: HedmExperiment,
    material: Material | None = None,
    *,
    write_spots_files: bool = True,
    return_pull_spots_data: bool = False,
) -> FitGrainsContext:
    """Resolve experiment inputs without changing the material's exclusions.

    Library callers retain their supplied material selection. The CLI applies
    its fit-specific exclusions with :func:`load_fit_material` before this step.
    """
    settings = experiment.fit_grains
    settings.tolerance.iterations()  # Validate required settings before loading data.
    if settings.threshold is None:
        raise ValueError('fit_grains.threshold is required')
    series = experiment.image_series
    if not series:
        raise ValueError('fit-grains requires at least one image series')
    omega_start = next(iter(series.values())).omega[0, 0]
    return FitGrainsContext(
        (material or experiment.get_active_material())._material.planeData,
        experiment.instrument,
        series,
        settings,
        experiment.eta_ranges,
        np.radians(omega_start + np.array([0.0, 360.0])),
        str(experiment.analysis_dir),
        write_spots_files,
        return_pull_spots_data,
    )


def load_fit_material(experiment: HedmExperiment) -> Material:
    """Apply the CLI's fit-specific HKL selection to the active material."""
    from hexrd.core.instrument import max_tth

    material = experiment.get_active_material()
    settings = experiment.fit_grains
    exclusions = settings.exclusion_parameters.copy()
    if settings.tth_max is not False:
        exclusions['tthmax'] = (
            max_tth(experiment.instrument)
            if settings.tth_max is True
            else np.radians(settings.tth_max)
        )
    if settings.reset_exclusions:
        material._material.planeData.exclude(**exclusions)
    return material


def select_grains(
    grains_table: np.ndarray, ids_to_refine: Sequence[int] | None = None
) -> np.ndarray:
    """Validate a grain table and select IDs in table order, owning the parameters."""
    table = np.atleast_2d(np.asarray(grains_table, dtype=float))
    if table.ndim != 2 or table.shape[1] < 15:
        raise ValueError('grains_table must have at least 15 columns')
    ids = table[:, 0]
    if not np.all(np.isfinite(ids) & (ids == np.floor(ids))):
        raise ValueError('Grain IDs must be finite integers')
    if len(set(ids)) != len(table):
        raise ValueError('Grain IDs in grains_table must be unique')
    if not np.all(np.isfinite(table[:, 3:15])):
        raise ValueError('Grain parameters must be finite')
    if ids_to_refine is not None:
        missing = set(ids_to_refine) - set(ids)
        if missing:
            raise ValueError(f'Requested grain IDs not found: {sorted(missing)}')
        table = table[np.isin(ids, ids_to_refine)]
    return table.copy()


def _fit_and_score(
    parameters: np.ndarray, reflections: Reflections, context: FitGrainsContext
) -> tuple[np.ndarray, float]:
    pd = context.plane_data
    parameters = fitGrain(
        parameters, context.instrument, reflections, pd.latVecOps['B'], pd.wavelength
    )
    chisq = objFuncFitGrain(
        parameters[gFlag_ref],
        parameters,
        gFlag_ref,
        context.instrument,
        reflections,
        pd.latVecOps['B'],
        pd.wavelength,
        context.omega_period,
        return_value_flag=2,
    )
    return parameters, float(cast(float, chisq))


def fit_grain(
    grain_id: int, parameters: np.ndarray, context: FitGrainsContext
) -> GrainFitResult:
    """Extract and fit one grain through the tolerance schedule, then refit.

    Input parameters are twelve values: exponential map, centroid, and inverse
    stretch in Mandel-Voigt order. They are copied, never modified in place.
    Completeness includes saturated and overlapping spots, as in prior releases.
    """
    parameters = np.asarray(parameters, dtype=float).copy()
    if parameters.shape != (12,) or not np.all(np.isfinite(parameters)):
        raise ValueError('Grain parameters must be 12 finite values')
    settings = context.settings
    if settings.threshold is None:
        raise ValueError('fit_grains.threshold is required')
    filename = SPOTS_OUT_FILE % grain_id if context.write_spots_files else None
    chisq = np.inf
    for tth, eta, omega in settings.tolerance.iterations():
        complvec, spots = context.instrument.pull_spots(
            context.plane_data,
            parameters,
            context.image_series,
            tth_tol=tth,
            eta_tol=eta,
            ome_tol=omega,
            npdiv=settings.npdiv,
            threshold=settings.threshold,
            eta_ranges=context.eta_ranges,
            ome_period=context.omega_period,
            dirname=context.analysis_dir,
            filename=filename,
            return_spot_list=False,
            check_only=False,
            interp='nearest',
        )
        reflections, count, completeness = determine_valid_reflections(
            spots, context.instrument, context.analysis_dir, grain_id=grain_id
        )
        if count <= 12:
            warnings.warn(
                f'Not enough valid reflections ({count}) to fit, exiting',
                RuntimeWarning,
                stacklevel=2,
            )
            chisq = np.inf
            break
        parameters, chisq = _fit_and_score(parameters, reflections, context)
    else:
        if settings.refit is not None:
            pd = context.plane_data
            calculated = cast(
                SimulatedReflections,
                objFuncFitGrain(
                    parameters[gFlag_ref],
                    parameters,
                    gFlag_ref,
                    context.instrument,
                    reflections,
                    pd.latVecOps['B'],
                    pd.wavelength,
                    context.omega_period,
                    simOnly=True,
                    return_value_flag=2,
                ),
            )
            refined, count = refine_valid_reflections(
                reflections,
                calculated,
                context.instrument,
                context.image_series,
                settings.refit,
            )
            if count > 12:
                parameters, chisq = _fit_and_score(parameters, refined, context)
    return GrainFitResult(
        grain_id,
        completeness,
        chisq,
        parameters,
        (
            cast(PullSpotsData, (complvec, spots))
            if context.return_pull_spots_data
            else None
        ),
    )


def determine_valid_reflections(
    results: SpotResults,
    instrument: HEDMInstrument,
    analysis_dirname: str | Path,
    *,
    grain_id: int | None = None,
) -> tuple[SpotResults, int, float]:
    """Cull invalid, saturated, and overlapping spots; report legacy completeness.

    The returned count and completeness count detected peaks before saturation
    and overlap exclusions, preserving the established fitting cutoff.
    """
    culled: SpotResults = {}
    total = found = 0
    for name, spots in results.items():
        panel = instrument.detectors[name]
        ids = np.array([spot[0] for spot in spots])
        valid = ids >= 0
        keep = valid.copy()
        if panel.saturation_level is not None:
            intensities = np.array([spot[4] for spot in spots])
            keep[valid] &= intensities[valid] < panel.saturation_level
        path = Path(analysis_dirname) / name / OVERLAP_TABLE_FILE
        if path.exists():
            if grain_id is None:
                raise ValueError('grain_id is required when using an overlap table')
            with np.load(path) as tables:
                for group in tables.values():
                    for table in group:
                        keep &= ~np.isin(ids, table[table[:, 0] == grain_id, 1])
        culled[name] = [spots[i] for i in np.flatnonzero(keep)]
        total += len(spots)
        found += int(np.count_nonzero(valid))
    if total == 0:
        raise RuntimeError(
            'simulated number of reflections is 0; '
            'check instrument config or grain parameters'
        )
    return culled, found, found / float(total)


def refine_valid_reflections(
    culled_results: SpotResults,
    xyo_det_fit_dict: SimulatedReflections,
    instrument: HEDMInstrument,
    imgser_dict: dict[str, OmegaImageSeries],
    refit: tuple[float, float],
) -> tuple[SpotResults, int]:
    """Retain centroids within pixel and omega-step tolerances of the fit."""
    refined: SpotResults = {}
    count = 0
    ims = next(iter(imgser_dict.values()))
    omega_step = sum(np.array([-1, 1]) * ims.metadata['omega'][0, :])
    for name, spots in culled_results.items():
        if not spots:
            continue
        panel = instrument.detectors[name]
        calculated = xyo_det_fit_dict[name]
        calculated_xy = calculated['calc_xy']
        if calculated_xy is None:
            raise ValueError(f'Missing fitted centroids for detector {name}')
        measured = np.atleast_2d(np.vstack([np.r_[s[7], s[6][-1]] for s in spots]))
        xdiff = abs(measured[:, 0] - calculated_xy[:, 0])
        ydiff = abs(measured[:, 1] - calculated_xy[:, 1])
        odiff = np.degrees(
            rotations.angularDifference(measured[:, 2], calculated['calc_omes'])
        )
        keep = (
            (xdiff <= refit[0] * panel.pixel_size_col)
            & (ydiff <= refit[0] * panel.pixel_size_row)
            & (odiff <= refit[1] * omega_step)
        )
        refined[name] = [spots[i] for i in np.flatnonzero(keep)]
        count += int(np.count_nonzero(keep))
    return refined, count


_worker_context: FitGrainsContext | None = None


def _initialize_worker(context: FitGrainsContext) -> None:
    global _worker_context
    _worker_context = context


def _fit_worker(row: np.ndarray) -> GrainFitResult:
    assert _worker_context is not None
    return fit_grain(int(row[0]), row[3:15], _worker_context)


def fit_grains(
    experiment: HedmExperiment,
    grains_table: np.ndarray,
    material: Material | None = None,
    show_progress: bool = False,
    ids_to_refine: Sequence[int] | None = None,
    write_spots_files: bool = True,
    check_if_canceled_func: Callable[[], bool] | None = None,
    return_pull_spots_data: bool = False,
) -> FitResults | tuple[FitResults, dict[int, PullSpotsData]] | None:
    """Fit selected grain IDs, returning tuples in input table order.

    With ``return_pull_spots_data``, also return final spot data keyed by grain
    ID. Cancellation returns None and terminates and joins all workers. A cancel
    callback forces process execution so an in-flight grain can be interrupted.
    """
    table = select_grains(grains_table, ids_to_refine)
    if not len(table):
        return ([], {}) if return_pull_spots_data else []
    context = prepare_fit_grains(
        experiment,
        material,
        write_spots_files=write_spots_files,
        return_pull_spots_data=return_pull_spots_data,
    )
    started = perf_counter()
    workers = min(experiment.max_workers, len(table))
    with tqdm(total=len(table), unit='grain', disable=not show_progress) as progress:
        if workers == 1 and check_if_canceled_func is None:
            results = []
            for row in table:
                results.append(fit_grain(int(row[0]), row[3:15], context))
                progress.update()
        else:
            if constants.mp_context.get_start_method() == 'fork':
                for series in context.image_series.values():
                    series[0]  # Share decoded frame caches through copy-on-write.
            with constants.mp_context.Pool(
                workers, _initialize_worker, (context,)
            ) as pool:
                pending = pool.imap(_fit_worker, table, chunksize=1)
                results = []
                while len(results) < len(table):
                    if check_if_canceled_func and check_if_canceled_func():
                        logger.info('Fit grains canceled.')
                        return None
                    try:
                        results.append(pending.next(timeout=0.25))
                    except TimeoutError:
                        continue
                    progress.update()
    logger.info('fitting took %f seconds', perf_counter() - started)
    fits = [result.as_tuple() for result in results]
    if return_pull_spots_data:
        return fits, {r.grain_id: r.spots for r in results if r.spots is not None}
    return fits
