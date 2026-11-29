"""Extract, select and refine grain reflections; schedule grains and write results."""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import replace

import logging
from functools import lru_cache, partial
from io import BytesIO
from itertools import compress
from multiprocessing import TimeoutError, get_context
from pathlib import Path
from time import perf_counter
from typing import Callable, Generator, Iterator, Mapping, Sequence, cast
import warnings

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import constants, rotations
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm._progress import activity, progress_bar, report_fit, stage
from hexrd.hedm._fit_images import fit_image_series, foreground_cache
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.instrument.hedm_instrument import _standard_pull_spots
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.material.material_data import Material
from hexrd.hedm.experiment import FitGrains, HedmExperiment
from hexrd.hedm.fitting.grains import (
    GrainFitProblem,
    ReflectionData,
    Reflections,
    SpotResults,
)
from hexrd.hedm.grain_data import (
    GrainData as GrainData,
    GrainFit,
    write_results as write_results,
)

from hexrd.hedm.spots import SpotMeasurements, SpotTable, measure_spots

logger = logging.getLogger(__name__)
OVERLAP_TABLE_FILE = 'overlap_table.npz'
_OVERLAP_INDEX_BYTES = 2 * 1024**2
SPOTS_OUT_FILE = 'spots_%05d.out'
PullSpotsData = tuple[list[bool], SpotResults]
FitResults = list[GrainFit]


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class FitGrainsContext:
    """Shared grain inputs: degree tolerances, radian eta/omega ranges."""

    plane_data: PlaneData
    instrument: HEDMInstrument
    image_series: dict[str, OmegaImageSeries]
    settings: FitGrains
    eta_ranges: np.ndarray
    omega_period: np.ndarray
    analysis_dir: str
    write_spots_files: bool = True
    return_pull_spots_data: bool = False

    def extract(
        self,
        grain_id: int,
        parameters: np.ndarray,
        tolerance: tuple[float, float, float],
        *, return_records: bool = True,
    ) -> tuple[GrainObservations, PullSpotsData | None]:
        """Extract/filter a grain at (tth, eta, omega) tolerances in degrees.

        Return fitting observations and the unfiltered (signal flags, spot records).
        Spot files follow this context's write_spots_files setting.
        """
        settings = self.settings
        tth, eta, omega = tolerance
        pull: Callable = self.instrument.pull_spots
        if getattr(pull, '__func__', None) is _standard_pull_spots:
            pull = partial(measure_spots, self.instrument)
        measurements = pull(
            self.plane_data,
            parameters,
            self.image_series,
            tth_tol=tth,
            eta_tol=eta,
            ome_tol=omega,
            npdiv=settings.npdiv,
            threshold=settings.require_threshold(),
            eta_ranges=self.eta_ranges,
            ome_period=self.omega_period,
            dirname=self.analysis_dir,
            filename=SPOTS_OUT_FILE % grain_id if self.write_spots_files else None,
        )
        if isinstance(measurements, SpotMeasurements):
            panels = measurements.panels
            raw = measurements.records() if return_records else None
        else:
            raw, panels = measurements, measurements[1]
        observations = determine_valid_reflections(
            panels, self.instrument, self.analysis_dir, grain_id=grain_id,
        )
        return observations, cast(PullSpotsData | None, raw)

    def problem(self, reflections: Reflections) -> GrainFitProblem:
        """Prepare the numerical problem once for a set of measured reflections."""
        return GrainFitProblem(
            self.instrument,
            reflections,
            self.plane_data.latVecOps['B'],
            self.plane_data.wavelength,
        )


_standard_extract = FitGrainsContext.extract


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class GrainObservations:
    """Panel centroids with pre-exclusion detections and recorded predictions.

    Predictions include missing peaks but exclude windows outside the scan.
    """

    panels: dict[str, ReflectionData]
    detected_count: int
    predicted_count: int

    @property
    def count(self) -> int:
        return sum(len(data) for data in self.panels.values())

    @property
    def completeness(self) -> float:
        return self.detected_count / float(self.predicted_count)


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
    image_series: dict[str, OmegaImageSeries] | None = None,
) -> FitGrainsContext:
    """Resolve inputs preserving exclusions; CLI selection uses load_fit_material."""
    settings = experiment.fit_grains
    settings.tolerance.iterations()  # Validate required settings before loading data.
    settings.require_threshold()
    series = fit_image_series(experiment) if image_series is None else image_series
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
    if settings.reset_exclusions:
        exclusions = settings.exclusion_parameters.copy()
        if settings.tth_max is not False:
            exclusions['tthmax'] = (
                max_tth(experiment.instrument)
                if settings.tth_max is True
                else np.radians(settings.tth_max)
            )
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
    grain_ids = set(ids)
    if len(grain_ids) != len(table):
        raise ValueError('Grain IDs in grains_table must be unique')
    if not np.all(np.isfinite(table[:, 3:15])):
        raise ValueError('Grain parameters must be finite')
    if ids_to_refine is not None:
        missing = set(ids_to_refine) - grain_ids
        if missing:
            raise ValueError(f'Requested grain IDs not found: {sorted(missing)}')
        return table[np.isin(ids, ids_to_refine)]
    return table.copy()


def fit_grain(
    grain_id: int, parameters: np.ndarray, context: FitGrainsContext
) -> GrainFitResult:
    """Copy twelve parameters, fit each tolerance pass, then optionally refit.

    Completeness includes saturated/overlapping detections, as in prior releases.
    """
    parameters = np.asarray(parameters, dtype=float).copy()
    if parameters.shape != (12,) or not np.all(np.isfinite(parameters)):
        raise ValueError('Grain parameters must be 12 finite values')
    settings = context.settings
    tolerances = settings.tolerance.iterations()
    extract = context.extract
    if not context.return_pull_spots_data and getattr(extract, '__func__', None) is _standard_extract:
        extract = partial(extract, return_records=False)
    for i, tolerance in enumerate(tolerances):
        observations, extracted = extract(grain_id, parameters, tolerance)
        if observations.detected_count <= 12:
            warnings.warn(
                f'Not enough valid reflections ({observations.detected_count}) to fit, exiting',
                RuntimeWarning,
                stacklevel=2,
            )
            chisq = np.inf
            break
        problem = context.problem(observations.panels)
        parameters = problem.fit(parameters)
        # The refit already validates the mapped predictions for the final pass.
        if i + 1 == len(tolerances) and settings.refit is not None:
            calculated = problem.predict(parameters, context.omega_period)
            refined = refine_valid_reflections(
                observations,
                calculated,
                context.instrument,
                context.image_series,
                settings.refit,
            )
            if refined.count > 12:
                problem = context.problem(refined.panels)
                parameters = problem.fit(parameters)
        chisq = problem.chisq(parameters, context.omega_period)
    return GrainFitResult(
        grain_id,
        observations.completeness,
        chisq,
        parameters,
        extracted if context.return_pull_spots_data else None,
    )


class NoPredictedReflections(RuntimeError):
    """No reflections intersect the measured detector and omega range."""


@lru_cache(maxsize=4)
def _overlap_index(archive: bytes) -> tuple[np.ndarray, ...] | None:
    """Index small panel archives as compact grain-sorted pairs per ring."""
    rings: list[np.ndarray] = []
    if len(archive) > _OVERLAP_INDEX_BYTES:
        return None
    with np.load(BytesIO(archive)) as tables:
        if sum(entry.file_size for entry in tables.zip.infolist()) > _OVERLAP_INDEX_BYTES:
            return None
        for group in tables.values():
            if group.ndim != 3 or group.shape[2] < 2 or group.dtype.kind != 'i':
                return None
            pairs = group[..., :2].reshape(-1, 2)
            rings.append(pairs[pairs[:, 0].argsort()])
    return tuple(rings)


def determine_valid_reflections(
    results: Mapping[str, list[list] | SpotTable],
    instrument: HEDMInstrument,
    analysis_dirname: str | Path,
    *,
    grain_id: int | None = None,
) -> GrainObservations:
    """Cull invalid, saturated, and overlapping spots; report legacy completeness.

    Detection counts and completeness precede saturation/overlap exclusions;
    the retained panel arrays contain only centroids eligible for fitting.
    """
    culled: dict[str, ReflectionData] = {}
    total = found = 0
    for name, spots in results.items():
        panel = instrument.detectors[name]
        ids = spots.peak_ids if isinstance(spots, SpotTable) else np.array([spot[0] for spot in spots])
        valid = ids >= 0
        keep = valid.copy()
        if panel.saturation_level is not None:
            intensities = spots.maximum if isinstance(spots, SpotTable) else np.array([spot[4] for spot in spots])
            keep[valid] &= intensities[valid] < panel.saturation_level
        path = Path(analysis_dirname) / name / OVERLAP_TABLE_FILE
        if path.exists():
            if grain_id is None:
                raise ValueError('grain_id is required when using an overlap table')
            index = None
            if (
                type(grain_id) is int and grain_id.bit_length() < 64
                and np.can_cast(ids.dtype, np.int64)
                and path.stat().st_size <= _OVERLAP_INDEX_BYTES
            ):
                with path.open('rb') as source:
                    index = _overlap_index(source.read(_OVERLAP_INDEX_BYTES + 1))
            if index is None:
                with np.load(path) as tables:
                    for group in tables.values():
                        for table in group:
                            keep &= ~np.isin(ids, table[table[:, 0] == grain_id, 1])
            else:
                for pairs in index:
                    grains = pairs[:, 0]
                    lo = grains.searchsorted(grain_id)
                    hi = grains.searchsorted(grain_id, 'right')
                    if hi > lo:
                        keep &= ~np.isin(ids, pairs[lo:hi, 1])
        if not np.any(keep):
            culled[name] = ReflectionData.from_spots([])
        elif isinstance(spots, SpotTable):
            xyo = np.column_stack((spots.measured_xy[keep], spots.measured_angles[keep, 2]))
            culled[name] = ReflectionData(spots.hkls[keep].T, xyo)
        else:
            culled[name] = ReflectionData.from_spots(list(compress(spots, keep)))
        total += len(ids)
        found += int(np.count_nonzero(valid))
    if total == 0:
        raise NoPredictedReflections(
            'simulated number of reflections is 0; '
            'check instrument config or grain parameters'
        )
    return GrainObservations(culled, found, total)


def refine_valid_reflections(
    observations: GrainObservations,
    xyo_det_fit_dict: dict[str, np.ndarray],
    instrument: HEDMInstrument,
    imgser_dict: dict[str, OmegaImageSeries],
    refit: tuple[float, float],
) -> GrainObservations:
    """Retain centroids within pixel and omega-step tolerances of the fit."""
    refined: dict[str, ReflectionData] = {}
    ims = next(iter(imgser_dict.values()))
    start, stop = ims.metadata['omega'][0]
    omega_step = stop - start
    for name, spots in observations.panels.items():
        if not len(spots):
            continue
        panel = instrument.detectors[name]
        calculated = xyo_det_fit_dict[name]
        measured = spots.xyo
        xy_tolerance = np.array([panel.pixel_size_col, panel.pixel_size_row]) * refit[0]
        xy_ok = np.all(abs(measured[:, :2] - calculated[:, :2]) <= xy_tolerance, axis=1)
        omega_error = np.degrees(rotations.angularDifference(measured[:, 2], calculated[:, 2]))
        keep = xy_ok & (omega_error <= refit[1] * omega_step)
        refined[name] = spots.select(keep)
    return replace(observations, panels=refined)


_worker_context: FitGrainsContext | None = None


def _fit_row(
    row: np.ndarray, *, rolling: bool, context: FitGrainsContext | None = None,
) -> GrainFitResult:
    context = context or _worker_context
    assert context is not None
    grain_id, parameters = int(row[0]), row[3:15]
    try:
        return fit_grain(grain_id, parameters, context)
    except NoPredictedReflections:
        if not rolling:
            raise
        return GrainFitResult(grain_id, 0., np.inf, parameters)


def _initialize_worker(context: FitGrainsContext, rolling: bool) -> None:
    global _worker_context
    _worker_context = context
    if rolling:
        warnings.filterwarnings('ignore', message='Not enough valid reflections', category=RuntimeWarning)
        logging.getLogger().addFilter(lambda r: r.msg != 'window for %s falls outside omega range')


def _until_canceled(
    next_result: Callable[[float], GrainFitResult], count: int, canceled: Callable[[], bool]
) -> Iterator[GrainFitResult]:
    while count and not canceled():
        try:
            result = next_result(0.25)
        except TimeoutError:
            continue
        yield result
        count -= 1


def fit_rows(
    table: np.ndarray, context: FitGrainsContext, workers: int,
    canceled: Callable[[], bool] | None = None, *, rolling: bool = False,
    show_progress: bool = False,
) -> Generator[GrainFitResult, None, None]:
    """Yield fits in table order and report each result after its caller consumes it."""
    workers = min(workers, len(table))
    with (
        ExitStack() as stack,
        progress_bar(total=len(table), unit='grain', disable=not show_progress) as bar,
    ):
        if not len(table):
            return
        if workers == 1 and canceled is None:
            rows: Iterator[GrainFitResult] = map(partial(_fit_row, context=context, rolling=rolling), table)
        else:
            processes = get_context('spawn') if rolling else constants.mp_context
            if processes.get_start_method() == 'fork':
                for series in context.image_series.values():
                    adapter = getattr(series, '_adapter', None)
                    if getattr(adapter, '_budget', 0) is None:
                        series[0]  # Share eager frames through copy-on-write.
            pool = stack.enter_context(processes.Pool(workers, _initialize_worker, (context, rolling)))
            run = partial(_fit_row, rolling=rolling)
            if canceled is None:
                chunksize = max(1, min(4, len(table) // (4 * workers)))
                rows = pool.imap(run, table, chunksize=chunksize)
            else:
                rows = _until_canceled(pool.imap(run, table).next, len(table), canceled)
        for result in rows:
            yield result
            report_fit(result.grain_id, result.completeness, result.chisq)
            bar.update()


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
        for name in ('Detector images', 'Fit grains'):
            with stage(name):
                activity('No grains selected')
        return ([], {}) if return_pull_spots_data else []
    started = perf_counter()
    with ExitStack() as stack:
        with stage('Detector images'):
            context = prepare_fit_grains(
                experiment, material, write_spots_files=write_spots_files,
                return_pull_spots_data=return_pull_spots_data,
            )
            images = stack.enter_context(foreground_cache(
                context.image_series, context.settings.require_threshold(),
                len(table) >= 16, check_if_canceled_func,
            ))
            if images is None or (check_if_canceled_func and check_if_canceled_func()):
                logger.info('Fit grains canceled.')
                return None
            context = replace(context, image_series=images)
        workers = min(experiment.max_workers, len(table))
        with (
            stage('Fit grains'),
            closing(fit_rows(table, context, workers, check_if_canceled_func, show_progress=show_progress)) as rows,
        ):
            activity(f'Workers: {workers} · Tolerance passes: {len(context.settings.tolerance.iterations())}')
            fits, spots = [], {}
            for result in rows:
                fits.append(result.as_tuple())
                if result.spots is not None:
                    spots[result.grain_id] = result.spots
            if len(fits) < len(table):
                logger.info('Fit grains canceled.')
                return None
    logger.info('fitting took %f seconds', perf_counter() - started)
    return (fits, spots) if return_pull_spots_data else fits
