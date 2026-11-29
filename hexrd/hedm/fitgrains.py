"""Extract, select and refine grain reflections; schedule grains and write results."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
from ctypes import Array, c_ubyte
from dataclasses import replace

import logging
from functools import lru_cache, partial
from io import BytesIO
from itertools import compress, islice
import multiprocessing as mp
from multiprocessing.context import BaseContext
from pathlib import Path
import pickle
import sys
from time import perf_counter
from typing import Callable, Generator, Iterator, Mapping, Sequence, cast
import warnings

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import constants, rotations
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm._progress import activity, progress_bar, report_fit, stage
from hexrd.hedm._fit_images import fit_image_series, foreground_cache, lazy_file_images
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.instrument.hedm_instrument import _standard_pull_spots
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.material.material_data import Material
from hexrd.hedm.experiment import FitGrains, HedmExperiment
from hexrd.hedm.fitting.grains import GrainFitProblem, ReflectionData, Reflections, SpotResults
from hexrd.hedm.grain_data import GrainData as GrainData, GrainFit, write_results as write_results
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
        return GrainFitProblem(self.instrument, reflections, self.plane_data.latVecOps['B'],
                               self.plane_data.wavelength)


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
    workers: int = 1,
    write_spots_files: bool = True,
    return_pull_spots_data: bool = False,
) -> FitGrainsContext:
    """Resolve inputs preserving exclusions; CLI selection uses load_fit_material."""
    settings = experiment.fit_grains
    settings.tolerance.iterations()  # Validate required settings before loading data.
    settings.require_threshold()
    series = fit_image_series(experiment, workers)
    if not series:
        raise ValueError('fit-grains requires at least one image series')
    omega_start = next(iter(series.values())).omega[0, 0]
    return FitGrainsContext(
        (material or experiment.get_active_material())._material.planeData,
        experiment.instrument, series, settings, experiment.eta_ranges,
        np.radians(omega_start + np.array([0.0, 360.0])), str(experiment.analysis_dir),
        write_spots_files, return_pull_spots_data,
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
            refined = refine_valid_reflections(observations, calculated, context.instrument,
                                               context.image_series, settings.refit)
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


@lru_cache(maxsize=4)
def _overlap_index(archive: bytes) -> np.ndarray | None:
    """Index small panel archives once for all rings, ordered by grain ID."""
    rings: list[np.ndarray] = []
    if len(archive) > _OVERLAP_INDEX_BYTES:
        return None
    with np.load(BytesIO(archive)) as tables:
        if sum(entry.file_size for entry in tables.zip.infolist()) > _OVERLAP_INDEX_BYTES:
            return None
        for group in tables.values():
            if group.ndim != 3 or group.shape[2] < 2 or group.dtype.kind != 'i':
                return None
            rings.append(group[..., :2].reshape(-1, 2))
    if not rings:
        return np.empty((0, 2), dtype=int)
    pairs = np.concatenate(rings)
    return pairs[pairs[:, 0].argsort()]


def _overlap_ids(path: Path, grain_id: int | None, dtype: np.dtype) -> Iterator[np.ndarray]:
    if grain_id is None:
        raise ValueError('grain_id is required when using an overlap table')
    if (type(grain_id) is int and grain_id.bit_length() < 64
            and np.can_cast(dtype, np.int64) and path.stat().st_size <= _OVERLAP_INDEX_BYTES):
        with path.open('rb') as source:
            pairs = _overlap_index(source.read(_OVERLAP_INDEX_BYTES + 1))
        if pairs is not None:
            grains = pairs[:, 0]
            yield pairs[grains.searchsorted(grain_id):grains.searchsorted(grain_id, 'right'), 1]
            return
    with np.load(path) as tables:
        for group in tables.values():
            for table in group:
                yield table[table[:, 0] == grain_id, 1]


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
        keep = ids >= 0
        found += int(np.count_nonzero(keep))
        total += len(ids)
        if panel.saturation_level is not None:
            intensities = spots.maximum if isinstance(spots, SpotTable) else np.array([spot[4] for spot in spots])
            keep[keep] = intensities[keep] < panel.saturation_level
        path = Path(analysis_dirname) / name / OVERLAP_TABLE_FILE
        if path.exists():
            for excluded in _overlap_ids(path, grain_id, ids.dtype):
                if excluded.size:
                    keep &= ~np.isin(ids, excluded)
        if not np.any(keep):
            culled[name] = ReflectionData.from_spots([])
        elif isinstance(spots, SpotTable):
            xyo = np.column_stack((spots.measured_xy[keep], spots.measured_angles[keep, 2]))
            culled[name] = ReflectionData(spots.hkls[keep].T, xyo)
        else:
            culled[name] = ReflectionData.from_spots(list(compress(spots, keep)))
    if total == 0:
        raise RuntimeError(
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


def _initialize_worker(state: FitGrainsContext | Array[c_ubyte]) -> None:
    global _worker_context
    _worker_context = pickle.loads(memoryview(state)) if isinstance(state, Array) else state


def _spawn_state(context: FitGrainsContext, processes: BaseContext) -> FitGrainsContext | Array[c_ubyte]:
    """Serialize fit inputs once and send each worker a shared-memory handle."""
    try:
        payload = pickle.dumps(context, protocol=pickle.HIGHEST_PROTOCOL)
        shared = processes.RawArray(c_ubyte, len(payload))
        memoryview(shared).cast('B')[:] = payload
        return shared
    except (pickle.PicklingError, TypeError, AttributeError, RuntimeError, OSError, MemoryError):
        # Custom readers can carry handles which only multiprocessing can transfer.
        return context


def _fit_batch(rows: np.ndarray) -> list[GrainFitResult]:
    assert _worker_context is not None
    return [fit_grain(int(row[0]), row[3:15], _worker_context) for row in rows]


def _fit_rows(
    table: np.ndarray, context: FitGrainsContext, workers: int,
    canceled: Callable[[], bool] | None, mp_context: BaseContext,
) -> Generator[GrainFitResult, None, None]:
    """Fit in table order. Poll in-flight work only when cancellation is enabled."""
    if workers == 1 and canceled is None:
        for row in table:
            yield fit_grain(int(row[0]), row[3:15], context)
        return
    state: FitGrainsContext | Array[c_ubyte] = context
    if mp_context.get_start_method() == 'fork':
        for series in context.image_series.values():
            adapter = getattr(series, '_adapter', None)
            if getattr(adapter, '_budget', 0) is None:
                series[0]  # Share eager frames through copy-on-write.
    elif workers > 1:
        state = _spawn_state(context, mp_context)

    logger.info('Starting %d fit workers (%s)', workers, mp_context.get_start_method())
    size = 1 if canceled else max(1, min(4, len(table) // (4 * workers)))
    batches = (table[i:i + size] for i in range(0, len(table), size))
    with ProcessPoolExecutor(workers, mp_context=mp_context, initializer=_initialize_worker,
                             initargs=(state,)) as pool:
        completed = False
        try:
            pending: deque[Future[list[GrainFitResult]]] = deque()
            for batch in islice(batches, 2 * workers):
                if canceled and canceled():
                    return
                pending.append(pool.submit(_fit_batch, batch))
            while pending:
                if canceled:
                    if canceled():
                        return
                    if not wait([pending[0]], timeout=0.1).done:
                        continue
                yield from pending[0].result()
                pending.popleft()
                if (next_batch := next(batches, None)) is not None:
                    pending.append(pool.submit(_fit_batch, next_batch))
            completed = True
        finally:
            if not completed:
                # Signal active fits, then let the executor join before unmapping images.
                # terminate_workers() on 3.14 shuts down with wait=False.
                for process in tuple(pool._processes.values()):
                    process.terminate()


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
    workers = min(experiment.max_workers, len(table))
    if sys.platform == 'win32':
        workers = min(workers, 61)  # ProcessPoolExecutor's Windows wait-handle limit.
    with ExitStack() as stack:
        with stage('Detector images'):
            context = prepare_fit_grains(
                experiment, material, workers=workers, write_spots_files=write_spots_files,
                return_pull_spots_data=return_pull_spots_data,
            )
            # A fork from the TUI can inherit a native lock owned by another thread.
            mp_context = (mp.get_context('spawn') if lazy_file_images(context.image_series)
                          else constants.mp_context)
            images = stack.enter_context(foreground_cache(
                context.image_series, context.settings.require_threshold(),
                len(table) >= 16, check_if_canceled_func,
            ))
            if images is None or (check_if_canceled_func and check_if_canceled_func()):
                logger.info('Fit grains canceled.')
                return None
            context = replace(context, image_series=images)
        with (
            stage('Fit grains'),
            closing(_fit_rows(table, context, workers, check_if_canceled_func, mp_context)) as rows,
            progress_bar(total=len(table), unit='grain', disable=not show_progress) as bar,
        ):
            activity(f'Workers: {workers} · Tolerance passes: {len(context.settings.tolerance.iterations())}')
            fits, spots = [], {}
            for result in rows:
                fits.append(result.as_tuple())
                if result.spots is not None:
                    spots[result.grain_id] = result.spots
                report_fit(result.grain_id, result.completeness, result.chisq)
                bar.update()
            if len(fits) < len(table):
                logger.info('Fit grains canceled.')
                return None
    logger.info('fitting took %f seconds', perf_counter() - started)
    return (fits, spots) if return_pull_spots_data else fits
