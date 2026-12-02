"""Extract, select and refine grain reflections; schedule grains and write results."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager, nullcontext
from contextvars import copy_context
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
from threading import Event, current_thread, main_thread
from time import perf_counter
from typing import Any, Callable, Generator, Iterator, Mapping, Sequence, cast
import warnings

import numpy as np
from pydantic import SkipValidation
from pydantic.dataclasses import dataclass

from hexrd.core import constants, rotations
from hexrd.core.distortion.ge_41rt import GE_41RT, GE_41RT_newton
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.hedm._progress import (
    StudyLog, activity, progress_bar, report_fit, skip_stage, stage, study_log, worker_console,
)
from hexrd.hedm._fit_images import StudyFrames, SpotImageSeries, file_backed_images, fit_image_series, foreground_cache
from hexrd.core.instrument import GrainDataWriter, HEDMInstrument, PlanarDetector, max_tth
from hexrd.core.instrument.hedm_instrument import _standard_pull_spots
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.material.material_data import Material
from hexrd.core.utils.concurrent import distribute_tasks
from hexrd.hedm.experiment import FitGrains, HedmExperiment
from hexrd.hedm.fitting.grains import GrainFitError, GrainFitProblem, ReflectionData, Reflections, SpotResults
from hexrd.hedm.grain_data import GrainData as GrainData, GrainFit, GrainRow, write_results as write_results
from hexrd.hedm.spots import GrainPredictions, SpotMeasurements, SpotTable, _omega_step, _panel_series, measure_spots, predict_spots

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
    prepare_output_row: bool = False

    def extract(
        self,
        grain_id: int,
        parameters: np.ndarray,
        tolerance: tuple[float, float, float],
        *, return_records: bool = True, predictions: GrainPredictions | None = None,
    ) -> tuple[GrainObservations, PullSpotsData | None]:
        """Extract/filter a grain at (tth, eta, omega) tolerances in degrees.

        Return fitting observations and the unfiltered (signal flags, spot records).
        Spot files follow this context's write_spots_files setting.
        """
        settings = self.settings
        tth, eta, omega = tolerance
        pull: Callable = self.instrument.pull_spots
        if getattr(pull, '__func__', None) is _standard_pull_spots:
            pull = partial(measure_spots, self.instrument, sim_results=predictions)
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
    output_row: SkipValidation[GrainRow] | None = None

    def as_tuple(self) -> GrainFit:
        return self.grain_id, self.completeness, self.chisq, self.parameters


def _fit_views(
    experiment: HedmExperiment, workers: int, series: dict[str, OmegaImageSeries] | None = None,
) -> dict[str, OmegaImageSeries]:
    settings = experiment.fit_grains
    settings.tolerance.iterations()
    settings.require_threshold()
    if series is None:
        series = fit_image_series(experiment, workers)
    if not series:
        raise ValueError('fit-grains requires at least one image series')
    return series


def prepare_fit_grains(
    experiment: HedmExperiment,
    material: Material | None = None,
    *,
    workers: int = 1,
    write_spots_files: bool = True,
    return_pull_spots_data: bool = False,
    image_series: dict[str, OmegaImageSeries] | None = None,
    prepare_output_row: bool = False,
) -> FitGrainsContext:
    """Resolve inputs preserving exclusions; CLI selection uses load_fit_material."""
    settings = experiment.fit_grains
    series = _fit_views(experiment, workers, image_series)
    omega_start = next(iter(series.values())).omega[0, 0]
    return FitGrainsContext(
        (material or experiment.get_active_material())._material.planeData,
        experiment.instrument, series, settings, experiment.eta_ranges,
        np.radians(omega_start + np.array([0.0, 360.0])), str(experiment.analysis_dir),
        write_spots_files, return_pull_spots_data, prepare_output_row,
    )


def _fit_tth_limit(instrument: HEDMInstrument, planes: PlaneData) -> float:
    """Find a detector cutoff, stopping if every candidate ring is already covered."""
    highest = planes.getTTh(allHKLs=True).max(initial=0.)
    for panel in instrument.detectors.values():
        if (type(panel) is not PlanarDetector
                or (panel.distortion is not None and type(panel.distortion) not in (GE_41RT, GE_41RT_newton))
                or getattr(panel.pixel_angles, '__func__', None) is not PlanarDetector.pixel_angles):
            break
        # Actual pixel centers, projected with the calibration. A corner beyond
        # every candidate suffices; the maximum need not occur at a corner.
        xy = np.array([(x, y) for x in panel.col_pixel_vec[[0, -1]]
                       for y in panel.row_pixel_vec[[0, -1]]])
        angles, _ = PlanarDetector.cart_to_angles(panel, xy, apply_distortion=True)
        if not np.any(angles[:, 0] > highest + 1e-10):
            break
    else:
        if instrument.detectors:
            return float(highest)
    return max_tth(instrument)


@stage('Fit material')
def load_fit_material(experiment: HedmExperiment) -> Material:
    """Apply the CLI's fit-specific HKL selection to the active material."""
    material = experiment.get_active_material()
    planes = material._material.planeData
    settings = experiment.fit_grains
    if settings.reset_exclusions:
        exclusions = settings.exclusion_parameters.copy()
        if settings.tth_max is not False:
            exclusions['tthmax'] = (
                _fit_tth_limit(experiment.instrument, planes)
                if settings.tth_max is True
                else np.radians(settings.tth_max)
            )
        planes.exclude(**exclusions)
    count = np.count_nonzero(~planes.exclusions)
    activity(f'{material.name} · {count} HKLs')
    logger.info('using %d HKLs', count)
    return material


def select_grains(
    grains_table: np.ndarray, ids_to_refine: Sequence[int] | None = None
) -> np.ndarray:
    """Validate a grain table and select IDs in table order, owning the parameters."""
    table = np.atleast_2d(np.asarray(grains_table, dtype=float))
    if table.ndim != 2 or table.shape[1] < 15:
        raise ValueError('grains_table must have at least 15 columns')
    ids = table[:, 0]
    if not np.all(np.isfinite(ids) & (ids == np.floor(ids)) & (abs(ids) < 2**53)):
        raise ValueError('Grain IDs must be finite integers within the exact range of a float64 table')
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
    grain_id: int, parameters: np.ndarray, context: FitGrainsContext,
    *, first_predictions: GrainPredictions | None = None,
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
        if i == 0 and first_predictions is not None:
            observations, extracted = extract(grain_id, parameters, tolerance, predictions=first_predictions)
        else:
            observations, extracted = extract(grain_id, parameters, tolerance)
        if observations.detected_count <= 12 or 3 * observations.count <= len(parameters) + 1:
            warnings.warn(
                f'Not enough valid reflections ({observations.detected_count} detected, '
                f'{observations.count} eligible) to fit, exiting',
                RuntimeWarning,
                stacklevel=2,
            )
            chisq = np.inf
            break
        problem = context.problem(observations.panels)
        try:
            if settings.do_fit:
                parameters = problem.fit(parameters)
            if settings.do_fit and i + 1 == len(tolerances) and settings.refit is not None:
                calculated = problem.predict(parameters, context.omega_period)
                refined = refine_valid_reflections(observations, calculated, context.instrument,
                                                   context.image_series, settings.refit)
                if refined.count > 12:
                    problem = context.problem(refined.panels)
                    parameters = problem.fit(parameters)
        except GrainFitError as exc:
            warnings.warn(f'Grain {grain_id}: {exc}', RuntimeWarning, stacklevel=2)
            chisq = np.inf
            break
        chisq = problem.chisq(parameters, context.omega_period)
    completeness = observations.completeness
    return GrainFitResult(
        grain_id,
        completeness,
        chisq,
        parameters,
        extracted if context.return_pull_spots_data else None,
        GrainDataWriter.grain_row(grain_id, completeness, chisq, parameters)
        if context.prepare_output_row else None,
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
    images = _panel_series(instrument, imgser_dict)
    for name, spots in observations.panels.items():
        if not len(spots):
            continue
        panel = instrument.detectors[name]
        calculated = xyo_det_fit_dict[name]
        measured = spots.xyo
        xy_tolerance = np.array([panel.pixel_size_col, panel.pixel_size_row]) * refit[0]
        xy_ok = np.all(abs(measured[:, :2] - calculated[:, :2]) <= xy_tolerance, axis=1)
        omega_error = np.degrees(rotations.angularDifference(measured[:, 2], calculated[:, 2]))
        keep = xy_ok & (omega_error <= refit[1] * _omega_step(images[name]))
        refined[name] = spots.select(keep)
    return replace(observations, panels=refined)


class _SeedCache:
    """Disjoint, bounded slots for variable-sized first-pass geometry shared by fit workers."""

    def __init__(self, processes: BaseContext, count: int, stride: int) -> None:
        self.data = processes.RawArray(c_ubyte, count * stride)
        self.stride = stride

    def _slot(self, i: int) -> memoryview:
        return memoryview(self.data).cast('B')[i * self.stride:(i + 1) * self.stride]

    def store(self, i: int, geometry: GrainPredictions) -> bool:
        payload = pickle.dumps(geometry, protocol=pickle.HIGHEST_PROTOCOL)
        slot = self._slot(i)
        if len(payload) <= len(slot):
            slot[:len(payload)] = payload
            return True
        return False

    def get(self, i: int) -> GrainPredictions | None:
        slot = self._slot(i)
        # An empty or oversized entry is predicted on demand. Slots start zeroed.
        return pickle.loads(slot) if slot and slot[0] else None


_worker_context: FitGrainsContext | None = None
_worker_seeds: _SeedCache | None = None


class FitGrainsSession(AbstractContextManager['FitGrainsSession']):
    """Reuse detector pixels and a cancellable fit worker across consecutive studies."""

    def __init__(self) -> None:
        self.frames = StudyFrames()
        self._worker: ProcessPoolExecutor | None = None

    def __exit__(self, *exc: Any) -> None:
        try:
            self.stop_worker()
        finally:
            self.frames.close()

    def worker(self) -> ProcessPoolExecutor:
        if self._worker is None:
            self._worker = ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'))
        return self._worker

    def stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None


def _fit_study(row: np.ndarray, state: bytes, output: StudyLog | None) -> list[GrainFitResult]:
    """Fit in the warm worker with this study's material, seed, diagnostics and outputs."""
    with worker_console(output), warnings.catch_warnings(), ExitStack() as stack:
        context: FitGrainsContext = pickle.loads(state)
        for omega in context.image_series.values():
            stack.callback(cast(SpotImageSeries, omega._adapter).close)
        return [fit_grain(int(row[0]), row[3:15], context)]


def _initialize_worker(state: FitGrainsContext | Array[c_ubyte], seeds: _SeedCache | None = None) -> None:
    global _worker_context, _worker_seeds
    _worker_context = pickle.loads(memoryview(state)) if isinstance(state, Array) else state
    _worker_seeds = seeds


def _serialize_context(context: FitGrainsContext) -> bytes | None:
    try:
        return pickle.dumps(context, protocol=pickle.HIGHEST_PROTOCOL)
    except (pickle.PicklingError, TypeError, AttributeError, RuntimeError, OSError, MemoryError):
        # Custom readers can carry handles which only multiprocessing can transfer at startup.
        return None


def _spawn_state(context: FitGrainsContext, processes: BaseContext) -> FitGrainsContext | Array[c_ubyte]:
    """Serialize fit inputs once and send each worker a shared-memory handle."""
    payload = _serialize_context(context)
    if payload is None:
        return context
    try:
        shared = processes.RawArray(c_ubyte, len(payload))
        memoryview(shared).cast('B')[:] = payload
        return shared
    except (TypeError, AttributeError, RuntimeError, OSError, MemoryError):
        return context


def _predict_batch(rows: np.ndarray, first: int) -> tuple[int, int]:
    ctx, seeds = _worker_context, _worker_seeds
    assert ctx is not None and seeds is not None
    predictions = predict_spots(ctx.instrument, ctx.plane_data, rows[:, 3:15],
                                ctx.image_series, ctx.eta_ranges, ctx.omega_period)
    stored = sum(seeds.store(i, geometry) for i, geometry in enumerate(predictions, first))
    return len(predictions), stored


def _fit_batch(rows: np.ndarray, paths: dict[str, str] | None = None, first: int = 0) -> list[GrainFitResult]:
    assert _worker_context is not None
    if paths:
        images = _worker_context.image_series
        for name, path in paths.items():
            view = images[name]._adapter
            if not isinstance(view, SpotImageSeries):
                with np.load(Path(path) / 'index.npz') as stored:
                    images[name] = OmegaImageSeries(SpotImageSeries(view, path, stored['offsets']))
    return [fit_grain(int(row[0]), row[3:15], _worker_context,
                      first_predictions=_worker_seeds.get(i) if _worker_seeds else None)
            for i, row in enumerate(rows, first)]


def _first_pass(
    pool: ProcessPoolExecutor, table: np.ndarray, seed_count: int, workers: int,
    preparing: Future[dict[str, OmegaImageSeries] | None], canceled: Callable[[], bool] | None,
) -> dict[str, str] | None:
    """Predict from seeds while the reader works, then publish only complete pixel indices."""
    if seed_count and not preparing.done():
        with stage('Predict reflections'):
            predicted = cached = 0
            activity(f'Starting {workers} workers for first-pass predictions', progress=(0, seed_count, 'seeds'))
            pending: set[Future[Any]] = {preparing}
            pending.update(pool.submit(_predict_batch, table[i:j], i)
                           for i, j in distribute_tasks(seed_count, 4 * workers))
            while pending and pending != {preparing}:
                done, pending = wait(pending, timeout=0.1 if canceled else None, return_when=FIRST_COMPLETED)
                if canceled and canceled():
                    return None
                for future in done:
                    if future is preparing:
                        if preparing.result() is None:
                            return None
                    else:
                        count, stored = future.result()
                        predicted += count
                        cached += stored
                        activity('Predicting first-pass reflections', progress=(predicted, seed_count, 'seeds'))
            detail = f'Cached first-pass reflections for {cached:,} of {len(table):,} grains'
            activity(detail)
            logger.info(detail)
    else:
        skip_stage('Predict reflections', 'First-pass reflections will be computed during fitting')
    while canceled and not preparing.done():
        if canceled():
            return None
        wait([preparing], timeout=0.1)
    images = preparing.result()
    if images is None:
        return None
    return {name: index.path for name, series in images.items()
            if isinstance(index := series._adapter, SpotImageSeries)}


@contextmanager
def _fit_rows(
    table: np.ndarray, context: FitGrainsContext, workers: int,
    canceled: Callable[[], bool] | None, mp_context: BaseContext,
    preparing: Future[dict[str, OmegaImageSeries] | None] | None = None,
    session: FitGrainsSession | None = None,
) -> Iterator[Iterator[GrainFitResult] | None]:
    """Provide ordered fits once the detector pixels and any seed predictions are ready."""
    if workers == 1 and canceled is None:
        yield (fit_grain(int(row[0]), row[3:15], context) for row in table)
        return
    state: FitGrainsContext | Array[c_ubyte] = context
    if mp_context.get_start_method() == 'fork':
        for series in context.image_series.values():
            adapter = getattr(series, '_adapter', None)
            if getattr(adapter, '_budget', 0) is None:
                series[0]  # Share eager frames through copy-on-write.
    elif workers > 1:
        state = _spawn_state(context, mp_context)

    study = _serialize_context(context) if (
        session is not None and len(table) == 1 and mp_context.get_start_method() == 'spawn'
        and all(type(omega._adapter) is SpotImageSeries for omega in context.image_series.values())
    ) else None
    shared = session if study is not None else None
    if session is not None and shared is None:
        session.stop_worker()
    logger.info('Fit workers: %d (%s)', workers, mp_context.get_start_method())
    size = 1 if canceled else max(1, min(4, len(table) // (4 * workers)))
    batches = ((i, table[i:i + size]) for i in range(0, len(table), size))
    seeds, count = None, 0
    if preparing is not None:
        # Two angular solutions per signed plane and panel. Oversized plans fall back gracefully.
        planes = sum(ring.shape[1] for ring in context.plane_data.getSymHKLs())
        stride = (1024 + 256 * planes) * max(1, len(context.instrument.detectors))
        count = min(len(table), 64 * 1024**2 // stride)
        if count:
            try:
                seeds = _SeedCache(mp_context, count, stride)
            except (OSError, MemoryError):
                count = 0
    with (nullcontext(shared.worker()) if shared else ProcessPoolExecutor(
        workers, mp_context=mp_context, initializer=_initialize_worker, initargs=(state, seeds),
    )) as pool:
        completed = False
        try:
            paths: dict[str, str] | None = None
            if preparing is not None:
                paths = _first_pass(pool, table, count, workers, preparing, canceled)
                if paths is None:
                    yield None
                    return

            def submit(first: int, batch: np.ndarray) -> Future[list[GrainFitResult]]:
                if study is not None:
                    return pool.submit(_fit_study, batch[0], study, study_log.get())
                if paths is None:
                    return pool.submit(_fit_batch, batch)
                return pool.submit(_fit_batch, batch, paths, first)

            def results() -> Generator[GrainFitResult, None, None]:
                nonlocal completed
                pending: deque[Future[list[GrainFitResult]]] = deque()
                for batch in islice(batches, 2 * workers):
                    if canceled and canceled():
                        return
                    pending.append(submit(*batch))
                while pending:
                    if canceled:
                        if canceled():
                            return
                        if not wait([pending[0]], timeout=0.1).done:
                            continue
                    yield from pending[0].result()
                    pending.popleft()
                    if (next_batch := next(batches, None)) is not None:
                        pending.append(submit(*next_batch))
                completed = True

            with closing(results()) as rows:
                yield rows
        finally:
            if not completed:
                # Signal active fits, then let the executor join before unmapping images.
                # terminate_workers() on 3.14 shuts down with wait=False.
                for process in tuple(pool._processes.values()):
                    process.terminate()
                if shared is not None:
                    shared.stop_worker()


def fit_grains(
    experiment: HedmExperiment,
    grains_table: np.ndarray,
    material: Material | Callable[[], Material] | None = None,
    show_progress: bool = False,
    ids_to_refine: Sequence[int] | None = None,
    write_spots_files: bool = True,
    check_if_canceled_func: Callable[[], bool] | None = None,
    return_pull_spots_data: bool = False,
    *, on_grain_row: Callable[[GrainRow], None] | None = None, session: FitGrainsSession | None = None,
) -> FitResults | tuple[FitResults, dict[int, PullSpotsData]] | None:
    """Fit selected grain IDs, returning tuples in input table order.

    With ``return_pull_spots_data``, also return final spot data keyed by grain
    ID. Cancellation returns None and terminates and joins all workers. A cancel
    callback forces process execution so an in-flight grain can be interrupted.
    A material loader can resolve exclusions while a file-backed detector is reading.
    With on_grain_row, fit workers compute the 21 output columns and the caller
    receives each complete row in input order.
    """
    table = select_grains(grains_table, ids_to_refine)
    if not len(table):
        if callable(material):
            material()
        for name in ('Detector images', 'Predict reflections', 'Fit grains'):
            skip_stage(name, 'No grains selected')
        return ([], {}) if return_pull_spots_data else []
    started = perf_counter()
    workers = min(experiment.max_workers, len(table))
    if sys.platform == 'win32':
        workers = min(workers, 61)  # ProcessPoolExecutor's Windows wait-handle limit.
    with ExitStack() as failed_study, ExitStack() as images_scope, ExitStack() as background:
        if session is not None:
            # Early cancellation can occur before reaching the worker pool.
            failed_study.push(session)
        # Keep detector progress (including metadata opens) in its own context
        # when the scan continues on the reader thread. Join it before releasing images.
        detector, detector_stage = copy_context(), ExitStack()
        background.push(lambda *exc: detector.run(detector_stage.__exit__, *exc))
        detector.run(detector_stage.enter_context, stage('Detector images'))
        sources = detector.run(_fit_views, experiment, workers)
        # A fork from the TUI can inherit a native lock owned by another thread.
        lazy = file_backed_images(sources, lazy_only=True)
        spawn = lazy or (current_thread() is not main_thread() and file_backed_images(sources))
        mp_context = mp.get_context('spawn') if spawn else constants.mp_context

        def load_images(canceled: Callable[[], bool] | None,
                        on_build: Callable[[], None] | None = None) -> dict[str, OmegaImageSeries] | None:
            with detector_stage:
                return images_scope.enter_context(foreground_cache(
                    sources, experiment.fit_grains.require_threshold(), len(table) >= 16,
                    canceled, on_build=on_build, studies=session.frames if session else None,
                ))

        preparing = None
        if (lazy and workers > 1 and len(table) >= 16
                and getattr(experiment.instrument.pull_spots, '__func__', None) is _standard_pull_spots
                and getattr(experiment.instrument.simulate_rotation_series, '__func__', None)
                    is HEDMInstrument.simulate_rotation_series
                and FitGrainsContext.extract is _standard_extract):
            started_reading, stop = Event(), Event()
            reader = background.enter_context(ThreadPoolExecutor(1))
            background.callback(stop.set)
            preparing = reader.submit(detector.run, load_images, stop.is_set, started_reading.set)
            preparing.add_done_callback(lambda _: started_reading.set())

        # Only overlap material preparation with a reader that is actually running.
        if preparing is not None:
            material = material() if callable(material) else material or experiment.get_active_material()
            while not started_reading.wait(0.1 if check_if_canceled_func else None):
                if check_if_canceled_func and check_if_canceled_func():
                    return None
        if preparing is None or preparing.done():
            skip_stage('Predict reflections', 'First-pass reflections will be computed during fitting')
            images = preparing.result() if preparing else detector.run(load_images, check_if_canceled_func)
            if images is None or (check_if_canceled_func and check_if_canceled_func()):
                logger.info('Fit grains canceled.')
                return None
            sources = images
            preparing = None
        context = prepare_fit_grains(
            experiment, material() if callable(material) else material, workers=workers, image_series=sources,
            write_spots_files=write_spots_files, return_pull_spots_data=return_pull_spots_data,
            prepare_output_row=on_grain_row is not None,
        )
        rows = background.enter_context(
            _fit_rows(table, context, workers, check_if_canceled_func, mp_context, preparing, session)
        )
        if rows is None:
            return None
        with (
            stage('Fit grains'),
            progress_bar(total=len(table), unit='grain', disable=not show_progress) as bar,
        ):
            activity(f'Workers: {workers} · Tolerance passes: {len(context.settings.tolerance.iterations())}')
            fits, spots = [], {}
            for result in rows:
                fits.append(result.as_tuple())
                if on_grain_row is not None:
                    assert result.output_row is not None
                    on_grain_row(result.output_row)
                if result.spots is not None:
                    spots[result.grain_id] = result.spots
                report_fit(result.grain_id, result.completeness, result.chisq)
                bar.update()
            if len(fits) < len(table):
                logger.info('Fit grains canceled.')
                return None
        failed_study.pop_all()
    logger.info('fitting took %f seconds', perf_counter() - started)
    return (fits, spots) if return_pull_spots_data else fits
