"""Bounded rolling grain refinement over a directly connected EIGER acquisition."""

from __future__ import annotations

import argparse
import cProfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from copy import copy
from contextlib import ExitStack
from functools import cached_property, partial
import multiprocessing as mp
import logging
import warnings
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from threading import Event
from time import monotonic
from typing import overload

import numpy as np
from pydantic import BaseModel, Field, PositiveInt
from scipy.sparse import csr_array

from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import GrainDataWriter
from hexrd.hedm._fit_images import SpotImageSeries, sample_pixels
from hexrd.hedm._progress import (
    Dashboard,
    activity,
    check_cancelled,
    diagnostic,
    progress_bar,
    report_fit,
    stage,
)
from hexrd.hedm.cli import analysis_log
from hexrd.hedm.eiger_stream import Acquisition, Frame, frames
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.fitgrains import (
    FitGrainsContext,
    NoPredictedReflections,
    fit_grain,
    load_fit_material,
    prepare_fit_grains,
    select_grains,
)
from hexrd.hedm.grain_data import GrainData, GrainFit, grains_from_orientations

logger = logging.getLogger(__name__)


class RealtimeOptions(BaseModel):
    endpoint: str = Field(min_length=1)
    window: int = Field(ge=2)
    stride: PositiveInt
    channel: str | None = None


class RingIntensities:
    """Integrate calibrated detector pixels for each active HKL, including overlaps."""

    def __init__(self, experiment: HedmExperiment, panel: str) -> None:
        from hexrd.hedm.find_orientations import (
            _cached_panel_bin_data,
            _eta_bin_edges,
            _map_rings,
        )

        plane = experiment.get_active_material().plane_data
        rings, ranges = _map_rings(experiment, plane)
        self.hkls = plane.unexcluded_hkls[rings]
        settings = experiment.find_orientations.orientation_maps
        self.threshold = float(settings.threshold or 0.0)
        edges = _eta_bin_edges(settings.eta_step)
        _, self.masks, _ = _cached_panel_bin_data(experiment, panel, ranges, edges)

    def __call__(self, ids: np.ndarray, values: np.ndarray) -> np.ndarray:
        keep = values >= self.threshold
        membership, values = self.masks[:, ids[keep]], values[keep]
        return np.array(
            [
                values[(membership[i // 63] & (1 << (i % 63))) != 0].sum()
                for i in range(len(self.hkls))
            ]
        )


class WindowImages(SpotImageSeries):
    """Immutable snapshot sharing the same peak kernel as the batch fitter."""

    def __init__(self, directory: Path, shape: tuple[int, int]) -> None:
        self._shape = shape
        self.directory = directory
        self._omega = np.load(directory / 'omega.npy')

    @cached_property
    def arrays(self) -> tuple[np.memmap, ...]:
        return tuple(
            np.load(self.directory / f'{key}.npy', mmap_mode='r')
            for key in ('values', 'columns', 'pointers', 'offsets')
        )

    @classmethod
    def snapshot(
        cls, directory: Path, records: tuple[Frame, ...], shape: tuple[int, int]
    ) -> WindowImages:
        if records[0].omega[1] < records[0].omega[0]:
            records = records[::-1]
        offsets = np.r_[0, np.cumsum([len(r.values) for r in records])]
        np.save(directory / 'offsets.npy', offsets)
        np.save(directory / 'omega.npy', np.array([sorted(r.omega) for r in records]))
        for key, dtype in [('values', np.float64), ('columns', np.int32)]:
            array = np.lib.format.open_memmap(
                directory / f'{key}.npy',
                mode='w+',
                dtype=dtype,
                shape=(int(offsets[-1]),),
            )
            for r, lo, hi in zip(records, offsets, offsets[1:]):
                array[lo:hi] = getattr(r, key)
            del array
        np.save(directory / 'pointers.npy', np.stack([r.pointers for r in records]))
        return cls(directory, shape)

    def __reduce__(self) -> tuple:
        return type(self), (self.directory, self.shape)

    def close(self) -> None:
        executor = self.__dict__.pop('executor', None)
        if executor is not None:
            executor.shutdown()
        for array in self.__dict__.pop('arrays', ()):
            array._mmap.close()

    def __iter__(self) -> Iterator[csr_array]:
        return (self[i] for i in range(len(self)))

    def __len__(self) -> int:
        return len(self._omega)

    @property
    def metadata(self) -> dict:
        return {'omega': self._omega}

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(float)

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @overload
    def __getitem__(self, key: int) -> csr_array: ...
    @overload
    def __getitem__(self, key: slice) -> list[csr_array]: ...
    @overload
    def __getitem__(self, key: tuple) -> np.ndarray: ...

    def __getitem__(
        self, key: int | slice | tuple
    ) -> np.ndarray | csr_array | list[csr_array]:
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        i = key[0] if isinstance(key, tuple) else key
        values, columns, pointers, offsets = self.arrays
        i = range(len(self))[i]
        lo, hi = offsets[i : i + 2]
        frame = csr_array(
            (values[lo:hi], columns[lo:hi], pointers[i]), shape=self.shape
        )
        return sample_pixels(frame, key[1:]) if isinstance(key, tuple) else frame


def _window_grain(context: FitGrainsContext, row: np.ndarray) -> GrainFit:
    grain = int(row[0])
    try:
        return fit_grain(grain, row[3:15], context).as_tuple()
    except NoPredictedReflections:
        return grain, 0.0, np.inf, row[3:15]


_worker: FitGrainsContext | None = None


def _initialize(context: FitGrainsContext) -> None:
    global _worker
    _worker = context
    # Window edges and insufficient coverage are expected during partial rotations.
    warnings.filterwarnings(
        'ignore', message='Not enough valid reflections', category=RuntimeWarning
    )
    logging.getLogger().addFilter(
        lambda record: record.msg != 'window for %s falls outside omega range'
    )


def _worker_fit(row: np.ndarray) -> GrainFit:
    assert _worker is not None
    return _window_grain(_worker, row)


def _index_window(
    experiment: HedmExperiment,
    omega_series: dict[str, OmegaImageSeries],
    ids: list[int] | None,
    output: Path,
) -> np.ndarray:
    """Index the fresh window with the configured crystal symmetry and search."""
    from hexrd.hedm.find_orientations import (
        _filter_maps,
        build_eta_omega_maps,
        find_orientations,
    )

    local = copy(experiment)
    local._set_image_series(omega_series)
    local.analysis_dir = str(output)
    index_material = local.get_active_material()
    maps = build_eta_omega_maps(local, index_material.plane_data)
    filters = local.find_orientations.orientation_maps
    _filter_maps(maps, filters.filter_maps, filters.filter_fwhm)
    index = find_orientations(local, index_material, maps=maps)
    return select_grains(grains_from_orientations(index.grain_orientations), ids)


def _refine_window(
    context: FitGrainsContext,
    table: np.ndarray,
    workers: int,
    stopped: Event,
    path: Path,
) -> GrainData:
    rows = np.empty((len(table), 21))
    partial_path = path.with_suffix('.partial.out')
    with ExitStack() as stack, progress_bar(
        total=len(table), unit='grain', disable=True
    ) as bar:
        stream = stack.enter_context(partial_path.open('x', buffering=1))
        writer = GrainDataWriter(stream)
        workers = min(workers, len(table))
        results: Iterator[GrainFit]
        if workers > 1:
            # Spawn isolates solver workers from the live ZeroMQ socket and decoder threads.
            pool = stack.enter_context(
                mp.get_context('spawn').Pool(workers, _initialize, (context,))
            )
            results = pool.imap(_worker_fit, table, chunksize=4)
        else:
            results = map(partial(_window_grain, context), table)
        for i, result in enumerate(results):
            check_cancelled()
            if stopped.is_set():
                raise KeyboardInterrupt
            row = writer.grain_row(*result)
            writer.dump_row(row)
            rows[i] = row
            if i == 0:
                logger.info('First grain published to %s', partial_path.name)
            report_fit(*result[:3])
            bar.update()
    partial_path.replace(path)
    return GrainData.from_array(rows)


def run_realtime(args: argparse.Namespace, dashboard: Dashboard | None) -> None:
    with stage('Configuration'):
        options = RealtimeOptions(
            endpoint=args.realtime,
            window=args.window,
            stride=args.stride,
            channel=args.channel,
        )
        experiment = HedmExperiment(
            args.yml, working_dir=os.getcwd(), load_images=False
        )
        if len(experiment.instrument.detectors) != 1 or experiment.studies:
            raise ValueError(
                'A detector stream requires a single study and one calibrated detector'
            )
        panel, detector = next(iter(experiment.instrument.detectors.items()))
        material = load_fit_material(experiment)
        ids = None if args.grains is None else list(map(int, args.grains.split(',')))
        estimate = experiment.fit_grains.estimate
        accepted = Path(experiment.accepted_orientations_file)
        initial = None
        if estimate and not args.clean:
            initial = np.loadtxt(estimate, ndmin=2)
        elif accepted.is_file():
            initial = grains_from_orientations(np.loadtxt(accepted, ndmin=2).T)
        # Zero-valued detector pixels are implicit in the sparse image, including
        # when the configured fitter uses a negative detection threshold.
        threshold = max(0.0, experiment.fit_grains.require_threshold())
        projection = RingIntensities(experiment, panel)
        if initial is None:
            # A fresh window-local indexing pass also needs all map contributors.
            threshold = min(
                threshold, max(0.0, np.nextafter(projection.threshold, -np.inf))
            )
        else:
            initial = select_grains(initial, ids)

    ring: deque[Frame] = deque(maxlen=options.window)
    stopped = Event()
    series = total = published = 0
    output = Path(experiment.analysis_dir) / 'realtime'

    def header(acquisition: Acquisition) -> None:
        nonlocal series, total, output
        series, total = acquisition.series_id, acquisition.number_of_images
        if min(options.window, total) * abs(acquisition.omega.increment) > 360.0 + 1e-6:
            raise ValueError(
                'Choose a grain-fit window spanning at most one full rotation'
            )
        output = output / f'series-{series}'
        if output.exists() and (args.force or args.clean):
            output = Path(mkdtemp(prefix=f'series-{series}-', dir=output.parent))
        else:
            output.mkdir(parents=True, exist_ok=False)
        resources.enter_context(analysis_log(output / 'realtime.log'))
        logger.info(
            'Receiving series %d, %d frames at %s', series, total, options.endpoint
        )

    def fit(snapshot: tuple[Frame, ...]) -> None:
        nonlocal published
        first, last = snapshot[0].number, snapshot[-1].number
        with stage('Rolling fit'), ExitStack() as stack:
            if args.profile:
                profiler = cProfile.Profile()
                stack.callback(
                    profiler.dump_stats, output / f'fit-{first:06d}-{last:06d}.prof'
                )
                stack.enter_context(profiler)
            directory = Path(
                stack.enter_context(TemporaryDirectory(prefix='hexrd-window-'))
            )
            images = WindowImages.snapshot(directory, snapshot, detector.shape)
            stack.callback(images.close)
            omega_series = {panel: OmegaImageSeries(images)}
            table = initial
            if table is None:
                table = _index_window(experiment, omega_series, ids, output)
            context = prepare_fit_grains(
                experiment,
                material,
                write_spots_files=False,
                image_series=omega_series,
            )
            if dashboard:
                with dashboard.lock:
                    dashboard.recent.clear()
                    dashboard.fit_window = f'{first}–{last}'
            activity(
                f'Frames {first}–{last} · {snapshot[0].omega[0]:g}° to {snapshot[-1].omega[1]:g}°'
            )
            path = output / f'grains-{first:06d}-{last:06d}.npz'
            grains = _refine_window(
                context,
                table,
                experiment.max_workers,
                stopped,
                path.with_suffix('.out'),
            )
            with NamedTemporaryFile(dir=output, suffix='.npz', delete=False) as tmp:
                temporary = Path(tmp.name)
            try:
                grains.save(temporary)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            published += 1
            message = f'frames {first}–{last} · {len(table)} grains · {monotonic()-snapshot[-1].received:.2f} s after arrival'
            diagnostic('Latest fit', message)
            if dashboard:
                with dashboard.lock:
                    dashboard.analysis = message
            diagnostic(
                'Mean completeness',
                f'{np.mean(grains.completeness):.1%}' if len(table) else '—',
            )

    with ExitStack() as resources, ThreadPoolExecutor(1) as fitter:
        if dashboard:
            with dashboard.lock:
                dashboard.analysis = 'Awaiting first fit'
        job: Future | None = None
        last_submitted = -1
        try:
            hkls = tuple(map(tuple, projection.hkls.tolist()))
            with stage('Acquisition'):
                activity(f'Waiting for the detector at {options.endpoint}')
                intensities = np.zeros(len(projection.hkls))
                sum_delay = max_delay = 0.0
                for frame in frames(
                    options.endpoint,
                    detector.shape,
                    threshold,
                    header,
                    project=projection,
                    channel=options.channel,
                ):
                    if not ring:
                        started = frame.received
                    if len(ring) == options.window:
                        intensities -= ring[0].intensities
                    ring.append(frame)
                    intensities += frame.intensities
                    delay = monotonic() - frame.received
                    sum_delay += delay
                    max_delay = max(max_delay, delay)
                    if dashboard:
                        with dashboard.lock:
                            item = dashboard.stages['Acquisition']
                            item.started = started
                            item.count, item.total, item.unit = (
                                frame.number + 1,
                                total,
                                'frame',
                            )
                            item.detail = (
                                f'Series {series} · window {ring[0].number}–{frame.number}\n'
                                f'{len(frame.values):,} foreground pixels · {1000*delay:.0f} ms since arrival'
                            )
                            dashboard.ring_intensities = tuple(
                                zip(hkls, intensities.tolist())
                            )
                    if job is not None and job.done():
                        job.result()
                        job = None
                    if (
                        job is None
                        and len(ring) == options.window
                        and (
                            last_submitted < 0
                            or frame.number >= last_submitted + options.stride
                        )
                    ):
                        job = fitter.submit(copy_context().run, fit, tuple(ring))
                        last_submitted = frame.number
                elapsed = monotonic() - started
                diagnostic(
                    'Acquisition',
                    f'{total} frames in {elapsed:.3f} s ({(total-1)/elapsed:.2f} Hz)',
                )
                diagnostic(
                    'Frame arrival to analysis',
                    f'{1000*sum_delay/total:.1f} ms mean · {1000*max_delay:.1f} ms maximum',
                )
                np.savez(
                    output / 'last-ring-window.npz',
                    hkls=projection.hkls,
                    intensity=intensities,
                    frames=[ring[0].number, ring[-1].number],
                    omega=[ring[0].omega[0], ring[-1].omega[1]],
                )
            if job:
                job.result()
            if ring and ring[-1].number != last_submitted:
                fit(tuple(ring))
            logger.info('Published %d windows to %s', published, output)
        finally:
            stopped.set()
