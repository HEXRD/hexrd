"""Bounded rolling grain refinement over a directly connected EIGER acquisition."""

from __future__ import annotations

import argparse
import cProfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from copy import copy
from contextlib import ExitStack, closing
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
from time import monotonic

import numpy as np
from pydantic import BaseModel, Field, PositiveInt
from scipy.sparse import csr_array

from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import GrainDataWriter
from hexrd.hedm._fit_images import SparseImageSeries, SpotImageSeries, store_frames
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
    fit_rows,
    load_fit_material,
    prepare_fit_grains,
    select_grains,
)
from hexrd.hedm.grain_data import GrainData, grains_from_orientations, load_grain_seeds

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


class WindowImages(SparseImageSeries, SpotImageSeries):
    """Immutable snapshot sharing the same peak kernel as the batch fitter."""

    dtype = np.dtype(float)

    def __init__(self, directory: Path, shape: tuple[int, int]) -> None:
        self._shape = shape
        self.path = str(directory)
        self.offsets = np.load(directory / 'offsets.npy')
        self._omega = np.load(directory / 'omega.npy')

    @classmethod
    def snapshot(
        cls, directory: Path, records: tuple[Frame, ...], shape: tuple[int, int]
    ) -> WindowImages:
        if records[0].omega[1] < records[0].omega[0]:
            records = records[::-1]
        offsets = store_frames(directory, ((r.values, r.columns, r.pointers) for r in records))
        np.save(directory / 'offsets.npy', offsets)
        np.save(directory / 'omega.npy', [sorted(r.omega) for r in records])
        return cls(directory, shape)

    def __reduce__(self) -> tuple:
        return type(self), (Path(self.path), self.shape)

    def __len__(self) -> int:
        return len(self._omega)

    @property
    def metadata(self) -> dict:
        return {'omega': self._omega}

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    def _frame(self, index: int) -> csr_array:
        values, columns, pointers, offsets = self.arrays
        i = range(len(self))[index]
        lo, hi = offsets[i : i + 2]
        return csr_array(
            (values[lo:hi], columns[lo:hi], pointers[i]), shape=self.shape
        )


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
    with (partial_path.open('x', buffering=1) as stream,
          closing(fit_rows(table, context, workers, rolling=True)) as results,
          progress_bar(total=len(table), unit='grain', disable=True) as bar):
        writer = GrainDataWriter(stream)
        for i, result in enumerate(results):
            check_cancelled()
            if stopped.is_set():
                raise KeyboardInterrupt
            row = writer.grain_row(*result.as_tuple())
            writer.dump_row(row)
            rows[i] = row
            if i == 0:
                logger.info('First grain published to %s', partial_path.name)
            report_fit(result.grain_id, result.completeness, result.chisq)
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
        initial, orientations = load_grain_seeds(experiment, args.clean)
        if initial is None and orientations is not None:
            initial = grains_from_orientations(orientations)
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
            temporary = path.with_suffix('.partial.npz')
            try:
                grains.save(temporary)
                temporary.replace(path)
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
