"""Build, filter and persist diffraction intensities on eta/omega grids."""
from __future__ import annotations
import os
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import constants as const, distortion as distortion_pkg, rotations
from hexrd.core.experiment import Detector, ImageSeries, RoiImageSeries, _csr_chunks as _pixel_chunks
from hexrd.core.extensions import transforms_c_api, transforms as native
from hexrd.core.material.material_data import PlaneData, load_plane_data_cached
from hexrd.core.utils.concurrent import map_buffered
from hexrd.core.utils.npz import fingerprint, load_array_cache, save_array_cache
from hexrd.hedm._images import _file_identity
from hexrd.hedm.experiment import HedmExperiment, _AdapterImageSeries
from hexrd.hedm._progress import activity, check_cancelled, diagnostic, operation, progress_bar, report_hkls, stage
from hexrd.hedm._results import ResultStream, staged_results
from hexrd.hedm.settings import MaskedEtaBins

if TYPE_CHECKING:
    from hexrd.core.instrument.detector import Detector as InstrumentPanel

Image = ImageSeries | RoiImageSeries


@dataclass(config={'arbitrary_types_allowed': True})
class EtaOmegaMaps:
    """Diffraction intensity binned over (omega, eta) for each active ring."""
    ring_maps: np.ndarray | Callable[[], np.ndarray]  # lazy or (ring, omega, eta) float64
    eta_edges: np.ndarray         # (n_eta + 1,)
    omega_edges: np.ndarray       # (n_omega + 1,)
    omegas: np.ndarray            # (n_omega,) bin centers
    omega_period: np.ndarray      # (2,) [start, start + 2*pi]
    two_theta_ranges: np.ndarray  # (n_rings, 2)
    ring_ids: np.ndarray          # (n_rings,) index among the non-excluded hkls
    eta_step: float               # radians
    plane_data: PlaneData | None = None  # crystallography stored with legacy maps
    masked_eta_bins: MaskedEtaBins | None = None  # untagged archives retain their own coverage


@dataclass(config={'arbitrary_types_allowed': True})
class _LazyEtaOmegaMaps(EtaOmegaMaps):
    _content_key: str | None = None

    def __post_init__(self) -> None:
        self._ring_maps = self.__dict__.pop('ring_maps')

    @property  # type: ignore[misc]  # Dataclass field backed by a lazy loader.
    def ring_maps(self) -> np.ndarray:
        if callable(self._ring_maps):
            self._ring_maps = self._ring_maps()
        return self._ring_maps

    @ring_maps.setter
    def ring_maps(self, value: np.ndarray | Callable[[], np.ndarray]) -> None:
        self._ring_maps = value


def _cache_dir(experiment: HedmExperiment) -> str:
    """Keep derived caches outside the legacy analysis output tree."""
    from appdirs import user_cache_dir

    root = user_cache_dir('hexrd')
    key = fingerprint(dict(analysis_dir=os.path.abspath(experiment.analysis_dir)))
    return os.path.join(root, 'find-orientations', key)


def _intensities(maps: EtaOmegaMaps) -> np.ndarray:
    values = maps.ring_maps
    if callable(values):
        values = maps.ring_maps = values()
    return values


def _map_key(maps: EtaOmegaMaps) -> str | None:
    if isinstance(maps, _LazyEtaOmegaMaps) and callable(maps._ring_maps):
        return maps._content_key
    return fingerprint({}, arrays=(_intensities(maps),))


def _validate_planar_detectors(experiment: HedmExperiment) -> None:
    for name, panel in experiment._instrument_config['detectors'].items():
        kind = panel.get('detector_type', 'planar')
        if kind.lower() != 'planar':
            raise NotImplementedError(
                f'find-orientations supports planar detectors only; {name!r} is {kind!r}')


def _map_input_key(experiment: HedmExperiment, planes: PlaneData) -> str | None:
    """Identify self-contained acquisition files and the inputs used to bin them."""
    sources = []
    for series in experiment.image_series_list:
        parent = series._parent if isinstance(series, RoiImageSeries) else series
        if isinstance(parent, _AdapterImageSeries):
            from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
            adapter = getattr(parent._series, '_adapter', None)
            if (not isinstance(adapter, FrameCacheImageSeriesAdapter) or adapter._style not in ('npz', 'fch5')
                    or not isinstance(adapter._fname, (str, os.PathLike))):
                return None
            path = Path(adapter._fname)
            if adapter._style == 'fch5':
                import h5py
                with h5py.File(path, 'r') as f:
                    if any(not isinstance(f.get(name, getlink=True), h5py.HardLink)
                           or f[name].is_virtual or f[name].external for name in ('data', 'indices', 'frame_ids')):
                        return None
        else:
            path = Path(parent._filename)
        sources.append((series.panel, str(path.resolve()), _file_identity(path.stat()),
                        getattr(series, '_roi', None)))
    settings = experiment.find_orientations.orientation_maps
    return fingerprint(dict(sources=sources, geometry={n: asdict(p) for n, p in experiment.detectors.items()},
                            threshold=settings.threshold, hkls=settings.active_hkls, step=settings.eta_step,
                            masked=settings.masked_eta_bins, width=experiment.active_material.two_theta_width,
                            wavelength=planes.wavelength, laue=planes.laue_group, strain=planes.strain_magnitude),
                       arrays=(experiment.beam.vector, experiment.eta_vector, experiment.oscillation_stage.translation,
                               planes.B, planes.hkls, planes.exclusions, planes.two_thetas, planes.lattice_parameters,
                               planes.master_hkl_ids, *planes.symm_hkls,
                               *(s.omega for s in experiment.image_series_list)),
                       files=(__file__, native.__file__, transforms_c_api.__file__))


@stage('Eta/omega maps')
def load_or_build_eta_omega_maps(experiment: HedmExperiment, plane_data: PlaneData,
                                 clean: bool = False, *,
                                 _defer_save: Callable[[Callable[[], None]], None] | None = None) -> EtaOmegaMaps:
    """Load or build raw eta-omega maps, then apply the configured analysis filters.

    Saved maps retain their crystallography for fiber generation and scoring.
    ``clean`` forces rebuilding and saving the unfiltered maps.
    """
    om = experiment.find_orientations.orientation_maps
    path = experiment.eta_ome_maps_file
    source_cache = os.path.join(_cache_dir(experiment), 'map-source.npz')
    verify_inputs = om.file is None and bool(experiment.image_series_list)
    if verify_inputs:
        activity('Checking detector sources for the map cache')
    input_key = _map_input_key(experiment, plane_data) if verify_inputs else None
    if verify_inputs and not clean and os.path.exists(path):
        previous = load_array_cache(source_cache, fingerprint({}, files=(path,)))
        clean = input_key is None or previous is None or previous.get('inputs') != input_key
    if clean or not os.path.exists(path):
        activity('Preparing detector geometry and eta/omega grids')
        maps = build_eta_omega_maps(experiment, plane_data)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        activity('Saving eta/omega maps')
        def save() -> None:
            _save_eta_omega_maps(maps, path, plane_data, np.radians(360 / (len(maps.eta_edges) - 1)))
            save_array_cache(source_cache, fingerprint({}, files=(path,)), content_key=_map_key(maps),
                             inputs=input_key or '')

        # A clean run consumes these maps read-only. Filtering below can change them in place.
        if clean and _defer_save is not None and not om.filter_maps:
            _defer_save(save)
        else:
            save()
    else:
        activity('Loading saved maps')
        maps = _load_eta_omega_maps(path, plane_data,
                                    experiment.active_material.two_theta_width, source_cache)
        map_plane = maps.plane_data or plane_data
        # A named archive supplies its own coverage.
        changed_coverage = (om.file is None
                            and (maps.masked_eta_bins or 'exclude') != om.masked_eta_bins)
        invalid = np.any((maps.ring_ids < 0) | (maps.ring_ids >= len(map_plane.unexcluded_hkls)))
        if invalid and om.file is not None:
            raise ValueError('The configured map archive contains ring IDs outside its crystal phase')
        if changed_coverage or invalid:
            return load_or_build_eta_omega_maps(
                experiment, plane_data if changed_coverage else map_plane, clean=True)
        else:
            report_hkls('Map', map_plane.unexcluded_hkls[maps.ring_ids])
    _filter_maps(maps, om.filter_maps, om.filter_fwhm)
    return maps


def _resolve_active_rings(active_hkls: Optional[np.ndarray],
                          plane_data: PlaneData) -> np.ndarray:
    """Resolve master HKL IDs or (n, 3) triples to non-excluded ring indices.

    None selects all rings. Unknown, excluded, and repeated HKLs raise ValueError.
    """
    if active_hkls is None:
        return np.arange(len(plane_data.unexcluded_hkls))

    if active_hkls.ndim == 1:
        requested, available = active_hkls.tolist(), plane_data.master_hkl_ids.tolist()
        label = 'hkl IDs'
    else:
        requested = list(map(tuple, active_hkls.tolist()))
        available = list(map(tuple, plane_data.unexcluded_hkls.tolist()))
        label = 'hkls'
    by_hkl = {hkl: i for i, hkl in enumerate(available)}
    missing = [hkl for hkl in requested if hkl not in by_hkl]
    if missing:
        raise ValueError(f'active {label} {missing} are not non-excluded hkls of the material')
    rings = np.array([by_hkl[hkl] for hkl in requested], dtype=int)
    if len(np.unique(rings)) != len(rings):
        raise ValueError('duplicate active_hkls specified')
    return rings


@contextmanager
def _temporary_roi_cache(series: Iterable[Image]) -> Iterator[None]:
    """Release parent frames loaded for map building; preserve preloaded frames."""
    parents = {id(ims._parent): ims._parent for ims in series if isinstance(ims, RoiImageSeries)}
    unloaded = [parent for parent in parents.values() if parent._images is None]
    try:
        yield
    finally:
        for parent in unloaded:
            parent._images = None


def _map_rings(experiment: HedmExperiment, plane_data: PlaneData) -> tuple[np.ndarray, np.ndarray]:
    """Select ring families and their calibrated two-theta intervals in radians."""
    ring_ids = _resolve_active_rings(experiment.find_orientations.orientation_maps.active_hkls, plane_data)
    if not ring_ids.size:
        raise ValueError('No active diffraction rings remain for indexing')
    half = np.radians(experiment.active_material.two_theta_width) / 2
    ring_tths = plane_data.two_thetas[~plane_data.exclusions][ring_ids]
    return ring_ids, np.column_stack([ring_tths - half, ring_tths + half])


def build_eta_omega_maps(experiment: HedmExperiment,
                         plane_data: PlaneData) -> EtaOmegaMaps:
    """Bin streamed detector frames into per-ring eta-omega intensity maps.

    Accumulate in float64 to avoid integer overflow and preserve NaN gaps
    outside detector coverage. Map angles are in radians.
    """
    _validate_planar_detectors(experiment)
    fo = experiment.find_orientations
    diagnostic('Masked eta bins', fo.orientation_maps.masked_eta_bins)

    ring_ids, two_theta_ranges = _map_rings(experiment, plane_data)
    report_hkls('Map', plane_data.unexcluded_hkls[ring_ids])

    eta_edges = _eta_bin_edges(fo.orientation_maps.eta_step)
    n_eta = len(eta_edges) - 1
    eta_step = np.radians(360 / n_eta)
    active = [experiment._detector_view(ims) for ims in experiment.image_series_list]
    if not active:
        raise ValueError('At least one detector image series is required to build orientation maps')
    row_of_frame, omegas, omega_edges, period = _omega_grid(*active)
    panel_rows = dict(zip(map(id, active), np.split(row_of_frame, np.cumsum(list(map(len, active)))[:-1])))
    ring_maps = np.empty((len(two_theta_ranges), len(omegas), n_eta))
    for intensity in ring_maps:
        for start in range(0, len(omegas), 256):
            check_cancelled()
            intensity[start:start + 256].fill(np.nan)
    panel_order = {name: i for i, name in enumerate(experiment.detectors)}
    active.sort(key=lambda ims: panel_order[ims.panel])

    with (_temporary_roi_cache(active),
          progress_bar(total=sum(map(len, active)), desc='Building eta/omega maps',
                       unit='frames', disable=None) as progress):
        for ims, (eta_bin, ring_masks, coverage, histograms) in _iter_panel_bins(
                experiment, active, two_theta_ranges, eta_edges):
            processed = 0
            dtype = ims.dtype
            # Preserve NaN gaps; covered bins sum intensities across panels.
            rows = panel_rows[id(ims)]
            if histograms is None:
                activity(f'{ims.panel} · Initializing ring coverage')
                for ring, covered_eta in enumerate(coverage):
                    bins = np.flatnonzero(covered_eta)
                    for start in range(0, len(rows), 256):
                        check_cancelled()
                        covered = np.ix_(rows[start:start + 256], bins)
                        previous = ring_maps[ring][covered]
                        ring_maps[ring][covered] = np.where(np.isnan(previous), 0., previous)

            # Pack each frame chunk once, even for materials with over 63 rings.
            threshold = float(fo.orientation_maps.threshold or 0.)
            if dtype.kind == 'f':
                threshold = dtype.type(threshold).item()
            if not np.any(coverage):
                progress.update(len(ims))
                continue
            blocks = ([(63 * block, mask) for block, mask in enumerate(ring_masks)
                       if np.any(coverage[63 * block:63 * (block + 1)])]
                      if histograms is None else ())
            workers = max(1, min(experiment.max_workers, len(rows)))
            if len(np.unique(rows)) != len(rows):
                workers = 1
            chunk_size = 1 if workers > 1 else (262144 if not progress.disable else 8_000_000)
            activity(f'{ims.panel} · Reading and binning detector frames')
            if isinstance(ims, _AdapterImageSeries):
                from hexrd.hedm._fit_images import indexed_frames
                chunks = indexed_frames(experiment, ims, rows, threshold, chunk_size)
            elif hasattr(ims, 'pixel_chunks'):
                chunks = ims.pixel_chunks(rows, max_pixels=chunk_size, threshold=threshold)
            else:
                chunks = _pixel_chunks(ims.images, rows, max_pixels=chunk_size)

            def bin_chunk(chunk: tuple[np.ndarray, ...]) -> None:
                ids, vals, offsets, chunk_rows = chunk
                if histograms is not None:
                    histograms.accumulate(ids, vals, offsets, chunk_rows, threshold, coverage, ring_maps)
                    progress.update(len(chunk_rows))
                    return
                for start in range(0, len(ids), 262144):
                    stop = start + 262144
                    block_offsets = np.clip(offsets - start, 0, min(stop, len(ids)) - start)
                    for first, ring_mask in blocks:
                        check_cancelled()
                        _bin_pixels(block_offsets, ids[start:stop], vals[start:stop], chunk_rows,
                                    ring_mask, eta_bin, threshold, ring_maps[first:first + 63])
                progress.update(len(chunk_rows))

            # Exclusive omega rows preserve addition order without per-worker maps.
            with (ThreadPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
                pending: dict[Future, int] = {}
                queued_pixels = 0
                for chunk in chunks:
                    check_cancelled()
                    if pool is None:
                        bin_chunk(chunk)
                    else:
                        while pending and (len(pending) >= workers or
                                           queued_pixels + len(chunk[0]) > 64 * 1024**2):
                            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                            for future in completed:
                                future.result()
                                queued_pixels -= pending.pop(future)
                        pending[pool.submit(copy_context().run, bin_chunk, chunk)] = len(chunk[0])
                        queued_pixels += len(chunk[0])
                    processed += len(chunk[3])
                for future in pending:
                    future.result()

            progress.update(len(ims) - processed)

    eta_centers = eta_edges[:2] + 0.5 * eta_step
    eta_step = float(eta_centers[1] - eta_centers[0])
    return EtaOmegaMaps(ring_maps, eta_edges, omega_edges, omegas, period, two_theta_ranges,
                        ring_ids, eta_step, masked_eta_bins=fo.orientation_maps.masked_eta_bins)


def _direct_sum_safe(series: Image, panel_count: int) -> bool:
    """Whether all integer count sums fit float64's exact integer range."""
    dtype = series.dtype
    return (dtype.kind in 'biu' and
            2**(8*dtype.itemsize) * int(np.prod(series.shape)) * panel_count < 2**53)


def _iter_panel_bins(experiment: HedmExperiment, active: list[Image], two_theta_ranges: np.ndarray,
                     eta_edges: np.ndarray) -> Iterator[tuple[Image, tuple]]:
    panels = (experiment.instrument.detectors
              if any(not _direct_sum_safe(series, len(active)) for series in active) else None)
    count_masked = experiment.find_orientations.orientation_maps.masked_eta_bins == 'zero'

    def load(series: Image) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, _RingHistograms | None]:
        if panels is None:
            return (*_cached_panel_bin_data(
                experiment, series.panel, two_theta_ranges, eta_edges, count_masked), None)
        plan, coverage = _histogram_plan(panels[series.panel], two_theta_ranges, eta_edges, count_masked,
                                         experiment.oscillation_stage.translation)
        return None, None, coverage, plan

    with (ThreadPoolExecutor(1) if experiment.max_workers > 1 else nullcontext()) as pool:
        results = map(load, active) if pool is None else map_buffered(pool, load, active, 2)
        for series in active:
            with operation(f'{series.panel} · Preparing detector angle and ring lookups'):
                bins = next(results)
            yield series, bins


_bin_pixels = native._binPixels


@dataclass(config={'arbitrary_types_allowed': True})
class _RingHistograms:
    """Weighted NumPy histogram blocks and bin lookups for exact half-counts."""
    pixels: int
    blocks: list[list[tuple[np.ndarray, np.ndarray]]]
    lookups: list[np.ndarray]
    masked_only: np.ndarray | None = None

    def accumulate(self, ids: np.ndarray, values: np.ndarray, offsets: np.ndarray,
                   rows: np.ndarray, threshold: float, coverage: np.ndarray,
                   ring_maps: np.ndarray) -> None:
        weights = None
        rings, bins = coverage.shape
        for row, lo, hi in zip(rows, offsets[:-1], offsets[1:]):
            pixels = ids[lo:hi]
            data = np.where(values[lo:hi] < threshold, 0., values[lo:hi])
            # Half-count sums within double precision's exact range are order independent.
            if (self.lookups and np.all(pixels[1:] > pixels[:-1])
                    and np.max(np.abs(data), initial=0.) * len(data) < 2**51
                    and np.all(data * 2 == np.floor(data * 2))):
                width = rings * bins // len(self.lookups)
                counts = np.array([np.bincount(lookup[pixels], weights=data, minlength=width+1)[1:]
                                   for lookup in self.lookups]).reshape(rings, bins)
            else:
                if weights is None:
                    weights = np.zeros(self.pixels)
                weights[pixels] = data
                cumulative = np.zeros((rings, bins + 1))
                if len(pixels):
                    for ring, blocks in enumerate(self.blocks):
                        for ordered, cuts in blocks:
                            check_cancelled()
                            cumulative[ring] += native._histogramPrefix(weights, ordered, cuts)
                counts = np.diff(cumulative, axis=1)
                weights[pixels] = 0.
                if self.masked_only is not None:
                    counts[self.masked_only] = 0.  # A NaN elsewhere in the prefix sum cannot reach these bins.
            valid = coverage & ~np.isnan(counts)
            target = ring_maps[:, row]
            previous = target[valid]
            target[valid] = np.where(np.isnan(previous), 0., previous) + counts[valid]


def _histogram_plan(panel: InstrumentPanel, two_theta_ranges: np.ndarray, eta_edges: np.ndarray,
                    count_masked: bool = False, origin: np.ndarray = const.zeros_3) -> tuple[_RingHistograms, np.ndarray]:
    """Precompute weighted-histogram ordering and share one pixel lookup across disjoint rings."""
    from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array

    tth, eta = (angles.ravel() for angles in panel.pixel_angles(origin=origin))
    buffer = panel_buffer_as_2d_array(panel).ravel()
    rings, bins = len(two_theta_ranges), len(eta_edges) - 1
    coverage = np.zeros((rings, bins), dtype=bool)
    masked_only = np.zeros_like(coverage) if count_masked else None
    ordered_ranges = two_theta_ranges[np.argsort(two_theta_ranges[:, 0])]
    disjoint = np.all(ordered_ranges[:-1, 1] < ordered_ranges[1:, 0])
    nlookups, width = (1, rings*bins) if disjoint else (rings, bins)
    dtype = np.min_scalar_type(width)
    lookups = ([np.zeros(tth.size, dtype=dtype) for _ in range(nlookups)]
               if rings and tth.size >= 65536 and tth.size*nlookups*dtype.itemsize <= 512*1024**2 else [])
    plans = []
    for ring, (lo, hi) in enumerate(two_theta_ranges):
        in_ring = (tth >= lo) & (tth <= hi)
        if masked_only is not None:
            masked_only[ring] = np.histogram(eta[in_ring & ~buffer], bins=eta_edges)[0] > 0
        pixels = np.flatnonzero(in_ring & buffer)
        plan = []
        for first in range(0, len(pixels), 65536):  # NumPy's histogram block size.
            ids = pixels[first:first + 65536]
            ordered = ids[np.argsort(eta[ids])]
            sorted_eta = eta[ordered]
            cuts = np.searchsorted(sorted_eta, eta_edges)
            cuts[-1] = np.searchsorted(sorted_eta, eta_edges[-1], side='right')
            plan.append((ordered, cuts))
            coverage[ring] |= np.diff(cuts) > 0
            if lookups:
                offset = ring * bins if disjoint else 0
                lookups[0 if disjoint else ring][ordered[cuts[0]:cuts[-1]]] = np.repeat(
                    np.arange(offset + 1, offset + bins + 1), np.diff(cuts))
        plans.append(plan)
    if masked_only is not None:
        masked_only &= ~coverage
        coverage |= masked_only
    return _RingHistograms(tth.size, plans, lookups, masked_only), coverage


def _omega_grid(image_series: Image, *others: Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map each acquired frame to its own angular bin on a shared one-turn grid."""
    from hexrd.core.imageseries.omega import OmegaImageSeries

    scans = [OmegaImageSeries(ims).omega for ims in (image_series, *others)]  # type: ignore[arg-type]
    omega_degrees = scans[0]
    lo = float(omega_degrees[0, 0])
    width = float(np.mean(np.diff(omega_degrees.astype(float), axis=1)))
    period_degrees = lo + np.r_[0.0, 360.0]
    rows_by_panel = []
    for angles in scans:
        precision = np.finfo(angles.dtype).eps if angles.dtype.kind == 'f' else 0.
        tol = min(max(OmegaImageSeries.DFLT_TOL, 2 * precision * np.max(abs(angles))), width / 4)
        delta = angles[:, 1] - angles[:, 0]
        if not np.allclose(delta, width, rtol=0, atol=tol):
            raise ValueError('orientation maps require one omega step size for all frames and panels')
        starts = (angles[:, 0] - lo) % 360
        starts[360 - starts <= tol] = 0
        rows = np.rint(starts / width).astype(np.intp)
        if (np.any(abs(starts - rows * width) > tol) or np.max(starts + delta) > 360 + tol
                or len(np.unique(rows)) != len(rows)):
            raise ValueError('omega frames must occupy distinct, aligned bins within one turn per panel')
        rows_by_panel.append(rows)
    count = max(int(r.max()) for r in rows_by_panel) + 1
    if count != len(omega_degrees) or not np.array_equal(rows_by_panel[0], np.arange(count)):
        boundaries = lo + np.arange(count + 1) * width
        omega_degrees = np.column_stack((boundaries[:-1], boundaries[1:]))
    period = np.radians(period_degrees)
    omegas = rotations.mapAngle(np.radians(np.average(omega_degrees, axis=1)), period)
    edges = rotations.mapAngle(np.radians(np.r_[omega_degrees[:, 0], omega_degrees[-1, 1]]), period)
    if abs(edges[0]-edges[-1]) <= const.sqrt_epsf:
        edges[-1] = edges[-2] + np.radians(omega_degrees[0, 1]-omega_degrees[0, 0])
    return np.concatenate(rows_by_panel), omegas, edges, period


def _save_eta_omega_maps(maps: EtaOmegaMaps, path: str,
                         plane_data: PlaneData, eta_step: float) -> None:
    """Write the legacy eta-omega NPZ schema, including crystallographic metadata."""
    from hexrd.core.valunits import valWUnit

    if plane_data.strain_magnitude is None:
        raise TypeError('strain_magnitude is required to write legacy eta/omega maps')
    args = np.array([list(plane_data.lattice_parameters), plane_data.laue_group,
                     valWUnit('wavelength', 'length', plane_data.wavelength, 'angstrom'),
                     float(plane_data.strain_magnitude)], dtype=np.object_)
    with staged_results(path) as (temporary,), ResultStream(temporary) as stream:
        arrays: dict[str, Any] = dict(
            dataStore=_intensities(maps), etas=maps.eta_edges[:-1] + 0.5 * eta_step,
            etaEdges=maps.eta_edges, iHKLList=plane_data.master_hkl_ids[maps.ring_ids],
            omegas=maps.omegas, omeEdges=maps.omega_edges, planeData_args=args,
            planeData_hkls=plane_data.hkls.T, planeData_excl=plane_data.exclusions)
        if maps.masked_eta_bins == 'zero':
            arrays['masked_eta_bins'] = 'zero'
        np.savez_compressed(stream, **arrays)


def _load_eta_omega_maps(path: str, plane_data: PlaneData,
                         two_theta_width: float, source_cache: str | os.PathLike | None = None) -> EtaOmegaMaps:
    """Load current or legacy maps, converting master HKL IDs to ring indices.

    ``two_theta_width`` is the full ring width in degrees for legacy archives.
    """
    from hexrd.core.experiment import _NpzReader

    key = fingerprint({}, files=(path,)) if source_cache else None
    cached = load_array_cache(source_cache, key) if source_cache else None
    lazy = cached is not None and 'content_key' in cached and cached['content_key'].shape == ()
    def load_material() -> SimpleNamespace:
        from hexrd.core.material.crystallography import PlaneData as LegacyPlaneData

        with np.load(path, allow_pickle=True) as archive:
            pd = LegacyPlaneData(archive['planeData_hkls'], *archive['planeData_args'])
            pd.exclusions = archive['planeData_excl']
        return SimpleNamespace(plane_data=PlaneData.from_plane_data(pd))

    def read_maps() -> np.ndarray:
        with _NpzReader(path) as archive:
            return np.asarray(archive['dataStore'], dtype=np.float64) if legacy else archive['ring_maps']

    with _NpzReader(path) as d:
        legacy = 'dataStore' in d
        masked_eta_bins = d['masked_eta_bins'].item() if 'masked_eta_bins' in d else None
        if legacy:  # legacy hexrd archive
            plane_data = (load_plane_data_cached(
                path, os.path.join(os.path.dirname(source_cache), 'map-plane-data.npz'),
                {}, load_material) if source_cache else load_material().plane_data)
            eta_edges, omega_edges = d['etaEdges'], d['omeEdges']
            omegas = d['omegas']
            # the archive's iHKLList holds master hkl IDs; convert to ring indices
            ring_of_hkl = {h: i for i, h in enumerate(plane_data.master_hkl_ids)}
            ring_ids = np.array([ring_of_hkl.get(h, len(plane_data.unexcluded_hkls))
                                 for h in d['iHKLList']], dtype=int)
            if np.any(ring_ids == len(plane_data.unexcluded_hkls)):
                raise ValueError('The map archive contains reflections excluded from its stored crystal phase')
            half = np.radians(two_theta_width) / 2
            tths = plane_data.two_thetas[~plane_data.exclusions][ring_ids]
            two_theta_ranges = np.column_stack([tths - half, tths + half])
            period = omega_edges[0] + np.r_[0.0, 2 * np.pi]
            centers = d['etas']
            eta_step = float(np.diff(centers if len(centers) > 1 else eta_edges)[0])
        else:                 # plain-array archive
            eta_edges, omega_edges = d['eta_edges'], d['omega_edges']
            omegas, period = d['omegas'], d['omega_period']
            two_theta_ranges, ring_ids = d['two_theta_ranges'], d['ring_ids']
            eta_step = float(d['eta_step'])
    maps = _LazyEtaOmegaMaps(read_maps, eta_edges, omega_edges, omegas, period,
                             two_theta_ranges, ring_ids, eta_step,
                             plane_data if legacy else None, masked_eta_bins)
    if lazy and cached is not None:
        maps._content_key = str(cached['content_key'])
    else:
        content_key = fingerprint({}, arrays=(_intensities(maps),))
        if source_cache:
            save_array_cache(source_cache, key, content_key=content_key)
    return maps


def _filter_maps(maps: EtaOmegaMaps, median: bool,
                 log_fwhm: Optional[float]) -> None:
    """Subtract each eta column's median in place, optionally applying LoG.

    ``log_fwhm`` is the LoG width in pixels; filtering requires ``median``.
    """
    if not median:
        return
    from scipy import ndimage

    for ring_map in _intensities(maps):
        ring_map -= np.nanmedian(ring_map, axis=0)
        if log_fwhm is not None:
            missing = np.isnan(ring_map)
            ring_map[missing] = 0
            ring_map[:] = -ndimage.gaussian_laplace(
                ring_map, const.fwhm_to_sigma * log_fwhm)
            ring_map[missing] = np.nan


def _eta_bin_edges(step: float) -> np.ndarray:
    """Return full-circle eta edges in radians for a step given in degrees."""
    if not np.isfinite(step) or not 0 < step <= 360:
        raise ValueError('eta_step must be finite and in (0, 360] degrees')
    n = round(360 / step)
    return rotations.mapAngle(np.radians((360 / n) * np.linspace(0.0, n, num=n + 1)) - np.pi)


def _panel_pixel_angles(detector: Detector, beam_vector: np.ndarray,
                        eta_vector: np.ndarray = const.eta_vec,
                        origin: np.ndarray = const.zeros_3) -> tuple[np.ndarray, np.ndarray]:
    """Return flat two-theta and eta arrays in radians, including distortion."""
    rmat_b = np.eye(3)
    grid_i, grid_j = detector.pixel_coordinates
    xy = np.empty((grid_i.size, 2))
    xy[:, 0] = grid_j.ravel()
    xy[:, 1] = grid_i.ravel()
    distortion = detector.distortion
    if distortion.function_name:
        xy = distortion_pkg.get_mapping(
            distortion.function_name, distortion.parameters).apply(xy)
    ac = np.ascontiguousarray
    (ptth, peta), _ = transforms_c_api.detectorXYToGvec(
        ac(xy),
        ac(detector.transform.rotation_matrix),
        ac(rmat_b),
        ac(detector.transform.translation).ravel(),
        ac(origin), np.zeros(3),
        ac(beam_vector), ac(eta_vector))
    return ptth, peta


def _panel_bin_data(
        detector: Detector, beam_vector: np.ndarray, two_theta_ranges: np.ndarray,
        eta_edges: np.ndarray, count_masked: bool = False, eta_vector: np.ndarray = const.eta_vec,
        origin: np.ndarray = const.zeros_3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-pixel eta bins, packed ring masks, and per-ring eta coverage.

    Ring ranges and eta edges are in radians.
    """

    ptth, peta = _panel_pixel_angles(detector, beam_vector, eta_vector, origin)
    n_eta = len(eta_edges) - 1
    # Histogram bins are left-closed, with the final bin also right-closed.
    eta_bin = np.minimum(
        np.searchsorted(eta_edges, peta, side='right') - 1, n_eta - 1)
    eta_bin[(peta < eta_edges[0]) | (peta > eta_edges[-1]) | np.isnan(peta)] = -1
    masked = ~detector.buffer_mask.ravel() if detector.buffer is not None else None
    if masked is not None and not count_masked:
        eta_bin[masked] = -1
    masks, coverage = native._ringMasks(ptth, eta_bin, two_theta_ranges, n_eta)
    if masked is not None and count_masked:
        masks[:, masked] = 0  # Retain geometric coverage while discarding every masked intensity.
        eta_bin[masked] = -1
    return eta_bin, masks, coverage


def _cached_panel_bin_data(
        experiment: HedmExperiment, panel: str, two_theta_ranges: np.ndarray,
        eta_edges: np.ndarray, count_masked: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse geometry across scans while still rebuilding maps from live pixels."""
    import hashlib
    from hexrd.core.extensions import transforms, inverse_distortion
    from hexrd.core.utils import panel_buffer

    detector = experiment.detectors[panel]
    geometry = (experiment.eta_vector, experiment.oscillation_stage.translation)
    sources = [Path(__file__),
               Path(transforms_c_api.__file__), Path(transforms.__file__),
               Path(inverse_distortion.__file__), Path(panel_buffer.__file__)]
    sources.extend(sorted(Path(distortion_pkg.__file__).parent.glob('*.py')))
    name = detector.distortion.function_name
    mapping_type: Any = distortion_pkg.Registry.distortion_registry.get(name)
    if name and (mapping_type is not None or
                 name.lower().removesuffix('_newton') not in distortion_pkg._builtin_modules):
        import inspect

        if mapping_type is None:
            mapping_type = type(distortion_pkg.get_mapping(name, detector.distortion.parameters))
        try:
            sources.append(Path(inspect.getfile(mapping_type)))
        except TypeError:
            return _panel_bin_data(detector, experiment.beam.vector,
                                   two_theta_ranges, eta_edges, count_masked, *geometry)
    key = fingerprint(dict(detector=asdict(detector), count_masked=count_masked),
                      arrays=(experiment.beam.vector, *geometry, two_theta_ranges, eta_edges),
                      files=sources, packages=('numpy',))
    name = hashlib.sha256(panel.encode()).hexdigest()[:16]
    path = Path(_cache_dir(experiment)) / f'panel-{name}.npz'
    saved = load_array_cache(path, key)
    if saved is not None and {'eta_bin', 'ring_masks', 'coverage'} <= saved.keys():
        return saved['eta_bin'], saved['ring_masks'], saved['coverage']

    eta_bin, masks, coverage = _panel_bin_data(
        detector, experiment.beam.vector, two_theta_ranges, eta_edges, count_masked, *geometry)
    eta_bin = eta_bin.astype(np.int32)
    save_array_cache(path, key, compressed=True, eta_bin=eta_bin,
                     ring_masks=masks, coverage=coverage)
    return eta_bin, masks, coverage
