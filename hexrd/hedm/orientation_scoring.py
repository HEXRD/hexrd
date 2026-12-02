"""Predict reflection coverage and score trial grain orientations."""
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, thread_time

import numpy as np

from hexrd.core import constants as const, rotations
from hexrd.core.extensions import transforms as native
from hexrd.core.material.material_data import PlaneData
from hexrd.core.utils.npz import fingerprint, load_array_cache, save_array_cache
from hexrd.hedm._progress import activity, diagnostic, progress_bar, report_hkls, stage
from hexrd.hedm.eta_omega import EtaOmegaMaps, _cache_dir, _intensities, _map_key
from hexrd.hedm.experiment import HedmExperiment


_hit_status_maps = native.orientationHitStatus


def _pack_hit_status(status: np.ndarray) -> np.ndarray:
    """Pack two-bit status codes into 8x8 tiles."""
    rings, rows, cols = status.shape
    packed = np.empty((rings, ((rows+7)//8) * ((cols+7)//8) * 16), dtype=np.int8)
    for ring, values in enumerate(status):
        padded = np.pad(values, ((0, -rows % 8), (0, -cols % 8)), constant_values=-1)
        tiles = padded.reshape((rows+7)//8, 8, (cols+7)//8, 8).transpose(0, 2, 1, 3)
        packed[ring] = np.packbits(
            np.stack((tiles >= 0, tiles > 0), axis=-1), bitorder='little').view(np.int8)
    return packed.ravel()


def _paired_hit_counts(status: np.ndarray, eta: np.ndarray, omega: np.ndarray,
                       eta_ranges: np.ndarray, omega_ranges: np.ndarray) -> np.ndarray | None:
    """Combine opposite reflections' counts on a complete regular angular grid."""
    rings, rows, cols = status.shape
    if (rows % 2 or rings * rows * cols >= 2**31 - 3
            or not np.allclose(eta, np.linspace(-np.pi, np.pi, cols + 1), rtol=0, atol=1e-12)
            or not np.allclose(omega, np.linspace(omega[0], omega[0] + 2*np.pi, rows + 1),
                               rtol=0, atol=1e-12)):
        return None

    def validity(edges: np.ndarray, ranges: np.ndarray) -> np.ndarray:
        # SIMD handles predictions within 2e-7 of an edge separately.
        # A range ending exactly on an edge does not split its interior.
        lo = np.searchsorted(ranges, edges[:-1] + 1e-7, side='right')
        hi = np.searchsorted(ranges, edges[1:] - 1e-7, side='right')
        return np.where(lo == hi, lo % 2, -1)

    e, o = validity(eta, eta_ranges), validity(omega, omega_ranges)
    # Each 4-bit count holds hits + 4*visible (0..10). Code 15 asks the
    # predictor to resolve a bin crossing a range boundary exactly.
    tile_rows, tile_cols = (rows+7)//8, (cols+7)//8
    result = np.empty((rings, tile_rows*tile_cols*32), dtype=np.uint8)
    for target, values in zip(result, status):
        code = (values >= 0).astype(np.uint8)*4 + (values > 0)
        code[:, e == 0] = code[o == 0] = 0
        code[:, e < 0] = code[o < 0] = 15
        code = np.minimum(15, code + np.roll(code[:, ::-1], rows//2, axis=0))
        padded = np.pad(code, ((0, -rows % 8), (0, -cols % 8)))
        tiles = padded.reshape(tile_rows, 8, tile_cols, 8).transpose(0, 2, 1, 3)
        target[:] = (tiles[..., ::2] | (tiles[..., 1::2] << 4)).ravel()
    return result


@stage('Scoring')
def score_orientations(experiment: HedmExperiment, plane_data: PlaneData,
                       maps: EtaOmegaMaps, q_fibers: np.ndarray) -> np.ndarray:
    """Return completeness scores for (4, n) trial quaternions.

    Evaluate paintGrid against eta-omega maps in bounded batches. An explicit
    omega scoring range selects reflection centers. Each center uses the
    configured eta and omega tolerances on the measured maps.
    """
    plane_data = getattr(maps, 'plane_data', None) or plane_data
    fo = experiment.find_orientations
    q_fibers = rotations.checked_quaternions(q_fibers)
    for edges in (maps.omega_edges, maps.eta_edges):
        widths = np.diff(edges)
        if (edges.ndim != 1 or not widths.size or not np.all(np.isfinite(edges)) or not np.all(widths > 0)
                or not np.allclose(widths, np.mean(widths), rtol=1e-5, atol=1e-10)):
            raise ValueError('Scoring requires finite, increasing and uniformly spaced map edges')
    if np.any((maps.ring_ids < 0) | (maps.ring_ids >= len(plane_data.unexcluded_hkls))):
        raise ValueError('Map ring IDs must index the included plane families')
    report_hkls('Scoring', plane_data.unexcluded_hkls[maps.ring_ids])
    if q_fibers.shape[1] == 0:
        return np.empty(0)

    symm_hkls_per_ring = [plane_data.symm_hkls[r] for r in maps.ring_ids]
    ring_for_hkl = np.repeat(np.arange(len(symm_hkls_per_ring)),
                             [s.shape[1] for s in symm_hkls_per_ring])
    symm_hkls = np.ascontiguousarray(
        np.vstack([s.T for s in symm_hkls_per_ring]), dtype=np.float64)

    eta_ranges = fo.eta.range
    ome_offset = maps.omega_edges.min()
    valid_eta = normalize_ranges(eta_ranges[:, 0], eta_ranges[:, 1], -np.pi)
    start, stop = fo.omega.scoring_range or (ome_offset, maps.omega_edges.max())
    diagnostic('Scoring omega', f'{np.degrees(start):g} to {np.degrees(stop):g} deg')
    valid_ome = normalize_ranges(np.array([start]), np.array([stop]), ome_offset)
    dpix_ome = int(round(
        fo.omega.tolerance / abs(maps.omega_edges[1] - maps.omega_edges[0])))
    dpix_eta = int(round(
        fo.eta.tolerance / abs(maps.eta_edges[1] - maps.eta_edges[0])))

    bmat = np.ascontiguousarray(plane_data.B)
    beam_vector, eta_vector = experiment.indexing_beam, experiment.eta_vector
    chi = experiment.oscillation_stage.chi
    n = q_fibers.shape[1]
    workers = max(1, min(experiment.max_workers, n // 2048))
    shape = (len(maps.ring_ids), len(maps.omega_edges)-1, len(maps.eta_edges)-1)
    cache_dir = _cache_dir(experiment)
    activity('Preparing angular coverage and reflection lookups')
    sources = (__file__, native.__file__, rotations.__file__, const.__file__)
    cache_bins = (np.prod(shape) <= np.iinfo(np.int32).max and
                  n*len(symm_hkls)*8 <= 128*1024**2)
    bins_key = fingerprint(dict(wavelength=plane_data.wavelength, offset=ome_offset, shape=shape, chi=chi),
        files=sources, packages=('numpy',), arrays=(q_fibers, symm_hkls, bmat, beam_vector, eta_vector,
            maps.eta_edges, maps.omega_edges, valid_eta, valid_ome, ring_for_hkl)) if cache_bins else None
    bins_file = os.path.join(cache_dir, 'reflection-bins.npz')
    cached = load_array_cache(bins_file, bins_key, mmap=True)
    bins = cached.get('bins') if cached is not None else None
    if bins is not None and (bins.shape != (n, 2, len(symm_hkls)) or bins.dtype != np.int32):
        bins = None
    status_key = fingerprint(dict(maps=_map_key(maps), de=dpix_eta, dome=dpix_ome,
                                  threshold=fo.threshold), files=(native.__file__,))
    status_file = os.path.join(cache_dir, 'hit-status.npz')
    cached = load_array_cache(status_file, status_key, mmap=True)
    hit_status = cached.get('status') if cached is not None else None
    if hit_status is not None and (hit_status.shape != shape or hit_status.dtype != np.int8):
        hit_status = None
    # Only the shape is needed when hit status is cached.
    ring_maps = (np.ascontiguousarray(_intensities(maps)) if hit_status is None else
                 np.broadcast_to(np.zeros(()), shape))
    if ring_maps.shape != shape:
        raise ValueError(f'Expected ring maps of shape {shape}, got {ring_maps.shape}')
    cache_bins = cache_bins and bins_key is not None
    window_area = (2 * dpix_eta + 1) * (2 * dpix_ome + 1)
    # Serial lookup construction must pay for each worker's share of scoring.
    if hit_status is None and (cache_bins or
            n * len(symm_hkls) * window_area >= 8 * workers * ring_maps.size and window_area > 1
            and np.prod(ring_maps.shape[1:]) < np.iinfo(np.int32).max):
        hit_status = _hit_status_maps(ring_maps, dpix_eta, dpix_ome, fo.threshold)
        save_array_cache(status_file, status_key, status=hit_status)
    if bins is not None and hit_status is not None:
        activity('Scoring cached reflection bins')
        return native._scoreOrientationBins(bins, hit_status)
    bins = np.empty((n, 2, len(symm_hkls)), dtype=np.int32) if cache_bins else None
    pairs = None
    chunks = max(workers, (n + 262143) // 262144)
    # A missing eta column can never contribute, at any omega. Share this
    # projection across batches before packing the three-state hit map.
    covered_eta = None
    if hit_status is not None and bins is None and chunks > 1:
        covered_eta = hit_status.max(axis=1) >= 0
    if hit_status is not None and hit_status.size >= 16*1024**2:
        if bins is None and n >= 1_000_000:
            pairs = _paired_hit_counts(hit_status, maps.eta_edges, maps.omega_edges, valid_eta, valid_ome)
        hit_status = _pack_hit_status(hit_status)
    scores = np.empty(n)
    worker_count = '1 worker' if workers == 1 else f'{workers} workers'
    workload = f'{n:,} trials, {len(symm_hkls):,} reflections per trial, {worker_count}'
    diagnostic('Score workload', workload)
    with progress_bar(total=n, desc='Scoring orientations', unit='orientation', disable=None) as progress:
        bounds = np.linspace(0, n, chunks + 1, dtype=int)
        activity(workload)

        def score_chunk(start: int, stop: int) -> float:
            cpu_start = thread_time()
            orientations = q_fibers[:, start:stop]
            if orientations.dtype != np.float64:
                orientations = rotations.rotMatOfQuat(orientations).reshape(-1, 3, 3)
            scores[start:stop] = native.scoreOrientations(
                orientations, symm_hkls, bmat, plane_data.wavelength, beam_vector,
                maps.eta_edges, maps.omega_edges, valid_eta, valid_ome, ome_offset,
                ring_maps, ring_for_hkl, dpix_eta, dpix_ome, float(fo.threshold), hit_status,
                bins[start:stop] if bins is not None else None, pairs, chi, eta_vector, covered_eta)
            cpu_seconds = thread_time() - cpu_start
            progress.update(stop - start)
            return cpu_seconds

        started = perf_counter()
        if chunks == 1:
            cpu_seconds = score_chunk(0, n)
        else:
            with ThreadPoolExecutor(workers) as pool:
                cpu_seconds = sum(pool.map(score_chunk, bounds[:-1], bounds[1:]))
        elapsed = perf_counter() - started
        if elapsed > 0:
            rate = f'{n/elapsed:,.0f} trials/s over {elapsed:.2f} s ({cpu_seconds/elapsed:.1f} CPUs busy on average)'
            diagnostic('Scoring rate', rate)
            activity(f'{workload}\n{rate}')
    if bins is not None:
        save_array_cache(bins_file, bins_key, bins=bins)
    return scores


def normalize_ranges(starts: np.ndarray, stops: np.ndarray,
                     offset: float) -> np.ndarray:
    """Return sorted, interleaved start/stop boundaries in [offset, offset + 2*pi].

    Angles and offset are in radians. Wrapped spans split at the branch cut;
    full-circle spans collapse to the window endpoints. Invalid or overlapping
    ranges raise ValueError. Search indices are odd inside a valid span.
    """
    if not np.all(starts < stops):
        raise ValueError('Invalid angle ranges')

    two_pi = 2 * np.pi
    if np.any((starts + two_pi) < stops + 1e-8):
        return np.array([offset, two_pi + offset])

    starts = np.mod(starts - offset, two_pi) + offset
    stops = np.mod(stops - offset, two_pi) + offset

    order = np.argsort(starts)
    result = np.hstack(
        (starts[order, np.newaxis], stops[order, np.newaxis])).ravel()
    # wrap-around in the last segment splits into a leading span
    if result[-1] < result[-2]:
        result = np.r_[offset, result[-1], result[:-1], offset + two_pi].astype(result.dtype, copy=False)

    if not np.all(np.diff(result) >= 0):
        raise ValueError('Angle ranges overlap')

    return result
