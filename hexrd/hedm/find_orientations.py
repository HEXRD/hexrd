"""Find grain orientations from detector images using independently callable stages."""
import os
import logging
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import copy_context
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import constants as const, matrixutil as mutil, rotations
from hexrd.core.experiment import Detector
from hexrd.core.extensions import transforms_c_api, transforms as native
from hexrd.core.material.material_data import Material, PlaneData, load_plane_data_cached
from hexrd.core.transforms import xfcapi
from hexrd.core.utils.npz import fingerprint, load_array_cache, save_array_cache, savez_compressed
from hexrd.hedm._progress import (
    activity, cancel_sibling_on_error, check_cancelled, diagnostic, progress_bar, report_hkls, report_peaks, stage,
)
from hexrd.hedm.eta_omega import (
    EtaOmegaMaps, build_eta_omega_maps, load_or_build_eta_omega_maps,
    _LazyEtaOmegaMaps, _bin_pixels, _cache_dir, _cached_panel_bin_data, _direct_sum_safe,
    _eta_bin_edges, _filter_maps, _histogram_plan, _intensities, _iter_panel_bins, _load_eta_omega_maps,
    _map_key, _map_rings, _omega_grid, _panel_bin_data, _panel_pixel_angles,
    _pixel_chunks, _resolve_active_rings, _save_eta_omega_maps, _temporary_roi_cache,
    _validate_planar_detectors,
)
from hexrd.hedm.experiment import ClusteringAlgorithm, HedmExperiment, SeedSearch, SeedSearchMethod
from hexrd.hedm.orientation_scoring import (
    normalize_ranges, score_orientations, _pack_hit_status, _paired_hit_counts, _hit_status_maps,
)
from hexrd.hedm._results import ResultStream, staged_results

logger = logging.getLogger(__name__)


@dataclass(config={'arbitrary_types_allowed': True})
class FindOrientationsResult:
    """What find_orientations returns: the grains found, plus every scored trial.

    grain_orientations : (4, n_grains)  accepted grain orientations, as quaternions
    test_orientations  : (4, n_trials)  every trial orientation that was scored
    completeness       : (n_trials,)    completeness score per trial, in [0, 1]
    """
    grain_orientations: np.ndarray
    test_orientations: np.ndarray
    completeness: np.ndarray

    @property
    def num_grains(self) -> int:
        """Return the number of accepted grain orientations."""
        return self.grain_orientations.shape[1]


def find_orientations(experiment: HedmExperiment, material: Optional[Material] = None,
                      clean: bool = False, *, maps: Optional[EtaOmegaMaps] = None,
                      on_scored: Callable[[np.ndarray, np.ndarray], None] | None = None) -> FindOrientationsResult:
    """Find grain orientations, trials, and scores for planar detectors.

    The material defaults to the experiment's active material. ``clean``
    rebuilds eta-omega maps even when a saved map exists. An optional observer
    receives the trial orientations and scores before clustering and must treat them as read-only.
    """
    _validate_planar_detectors(experiment)
    plane_data = load_plane_data(experiment, material)
    independent_grid = (experiment.find_orientations.direct_search is not None
                        or experiment.quaternion_grid_file is not None)
    map_archive: Future[None] | None = None
    with ThreadPoolExecutor(1) as pool, cancel_sibling_on_error():
        def save_maps(write: Callable[[], None]) -> None:
            nonlocal map_archive
            map_archive = pool.submit(copy_context().run, write)

        grid = (pool.submit(copy_context().run, generate_trial_orientations, experiment, plane_data, None)
                if independent_grid and experiment.max_workers > 1 else None)
        if maps is None:
            maps = load_or_build_eta_omega_maps(experiment, plane_data, clean=clean,
                                                _defer_save=save_maps if experiment.max_workers > 1 else None)
        orientations = grid.result() if grid else generate_trial_orientations(experiment, plane_data, maps)
        min_samples = select_min_samples(experiment, plane_data, maps, orientations)
        completeness = score_orientations(experiment, plane_data, maps, orientations)
        if map_archive is not None:
            map_archive.result()
    if on_scored is not None:
        on_scored(orientations, completeness)
    grains = cluster_grains(experiment, plane_data, orientations, completeness,
                            min_samples=min_samples)
    return FindOrientationsResult(grains, orientations, completeness)


@stage('Material')
def load_plane_data(experiment: HedmExperiment, material: Optional[Material] = None) -> PlaneData:
    """Use the supplied material or load the active material's cached crystallography."""
    if material is not None or experiment._materials_file is None:
        return (material or experiment.get_active_material()).plane_data
    from dataclasses import asdict

    def load_material() -> Material:
        import numba

        numba.set_num_threads(max(1, min(
            experiment.max_workers, numba.config.NUMBA_NUM_THREADS)))
        return experiment.get_active_material()

    return load_plane_data_cached(
        experiment._materials_file,
        os.path.join(_cache_dir(experiment), 'plane-data.npz'),
        dict(material=asdict(experiment.active_material), beam_energy=experiment.beam.energy),
        load_material)


@stage('Fibers')
def generate_trial_orientations(experiment: HedmExperiment, plane_data: PlaneData,
                                maps: EtaOmegaMaps | None) -> np.ndarray:
    """Return (4, n) quaternions from a saved grid, uniform grid, or seeded fibers."""
    fo = experiment.find_orientations
    grid_file = experiment.quaternion_grid_file
    if grid_file is not None:
        activity('Loading quaternion grid')
        return np.load(grid_file, mmap_mode='r')
    if fo.direct_search is not None:
        spacing = fo.direct_search.average_angular_spacing
        eta_tol, ome_tol = np.degrees([fo.eta.tolerance, fo.omega.tolerance])
        if spacing > max(eta_tol, ome_tol):
            logger.warning(
                'Direct-search grid spacing %g deg is coarser than the eta/omega '
                'tolerances (%g/%g deg). Grains can be missed before clustering; '
                'validate grid resolution or use seed_search.', spacing, eta_tol, ome_tol)
        activity('Generating uniform orientation grid')
        return generate_orientation_grid(experiment, plane_data)
    assert maps is not None
    plane_data = maps.plane_data or plane_data
    report_hkls('Seed', plane_data.unexcluded_hkls[
        maps.ring_ids[fo.seed_search.hkl_seeds]])
    return _load_or_generate_fibers(
        experiment, plane_data, maps, os.path.join(_cache_dir(experiment), 'fibers.npz'))


@stage('Sampling')
def select_min_samples(experiment: HedmExperiment, plane_data: PlaneData,
                       maps: EtaOmegaMaps, orientations: np.ndarray) -> int:
    """Estimate seeded cluster support; orientation grids use a minimum of one."""
    fo = experiment.find_orientations
    if (experiment.quaternion_grid_file is None and fo.direct_search is None
            and orientations.shape[1]):
        return _cached_min_samples(experiment, plane_data, maps)
    return 1


def generate_orientation_grid(experiment: HedmExperiment,
                              plane_data: PlaneData) -> np.ndarray:
    """Return uniform scalar-first trial quaternions with shape ``(4, n)``.

    Configure ``find_orientations.direct_search.average_angular_spacing``
    in degrees. ``point_group_number`` optionally overrides the material.
    Generated trials use the same scoring, clustering, and output stages as
    seed-search trials; regular grids use a clustering minimum of one.
    """
    import numba
    from hexrd.hedm.sampleOrientations import sampleRFZ

    search = experiment.find_orientations.direct_search
    if search is None:
        raise ValueError('direct_search must be configured to generate an orientation grid')
    group = search.point_group_number or plane_data.point_group_number
    if not 1 <= group <= 32:
        raise ValueError('direct_search requires a material or explicit point_group_number (1-32)')
    numba.set_num_threads(max(1, min(experiment.max_workers, numba.config.NUMBA_NUM_THREADS)))

    def track(slabs: Sequence[int]) -> Iterator[int]:
        with progress_bar(total=len(slabs), desc='Generating orientation grid',
                          unit='batch', disable=None) as progress:
            for first in slabs:
                check_cancelled()
                yield first
                progress.update(1)

    grid = sampleRFZ(group, average_angular_spacing=search.average_angular_spacing,
                     progress=track).orientations.T
    logger.info('Generated %d trial orientations for point group %d at %g deg spacing',
                grid.shape[1], group, search.average_angular_spacing)
    return grid


def _load_or_generate_fibers(experiment: HedmExperiment, plane_data: PlaneData,
                             maps: EtaOmegaMaps, cache_file: str | os.PathLike) -> np.ndarray:
    """Reuse seed search across scoring changes, validating the actual map data."""
    from dataclasses import asdict

    settings = dict(seed=asdict(experiment.find_orientations.seed_search),
                    chi=experiment.oscillation_stage.chi,
                    laue_group=plane_data.laue_group, eta_step=maps.eta_step,
                    maps=_map_key(maps))
    sources = [__file__,
               rotations.__file__, mutil.__file__, xfcapi.__file__,
               xfcapi.cpp_transforms.__file__, transforms_c_api.__file__, const.__file__]
    key = fingerprint(settings, files=sources, packages=('numpy', 'scipy', 'scikit-image'),
                      arrays=(maps.eta_edges, maps.omega_edges, maps.omegas,
                              maps.two_theta_ranges, maps.ring_ids,
                              plane_data.unexcluded_hkls, plane_data.B, plane_data.q_sym))
    cached = load_array_cache(cache_file, key)
    if cached is not None and 'fibers' in cached:
        fibers = cached['fibers']
        if fibers.ndim == 2 and fibers.shape[0] == 4 and fibers.dtype == np.float64:
            activity('Loaded cached fibers')
            return fibers
    activity('Finding peaks and generating fibers')
    fibers = generate_orientation_fibers(experiment, plane_data, maps)
    save_array_cache(cache_file, key, fibers=fibers)
    return fibers


def generate_orientation_fibers(experiment: HedmExperiment, plane_data: PlaneData,
                                maps: EtaOmegaMaps) -> np.ndarray:
    """Return (4, n) trial quaternions from peaks in the configured seed rings.

    Parallel generation preserves seed and peak order. Empty hkl_seeds raises
    ValueError.
    """
    plane_data = getattr(maps, 'plane_data', None) or plane_data
    fo = experiment.find_orientations
    chi = experiment.oscillation_stage.chi
    csym = rotations.quatProductMatrix(
        rotations.quatOfLaueGroup(plane_data.laue_group), 'right')
    fiber_ndiv = fo.seed_search.fiber_ndiv

    seed_ids = fo.seed_search.hkl_seeds
    if seed_ids.size == 0:
        raise ValueError('seed_search: hkl_seeds must be given for seeded search')
    seed_hkls = plane_data.unexcluded_hkls[maps.ring_ids[seed_ids]]
    seed_tths = np.average(maps.two_theta_ranges, axis=1)[seed_ids]
    d_omega = maps.omegas[1] - maps.omegas[0]

    # Resolve lazy maps once before distributing independent copies to peak finders.
    intensities = _intensities(maps)
    with ThreadPoolExecutor(max(1, min(experiment.max_workers, 8))) as pool:
        spots = list(pool.map(
            lambda i: _find_peaks(intensities[i].copy(), fo.seed_search),
            seed_ids))

    centers = []
    for hkl, tth, (num_spots, coms) in zip(seed_hkls, seed_tths, spots):
        report_peaks(hkl, num_spots)
        if not num_spots:
            continue
        prepared = _prepare_fiber(hkl, plane_data.B, fiber_ndiv)
        for com in coms[:num_spots]:
            if np.isnan(com[0]):
                continue
            ome_c = maps.omega_edges[0] + (0.5 + com[0]) * d_omega
            eta_c = maps.eta_edges[0] + (0.5 + com[1]) * maps.eta_step
            centers.append((*prepared, tth, eta_c, ome_c))
    workers = max(1, min(experiment.max_workers, len(centers)))
    with progress_bar(total=len(centers), desc='Generating fibers', unit='fiber', disable=None) as progress:
        def generate(center: tuple[np.ndarray, np.ndarray, float, float, float]) -> np.ndarray:
            result = _fiber(*center, chi, csym)
            progress.update(1)
            return result

        if workers == 1:
            q_fibers = list(map(generate, centers))
        else:
            with ThreadPoolExecutor(workers) as pool:
                q_fibers = list(pool.map(generate, centers))
    return np.asfortranarray(np.hstack(q_fibers)) if q_fibers else np.empty((4, 0))


def _find_peaks(ring_map: np.ndarray, seed_search: SeedSearch) -> tuple[int, np.ndarray]:
    """Clean the map in place; return peak count and (omega, eta) bin centers."""
    _clean_map(ring_map)
    method, kwargs = seed_search.method, seed_search.method_kwargs

    if method is SeedSearchMethod.LABEL:
        from scipy import ndimage

        if kwargs.get('filter_radius'):
            stdev = const.fwhm_to_sigma * kwargs['filter_radius']
            ring_map = -ndimage.gaussian_laplace(ring_map, stdev)
        labels, num_spots = ndimage.label(
            ring_map > kwargs.get('threshold', 1))
        if num_spots == 0:
            return 0, np.empty((0, 2))
        coms = np.atleast_2d(ndimage.center_of_mass(
            ring_map, labels=labels, index=np.arange(1, num_spots + 1)))
        return num_spots, coms

    from skimage.exposure import rescale_intensity
    from skimage.feature import blob_dog, blob_log

    scl_map = rescale_intensity(ring_map, out_range=(-1, 1))
    detect = blob_log if method is SeedSearchMethod.BLOB_LOG else blob_dog
    blobs = np.atleast_2d(detect(scl_map, **kwargs))
    return len(blobs), blobs[:, :2]


def _clean_map(ring_map: np.ndarray) -> None:
    """Fill NaNs with the median, floor at the median, and zero-base in place."""
    nan = np.isnan(ring_map)
    if np.all(nan):
        ring_map.fill(0.0)
        return
    median = np.median(ring_map[~nan])
    ring_map[nan] = median
    np.maximum(ring_map, median, out=ring_map)
    ring_map -= median


def _prepare_fiber(hkl: np.ndarray, b_matrix: np.ndarray, divisions: int) -> tuple[np.ndarray, np.ndarray]:
    crystal = mutil.unitVector(np.dot(b_matrix, hkl.reshape(3, 1)))
    phi = np.arange(divisions) * (2*np.pi/float(divisions))
    quats = rotations.quatOfAngleAxis(phi, np.tile(crystal[:, 0], (divisions, 1)).T)
    return crystal, rotations.quatProductMatrix(quats, 'right')


def _fiber(crystal: np.ndarray, fiber_rotations: np.ndarray, tth: float, eta_c: float,
           ome_c: float, chi: float, csym: np.ndarray) -> np.ndarray:
    """Build one fiber using discreteFiber's arithmetic and uniqueVectors' groups."""
    sample = mutil.unitVector(xfcapi.angles_to_gvec(
        np.atleast_2d([tth, eta_c, ome_c]), chi=chi).T)
    axis = sample + crystal
    norm = mutil.columnNorm(axis).squeeze()
    axis = (axis / np.tile(norm, (3, 1)) if norm > const.sqrt_epsf
            else mutil.nullSpace(crystal)[:, :1])
    initial = np.vstack([np.zeros(1), axis])
    fiber = np.dot(fiber_rotations, initial).transpose(2, 1, 0).squeeze()
    reduced = native._reduceFiber(fiber, csym)
    return (reduced if reduced is not None else mutil.uniqueVectors(
        rotations.toFundamentalRegion(fiber, csym[:, :, 0].T)))


def _cached_min_samples(experiment: HedmExperiment, plane_data: PlaneData, maps: EtaOmegaMaps) -> int:
    from dataclasses import asdict

    fo = experiment.find_orientations
    key = fingerprint(dict(chi=experiment.oscillation_stage.chi, wavelength=plane_data.wavelength,
        completeness=fo.clustering.completeness,
        detectors={name: asdict(panel) for name, panel in experiment.detectors.items()}),
        arrays=(plane_data.B, plane_data.master_hkl_ids, experiment.beam.vector,
                experiment.oscillation_stage.translation,
                experiment.image_series_list[0].omega,
                (getattr(maps, 'plane_data', None) or plane_data).master_hkl_ids,
                maps.ring_ids, fo.seed_search.hkl_seeds, fo.eta.range, *plane_data.symm_hkls),
        files=(__file__, native.__file__, rotations.__file__, xfcapi.__file__, const.__file__),
        packages=('numpy',))
    path = os.path.join(_cache_dir(experiment), 'min-samples.npz')
    cached = load_array_cache(path, key)
    if cached is not None and 'value' in cached and cached['value'].shape == ():
        return int(cached['value'])
    value = estimate_min_samples(experiment, plane_data, maps)
    save_array_cache(path, key, value=value)
    return value


def estimate_min_samples(experiment: HedmExperiment, plane_data: PlaneData,
                         maps: EtaOmegaMaps, n_grains: int = 100) -> int:
    """Estimate DBSCAN's minimum cluster size from deterministic random grains.

    Count visible seed-ring reflections on the instrument within eta/omega
    ranges, then use half the completeness threshold times the smallest count,
    floored and bounded below by two. Panel distortion is ignored.
    """
    fo = experiment.find_orientations
    chi = experiment.oscillation_stage.chi
    bmat = np.ascontiguousarray(plane_data.B)

    # Only seed reflections contribute to min_samples.
    map_plane_data = getattr(maps, 'plane_data', None) or plane_data
    seed_ids = map_plane_data.master_hkl_ids[maps.ring_ids[fo.seed_search.hkl_seeds]]
    seed_rings = np.flatnonzero(np.isin(plane_data.master_hkl_ids, seed_ids))
    if not len(seed_rings):
        return 2
    symm_hkls = np.ascontiguousarray(
        np.vstack([plane_data.symm_hkls[r].T for r in seed_rings]),
        dtype=np.float64)

    eta_ranges = fo.eta.range
    valid_eta = normalize_ranges(eta_ranges[:, 0], eta_ranges[:, 1], -np.pi)
    omega = experiment.image_series_list[0].omega
    ome_lo = omega[0, 0]
    # one span per omega wedge, so gaps in a multi-wedge scan don't count
    new_wedge = np.r_[True, ~np.isclose(omega[1:, 0], omega[:-1, 1])]
    valid_ome = normalize_ranges(omega[new_wedge, 0],
                                 omega[np.r_[new_wedge[1:], True], 1], ome_lo)

    def in_spans(values: np.ndarray, spans: np.ndarray) -> np.ndarray:
        """Test membership in sorted, interleaved start/stop spans."""
        idx = np.searchsorted(spans, values, side='right')
        return (idx % 2 == 1) & (values >= spans[0]) & (values < spans[-1])

    rng = np.random.RandomState(0)
    quats = rng.normal(size=(4, n_grains))
    quats /= np.linalg.norm(quats, axis=0)

    ac = np.ascontiguousarray
    panels = [(detector, ac(detector.transform.rotation_matrix),
               ac(detector.transform.translation).ravel())
              for detector in experiment.detectors.values()]
    min_reflections = np.inf
    for rmat_c in rotations.rotMatOfQuat(quats).reshape(-1, 3, 3):
        a0, a1 = xfcapi.oscill_angles_of_hkls(
            symm_hkls, chi, rmat_c, bmat, plane_data.wavelength,
            beam_vec=experiment.beam.vector)
        angs = np.vstack([a0, a1])
        ok = ~np.isnan(angs[:, 0])

        eta = np.mod(angs[:, 1] + np.pi, 2 * np.pi) - np.pi
        ok &= in_spans(eta, valid_eta)
        ome = np.mod(angs[:, 2] - ome_lo, 2 * np.pi) + ome_lo
        ok &= in_spans(ome, valid_ome)

        # Count a reflection once per panel it hits.
        count = 0
        angs = angs[ok]
        gvecs = xfcapi.angles_to_gvec(angs, chi=chi, rmat_c=rmat_c)
        rmats_s = _sample_rmats(chi, angs[:, 2])
        for detector, rmat_d, tvec_d in panels:
            xy = transforms_c_api.gvecToDetectorXYArray(
                ac(gvecs), rmat_d, rmats_s, rmat_c, tvec_d,
                ac(experiment.oscillation_stage.translation), np.zeros(3), experiment.beam.vector)
            count += int(np.count_nonzero(_clip_to_panel(detector, xy)))
        min_reflections = min(min_reflections, count)
        if 0.5 * fo.clustering.completeness * min_reflections < 3:
            return 2

    return max(int(np.floor(
        0.5 * fo.clustering.completeness * min_reflections)), 2)


def _sample_rmats(chi: float, omes: np.ndarray) -> np.ndarray:
    """Return R_x(chi) @ R_y(omega) matrices, shape (n, 3, 3); angles in radians."""
    cx, sx = np.cos(chi), np.sin(chi)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    co, so = np.cos(omes), np.sin(omes)
    ry = np.zeros((len(omes), 3, 3))
    ry[:, 0, 0], ry[:, 0, 2] = co, so
    ry[:, 1, 1] = 1.0
    ry[:, 2, 0], ry[:, 2, 2] = -so, co
    return np.ascontiguousarray(rx @ ry)


def _clip_to_panel(detector: Detector, xy: np.ndarray) -> np.ndarray:
    """Select xy coordinates inside the buffered detector area, in millimeters."""
    half_x = 0.5 * detector.pixels.columns * detector.pixels.size[1]
    half_y = 0.5 * detector.pixels.rows * detector.pixels.size[0]
    if isinstance(detector.buffer, str) or (
            detector.buffer is not None and detector.buffer.ndim == 2):
        rows, cols = detector.pixels.rows, detector.pixels.columns
        dy, dx = detector.pixels.size
        with np.errstate(invalid='ignore'):
            ij = np.round(np.column_stack(((half_y - xy[:, 1]) / dy - 0.5,
                                          (half_x + xy[:, 0]) / dx - 0.5))).astype(int)
        valid = np.asarray(((ij >= 0) & (ij < [rows, cols])).all(axis=1))
        valid[valid] = detector.buffer_mask[ij[valid, 0], ij[valid, 1]]
        return valid
    buf_x, buf_y = detector.buffer if detector.buffer is not None else (0.0, 0.0)
    with np.errstate(invalid='ignore'):
        return ((np.abs(xy[:, 0]) <= half_x - buf_x)
                & (np.abs(xy[:, 1]) <= half_y - buf_y))


def _dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN for the small candidate sets produced by orientation scoring."""
    n = len(points)
    if n > 1024:
        from sklearn.cluster import dbscan

        return dbscan(points, eps=eps, min_samples=min_samples,
                      metric='minkowski', p=2, n_jobs=1)[1]

    from scipy.sparse.csgraph import connected_components

    distance = np.zeros((n, n))
    for coordinate in points.T:
        distance += (coordinate[:, None] - coordinate[None, :]) ** 2
    neighbors = distance <= eps * eps
    core = neighbors.sum(axis=1) >= min_samples
    labels = np.full(n, -1, dtype=int)
    if core.any():
        _, components = connected_components(neighbors[np.ix_(core, core)], directed=False)
        labels[core] = components
        # Shared border points belong to the first core cluster in input order.
        border = np.where(neighbors[np.ix_(~core, core)], components, n).min(axis=1)
        labels[~core] = np.where(border == n, -1, border)
    return labels


@stage('Clustering')
def cluster_grains(experiment: HedmExperiment, plane_data: PlaneData,
                   q_fibers: np.ndarray, completeness: np.ndarray,
                   min_samples: int = 1) -> np.ndarray:
    """Return averaged (4, n) grain quaternions from high-completeness trials.

    Above 25,000 candidates, quaternion-metric algorithms use orthographic
    DBSCAN to bound memory. Euclidean algorithms merge duplicate centroids.
    """
    Algo = ClusteringAlgorithm

    fo = experiment.find_orientations
    radius = fo.clustering.radius
    qsym = np.ascontiguousarray(plane_data.q_sym)

    keep = q_fibers[:, np.asarray(completeness) > fo.clustering.completeness]
    n = keep.shape[1]
    diagnostic('Candidates',
               f'{n:,}/{q_fibers.shape[1]:,} (score > {fo.clustering.completeness:.1%})')
    diagnostic('Best trial', f'{np.max(completeness):.1%}' if len(completeness) else 'No trials')
    if n <= 1:
        diagnostic('Grains', f'{n:,}')
        return keep.copy() if n else np.zeros((4, 0))

    algorithm = fo.clustering.algorithm
    if n > 25000 and algorithm in (Algo.SPH_DBSCAN, Algo.FCLUSTERDATA):
        algorithm = Algo.ORT_DBSCAN

    if algorithm is Algo.FCLUSTERDATA:
        from scipy.cluster.hierarchy import fcluster, linkage
        distances = native._quatDistances(keep.T, qsym.T)
        labels = fcluster(linkage(distances), np.radians(radius), criterion='distance')
    elif algorithm is Algo.SPH_DBSCAN:
        from sklearn.cluster import dbscan
        from scipy.spatial.distance import squareform
        distances = squareform(native._quatDistances(keep.T, qsym.T))
        _, labels = dbscan(distances, eps=np.radians(radius),
                           min_samples=min_samples, metric='precomputed')
        labels = labels + 1
    else:
        ortho = algorithm is Algo.ORT_DBSCAN
        points = keep[1:].T if ortho else keep.T
        eps = (0.25 if ortho else 0.5) * np.radians(radius)
        labels = _dbscan(points, eps, min_samples) + 1

    qbar = _cluster_means(keep, labels, qsym)
    # the euclidean algorithms can split one orientation across clusters;
    # merge any centroids closer than the clustering radius
    if algorithm in (Algo.DBSCAN, Algo.ORT_DBSCAN) and qbar.shape[1] > 1:
        qbar = _merge_duplicates(qbar, qsym, radius)
    diagnostic('Grains', f'{qbar.shape[1]:,}')
    return qbar


def _cluster_means(quats: np.ndarray, labels: np.ndarray, symmetry: np.ndarray) -> np.ndarray:
    """Group once in stable input order so quaternion means retain their rounding."""
    keep = np.flatnonzero(labels > 0)
    if not len(keep):
        return np.empty((4, 0))
    order = keep[np.argsort(labels[keep], kind='stable')]
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    return np.column_stack([rotations.quatAverageCluster(quats[:, ids], symmetry).ravel()
                            for ids in groups])


def _merge_duplicates(qbar: np.ndarray, qsym: np.ndarray, radius: float) -> np.ndarray:
    """Merge symmetry-equivalent grain centroids within radius, in degrees."""
    from scipy.cluster.hierarchy import fcluster, linkage

    cutoff = np.radians(radius)
    distances = native._quatDistances(qbar.T, qsym.T)
    if np.all(distances > cutoff):
        return qbar
    cl = fcluster(linkage(distances), cutoff, criterion='distance')
    return qbar if len(np.unique(cl)) == qbar.shape[1] else _cluster_means(qbar, cl, qsym)


def write_results(results: FindOrientationsResult,
                  experiment: HedmExperiment) -> str:
    """Write standard orientation and grain files; return the analysis directory."""
    _index_and_write(experiment, result=results)
    return experiment.analysis_dir


def _save_scores(path: Path, trials: np.ndarray, scores: np.ndarray) -> None:
    with ResultStream(path) as stream:
        savez_compressed(stream, test_quaternions=trials, score=scores)


def _index_and_write(experiment: HedmExperiment, *, clean: bool = False,
                     result: FindOrientationsResult | None = None,
                     write_stage: str = 'Write results') -> tuple[FindOrientationsResult, np.ndarray]:
    """Compress completed trial scores alongside clustering and writing the grain files."""
    from hexrd.hedm.grain_data import grains_from_orientations

    directory = Path(experiment.analysis_dir)
    directory.mkdir(parents=True, exist_ok=True)
    parallel = getattr(experiment, 'max_workers', 1) > 1
    files: tuple[Path, ...] = ()
    archive: Future[None] | None = None
    with ExitStack() as run:
        def start(trials: np.ndarray, scores: np.ndarray) -> None:
            nonlocal files, archive
            run.enter_context(stage(write_stage))
            files = run.enter_context(staged_results(
                experiment.scored_orientations_file, directory / 'grains.out', experiment.accepted_orientations_file,
            ))
            activity(f'Compressing {scores.size:,} trial orientations and scores')
            if parallel:
                writer = run.enter_context(ThreadPoolExecutor(1))
                run.enter_context(cancel_sibling_on_error())
                archive = writer.submit(copy_context().run, _save_scores, files[0], trials, scores)
            else:
                _save_scores(files[0], trials, scores)

        if result is None:
            result = find_orientations(experiment, clean=clean, on_scored=start if parallel else None)
        if not files:
            start(result.test_orientations, result.completeness)
        _, seeds, accepted = files
        qbar = np.atleast_2d(result.grain_orientations)
        np.savetxt(accepted, qbar.T, fmt='%.18e', delimiter='\t')
        table = grains_from_orientations(qbar, seeds)
        if archive is not None:
            archive.result()
    return result, table
