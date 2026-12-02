"""Near-field diffraction simulation, reconstruction, and detector scans."""
from __future__ import annotations

import os
import logging

import numpy as np
import numba
import timeit
import contextlib
import multiprocessing
import tempfile
from collections.abc import Callable, Collection, Iterator, Sequence
from inspect import getfile
from multiprocessing.pool import Pool
from typing import Any, Protocol, TypedDict, TypeVar
import socket

from hexrd.core import constants, material
from hexrd.core import rotations
from hexrd.core.transforms import xfcapi
from hexrd.core.utils.npz import fingerprint, load_array_cache, save_array_cache
from hexrd.hed.xrdutil import _project_on_detector_plane
from hexrd.hedm import xrdutil
from hexrd.hedm._results import staged_results
from hexrd.hedm.grainmap.volume import output_grain_map as output_grain_map
from hexrd.hedm.grainmap.experiment import (
    NearFieldExperiment, load_instrument as load_instrument,
    load_near_field_experiment as gen_trial_exp_data,
)

from skimage.morphology import dilation as ski_dilation

import matplotlib.pyplot as plt
import scipy.ndimage as img
import skimage.filters as filters

from hexrd.hedm.grainmap.tomoutil import gen_nf_dark as gen_nf_dark, numbered_images

logger = logging.getLogger(__name__)
hostname = socket.gethostname()

USE_MPI = False
rank = 0
try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    rank = comm.Get_rank()
    USE_MPI = world_size > 1
    logger.info(f'{rank=} {world_size=} {hostname=}')
except ImportError:
    logger.warning(f'mpi4py failed to load on {hostname=}. MPI is disabled.')


beam = constants.beam_vec
Z_l = constants.lab_z
vInv_ref = constants.identity_6x1


class ProgressObserver(Protocol):
    def start(self, name: str, count: int, /) -> None: ...
    def update(self, value: int, /) -> None: ...
    def finish(self) -> None: ...


class ResultHandler(Protocol):
    def handle_result(self, key: str, value: object, /) -> None: ...


class _DilationParameters(Protocol):
    row_dilation: int
    col_dilation: int


_Limit = TypeVar('_Limit')
_Item = TypeVar('_Item')


class ProcessController:
    """Report stage progress and results, and set limits for voxel reconstruction."""

    def __init__(
        self, result_handler: ResultHandler | None = None, progress_observer: ProgressObserver | None = None,
        ncpus: int = 1, chunk_size: int = 100,
    ) -> None:
        self.rh = forgetful_result_handler() if result_handler is None else result_handler
        self.po = null_progress_observer() if progress_observer is None else progress_observer
        self.ncpus = ncpus
        self.chunk_size = chunk_size
        self.limits: dict[str, Callable[[Any], Any]] = {}
        self.timing: list[tuple[str, int, float]] = []

    def start(self, name: str, count: int) -> None:
        self.po.start(name, count)
        self.timing.append((name, count, timeit.default_timer()))

    def finish(self, name: str) -> None:
        t = timeit.default_timer()
        self.po.finish()
        stage, count, start = self.timing.pop()
        assert stage == name
        total = t - start
        per_item = f" ({total / count:8.6f}s per item)" if count else ""
        logger.info(f"{name} took {total:8.3f}s{per_item}.")

    def update(self, value: int) -> None:
        self.po.update(value)

    def handle_result(self, key: str, value: object) -> None:
        logger.debug("handle_result (%(key)s)", locals())
        self.rh.handle_result(key, value)

    def set_limit(self, key: str, limit_function: Callable[[_Limit], _Limit]) -> None:
        if key in self.limits:
            logger.warning("Overwritting limit funtion for '%(key)s'", locals())

        self.limits[key] = limit_function

    def limit(self, key: str, value: _Limit) -> _Limit:
        try:
            value = self.limits[key](value)
        except KeyError:
            pass
        except Exception:
            logger.warning("Could not apply limit to '%(key)s'", locals())

        return value

    def get_process_count(self) -> int:
        return self.ncpus

    def get_chunk_size(self) -> int:
        return self.chunk_size


def _steps(controller: ProcessController, stage: str, items: Collection[_Item]) -> Iterator[_Item]:
    """Report each completed grain or detector frame to the reconstruction controller."""
    controller.start(stage, len(items))
    for completed, item in enumerate(items, start=1):
        yield item
        controller.update(completed)
    controller.finish(stage)


class _NullProgressObserver:
    def start(self, name: str, count: int) -> None:
        pass

    def update(self, value: int) -> None:
        pass

    def finish(self) -> None:
        pass


class _ProgressBarObserver:
    def start(self, name: str, count: int) -> None:
        from progressbar import ProgressBar, Percentage, Bar

        self.pbar = ProgressBar(widgets=[name, Percentage(), Bar()], maxval=count)
        self.pbar.start()

    def update(self, value: int) -> None:
        self.pbar.update(value)

    def finish(self) -> None:
        self.pbar.finish()


class _ForgetfulResultHandler:
    def handle_result(self, key: str, value: object) -> None:
        pass


class _SavingResultHandler:
    """Accumulate stage results and save the compressed archive on release."""

    def __init__(self, filename: str | os.PathLike[str]) -> None:
        self.filename = filename
        self.arrays: dict[str, Any] = {}

    def handle_result(self, key: str, value: object) -> None:
        self.arrays[key] = value

    def __del__(self) -> None:
        logger.debug("Writing arrays in %s", self.filename)
        try:
            with open(self.filename, "wb") as out:
                np.savez_compressed(out, **self.arrays)
        except OSError:
            logger.error("Failed to write %s", self.filename)


class _CheckingResultHandler:
    """Compare available samples to a stored archive, reporting partial and full matches."""

    def __init__(self, filename: str | os.PathLike[str]) -> None:
        logger.info("Loading reference results from '%s'", filename)
        self.reference_results = np.load(filename)

    def handle_result(self, key: str, value: Any) -> None:
        if key in ('experiment', 'image_stack'):
            return
        try:
            reference = self.reference_results[key]
            if key == 'confidence':
                reference, value = reference.T, value.T
            length = min(len(reference), len(value))
            if not np.allclose(value[:length], reference[:length]):
                logger.warning("'%s': FAIL", key)
            elif len(value) > length:
                logger.warning("'%s': PARTIAL PASS", key)
            else:
                logger.info("'%s': FULL PASS", key)
        except KeyError:
            logger.warning("'%s': No reference result.", key)
        except Exception as exc:
            logger.error("%s: Failure trying to check the results.\n%s", key, exc)


# Historical constructor names used by near-field scripts.
null_progress_observer = _NullProgressObserver
progressbar_progress_observer = _ProgressBarObserver
forgetful_result_handler = _ForgetfulResultHandler
saving_result_handler = _SavingResultHandler
checking_result_handler = _CheckingResultHandler


@numba.njit(inline='always')
def _detector_pixel(
    point: np.ndarray, base: np.ndarray, inv_deltas: np.ndarray, clip_vals: np.ndarray,
) -> tuple[int, int]:
    """Bin a detector position, rejecting off-panel and nonfinite coordinates."""
    x = np.floor((point[0] - base[0]) * inv_deltas[0])
    y = np.floor((point[1] - base[1]) * inv_deltas[1])
    return (int(x), int(y)) if 0 <= x < clip_vals[0] and 0 <= y < clip_vals[1] else (-1, -1)


@numba.njit(nogil=True, cache=True)
def _quant_and_clip_confidence(
    coords: np.ndarray, angles: np.ndarray, image: np.ndarray, base: np.ndarray,
    inv_deltas: np.ndarray, clip_vals: np.ndarray, bsp: Sequence[float] | np.ndarray, packed: bool = False,
) -> float:
    """Fraction of predicted spots hitting a nonzero pixel, excluding the beam stop.

    XY bounds apply to detector columns and rows. Omega and its bin width
    are in radians. The beam stop is specified by its center and height in mm.
    """
    in_sensor = matches = 0
    for i in range(len(coords)):
        if np.abs(coords[i, 1] - bsp[0]) < bsp[1] / 2.0:
            continue
        x, y = _detector_pixel(coords[i], base, inv_deltas, clip_vals)
        column = x // 8 if packed else x
        if x < 0 or y >= image.shape[1] or column >= image.shape[2]:
            continue
        frame = np.floor((angles[i] - base[2]) * inv_deltas[2])
        if not 0 <= frame < len(image):
            continue
        z = int(frame)
        in_sensor += 1
        value = image[z, y, column]
        if packed:
            value = int(value) & (128 >> (x % 8))
        if value:
            matches += 1

    return 0 if in_sensor == 0 else float(matches) / float(in_sensor)



def _cached_stack(path: str | os.PathLike[str], key: str | None, build: Callable[[], np.ndarray]) -> np.ndarray:
    """Keep the public NPY readable and bind its contents to the acquisition that produced it."""
    path = os.fspath(path)
    if not path.endswith('.npy'):
        path += '.npy'
    stamp = path + '.meta.npz'
    saved = load_array_cache(stamp, key)
    if saved is not None:
        try:
            stack = np.load(path, mmap_mode='r', allow_pickle=False)
            if isinstance(stack, np.ndarray) and fingerprint({}, arrays=(stack,)) == saved.get('digest'):
                return stack
        except (OSError, ValueError, EOFError):
            pass
    stack = build()
    with staged_results(path) as (temporary,):
        np.save(temporary, stack)
    if key is not None:
        save_array_cache(stamp, key, digest=fingerprint({}, arrays=(stack,)))
    return stack


def get_simulate_diffractions(
    grain_params: Collection[np.ndarray], experiment: NearFieldExperiment,
    cache_file: str | os.PathLike[str] = 'gold_cubes.npy', controller: ProcessController | None = None,
) -> np.ndarray:
    """Load a cached bit-packed image stack or simulate it from the grain parameters."""
    if controller is None:
        controller = ProcessController()
    ex = experiment
    planes = ex.plane_data
    distortion = ex.distortion
    # External distortion callbacks can depend on state outside the experiment.
    builtin = type(distortion).__module__.startswith('hexrd.core.distortion.')
    key = None if distortion is not None and not builtin else fingerprint(
        (ex.nframes, ex.nrows, ex.ncols, ex.chi, ex.ome_range, ex.ome_period, planes.wavelength,
         getattr(distortion, 'maptype', None), getattr(distortion, 'params', None)),
        arrays=(xrdutil._fetch_hkls_from_planedata(planes), planes.latVecOps['B'], ex.rMat_d,
                ex.tVec_d, ex.tVec_s, ex.beam_vector, ex.eta_vector, ex.base, ex.inv_deltas, ex.clip_vals,
                *grain_params),
        files=(__file__, getfile(xrdutil.rotation_series_angles), getfile(_project_on_detector_plane),
               rotations.__file__, xfcapi.__file__, xfcapi.cpp_transforms.__file__, xfcapi.transforms_c_api.__file__,
               *((getfile(type(distortion)),) if builtin else ())),
        packages=('numpy', 'scipy', 'numba'))
    image_stack = _cached_stack(cache_file, key, lambda: simulate_diffractions(grain_params, experiment, controller))
    controller.handle_result('image_stack', image_stack)
    return image_stack


def simulate_diffractions(
    grain_params: Collection[np.ndarray], experiment: NearFieldExperiment, controller: ProcessController,
) -> np.ndarray:
    """Forward simulate a bit-packed stack of detector frames for the supplied grains."""
    image_stack = np.zeros(
        (experiment.nframes, experiment.nrows, (experiment.ncols + 7) // 8), dtype=np.uint8,
    )
    plane_data = experiment.plane_data
    hkls = xrdutil._fetch_hkls_from_planedata(plane_data)
    bmat, wavelength = plane_data.latVecOps['B'], plane_data.wavelength
    distort = _inverse_distortion(experiment)
    for grain in _steps(controller, 'simulate diffractions', grain_params):
        rotation = xfcapi.make_rmat_of_expmap(grain[:3])
        translation = np.ascontiguousarray(grain[3:6])
        angles, _ = xrdutil.rotation_series_angles(
            hkls, bmat, rotation, np.ascontiguousarray(grain[6:12]), wavelength,
            experiment.chi, experiment.beam_vector, [(-np.pi, np.pi)], experiment.ome_range,
            experiment.eta_vector,
        )
        if len(angles):
            angles[:, 2] = rotations.mapAngle(angles[:, 2], experiment.ome_period)
            xy, _, valid = _project_on_detector_plane(
                angles, experiment.rMat_d, rotation, experiment.chi, experiment.tVec_d,
                translation, experiment.tVec_s, beamVec=experiment.beam_vector, etaVec=experiment.eta_vector,
            )
            if distort is not None:
                xy = distort(xy)
            _write_pixels(xy, angles[valid, 2], image_stack, experiment.base,
                          experiment.inv_deltas, experiment.clip_vals)
    return image_stack


def get_dilated_image_stack(
    image_stack: np.ndarray, experiment: _DilationParameters, controller: ProcessController,
    cache_file: str | os.PathLike[str] = 'gold_cubes_dilated.npy',
) -> np.ndarray:
    key = fingerprint((experiment.row_dilation, experiment.col_dilation), arrays=(image_stack,),
                      files=(__file__,), packages=('scikit-image', 'scipy', 'numpy'))
    return _cached_stack(cache_file, key, lambda: dilate_image_stack(image_stack, experiment, controller))


def dilate_image_stack(
    image_stack: np.ndarray, experiment: _DilationParameters, controller: ProcessController,
) -> np.ndarray:
    """Dilate each bit-packed detector frame using the configured row and column radii."""
    dilation_shape = np.ones(
        (2 * experiment.row_dilation + 1, 2 * experiment.col_dilation + 1),
        dtype=np.uint8,
    )
    image_stack_dilated = np.empty_like(image_stack)
    dilated = np.empty((image_stack.shape[-2], image_stack.shape[-1] << 3), dtype=bool)
    for i_image in _steps(controller, 'dilate image_stack', range(len(image_stack))):
        to_dilate = np.unpackbits(image_stack[i_image], axis=-1)
        ski_dilation(to_dilate, dilation_shape, out=dilated)
        image_stack_dilated[i_image] = np.packbits(dilated, axis=-1)
    return image_stack_dilated


@numba.njit(nogil=True, cache=True)
def _write_pixels(
    coords: np.ndarray, angles: np.ndarray, image: np.ndarray,
    base: np.ndarray, inv_deltas: np.ndarray, clip_vals: np.ndarray,
) -> None:
    for i in range(len(coords)):
        x, y = _detector_pixel(coords[i], base, inv_deltas, clip_vals)
        if x < 0:
            continue
        z = int(np.floor((angles[i] - base[2]) * inv_deltas[2]))
        if 0 <= z < len(image):
            image[z, y, x // 8] |= 1 << (7 - x % 8)


def get_offset_size(n_coords: int) -> tuple[int, int]:
    if not USE_MPI:
        return 0, n_coords
    start = rank * n_coords // world_size
    return start, (rank + 1) * n_coords // world_size - start


def gather_confidence(controller: ProcessController, confidence: np.ndarray, n_grains: int, n_coords: int) -> np.ndarray:
    counts = np.diff(np.arange(world_size + 1) * n_coords // world_size) * n_grains
    gathered = np.empty((n_coords, n_grains)) if rank == 0 else None
    if rank == 0:
        controller.start('gather_confidence', 1)
    comm.Gatherv(np.ascontiguousarray(confidence.T), (gathered, counts), root=0)
    if gathered is not None:
        controller.finish('gather_confidence')
        confidence = gathered.T
        controller.handle_result("confidence", confidence)
    return confidence


def test_orientations(
    image_stack: np.ndarray, experiment: NearFieldExperiment, test_crds: np.ndarray,
    controller: ProcessController,
    multiprocessing_start_method: str = 'fork' if hasattr(os, 'fork') else 'spawn',
) -> np.ndarray:
    """Score dense or MSB-first packed frames. MPI root returns all voxels, other ranks their own columns."""
    shape = (experiment.nframes, experiment.nrows, experiment.ncols)
    if image_stack.shape != shape and not (
            image_stack.dtype == np.uint8 and image_stack.shape == (*shape[:2], (shape[2] + 7) // 8)):
        raise ValueError(f'Expected near-field image stack {shape} or its bit-packed uint8 equivalent')
    if image_stack.dtype.kind not in 'biuf' or (image_stack.dtype.kind == 'f' and not np.isfinite(image_stack).all()):
        raise ValueError('Near-field images must contain finite real intensities')
    if image_stack.dtype.kind == 'f' or not image_stack.dtype.isnative:
        image_stack = image_stack != 0
    n_grains = experiment.n_grains
    chunk_size = controller.get_chunk_size()
    ncpus = controller.get_process_count()
    if chunk_size < 1 or ncpus < 1:
        raise ValueError('Near-field chunk size and worker count must be positive')
    test_crds = np.asarray(test_crds, dtype=float)
    if test_crds.ndim != 2 or test_crds.shape[1] != 3 or not np.isfinite(test_crds).all():
        raise ValueError('Voxel coordinates must be finite (x, y, z) rows')
    n_coords = controller.limit('coords', len(test_crds))
    if not 0 <= n_coords <= len(test_crds):
        raise ValueError('Coordinate limit must be between zero and the number of voxels')
    all_angles = evaluate_diffraction_angles(experiment, controller)

    # Reuse per-grain geometry at every candidate voxel.
    subprocess = 'precompute gVec_cs'
    controller.start(subprocess, len(all_angles))
    precomp = []
    rotations_c = np.asarray(experiment.rMat_c).reshape(-1, 3, 3)
    if len(rotations_c) != n_grains:
        raise ValueError('Trial orientation count must match the number of crystal rotations')
    for i, angs in enumerate(all_angles):
        rmat_ss = xfcapi.make_sample_rmat(experiment.chi, angs[:, 2])
        gvec_cs = xfcapi.angles_to_gvec(angs, experiment.beam_vector, experiment.eta_vector,
                                        experiment.chi, rotations_c[i])
        precomp.append((gvec_cs, rmat_ss))
    controller.finish(subprocess)

    # Divide coords by ranks
    (offset, size) = get_offset_size(n_coords)

    chunks = range(offset, offset + size, chunk_size)
    intervals = ((start, min(start + chunk_size, chunks.stop)) for start in chunks)

    subprocess = 'grand_loop'
    controller.start(subprocess, n_coords)
    finished = 0
    ncpus = min(ncpus, len(chunks))

    logger.info(f'For {rank=}, {offset=}, {size=}, {chunks=}, {len(chunks)=}, {ncpus=}')

    logger.info('Checking confidence for %d coords, %d grains.', n_coords, n_grains)
    confidence = np.empty((n_grains, size))
    state: _LoopState = (chunk_size, image_stack, all_angles, precomp, test_crds[:n_coords], experiment)
    results: Iterator[tuple[slice, np.ndarray]]
    with contextlib.ExitStack() as workers:
        if ncpus > 1:
            logger.info('Running multiprocess %d processes (%s)', ncpus, multiprocessing_start_method)
            pool = workers.enter_context(grand_loop_pool(ncpus, state, multiprocessing_start_method))
            results = pool.imap_unordered(multiproc_inner_loop, intervals)
        else:
            logger.info('Running in a single process')
            results = (_grand_loop_inner(*state[1:], start=start, stop=stop)
                       for start, stop in intervals)
        for rslice, values in results:
            confidence[:, rslice.start - offset:rslice.stop - offset] = values
            finished += values.shape[1]
            controller.update(finished)

    controller.finish(subprocess)

    if USE_MPI:
        return gather_confidence(controller, confidence, n_grains, n_coords)
    controller.handle_result("confidence", confidence)
    return confidence


def evaluate_diffraction_angles(
    experiment: NearFieldExperiment, controller: ProcessController | None = None,
) -> list[np.ndarray]:
    """Predict Bragg angles before applying the detector bounds at each voxel."""
    if controller is None:
        controller = ProcessController()
    all_angles = []
    planes = experiment.plane_data
    hkls = xrdutil._fetch_hkls_from_planedata(planes)
    for rotation in _steps(controller, 'evaluate diffraction angles', np.asarray(experiment.rMat_c).reshape(-1, 3, 3)):
        angles, _ = xrdutil.rotation_series_angles(
            hkls, planes.latVecOps['B'], rotation, np.array([1., 1., 1., 0., 0., 0.]),
            planes.wavelength, experiment.chi, experiment.beam_vector,
            [(-np.pi, np.pi)], experiment.ome_range, experiment.eta_vector)
        angles[:, 2] = rotations.mapAngle(angles[:, 2], experiment.ome_period)
        all_angles.append(angles)
    return all_angles


def _inverse_distortion(experiment: NearFieldExperiment) -> Callable[[np.ndarray], np.ndarray] | None:
    distortion = experiment.distortion
    if isinstance(distortion, tuple):
        function, parameters = distortion
        return lambda xy: function(xy, parameters, invert=True)
    return None if distortion is None else distortion.apply_inverse


def _grand_loop_inner(
    image_stack: np.ndarray, angles: Sequence[np.ndarray],
    precomp: Sequence[tuple[np.ndarray, np.ndarray]], coords: np.ndarray,
    experiment: NearFieldExperiment, start: int = 0, stop: int | None = None,
) -> tuple[slice, np.ndarray]:
    """Score each trial grain at the voxel coordinates in [start, stop)."""
    stop = len(coords) if stop is None else min(len(coords), stop)
    confidence = np.zeros((len(angles), stop - start))
    distort = _inverse_distortion(experiment)
    rotations_c = np.asarray(experiment.rMat_c).reshape(-1, 3, 3)
    packed = image_stack.shape[2] != experiment.ncols
    for grain, (gvecs, sample_rotations) in enumerate(precomp):
        omegas = angles[grain][:, 2]
        for column, coordinate in enumerate(coords[start:stop]):
            xy = xfcapi.gvec_to_xy(gvecs, experiment.rMat_d, sample_rotations,
                                   rotations_c[grain], experiment.tVec_d, experiment.tVec_s,
                                   coordinate, beam_vec=experiment.beam_vector)
            if distort is not None:
                xy = distort(xy)
            confidence[grain, column] = _quant_and_clip_confidence(
                xy, omegas, image_stack, experiment.base, experiment.inv_deltas,
                experiment.clip_vals, experiment.bsp, packed,
            )
    return slice(start, stop), confidence


def generate_test_grid(low: float, top: float, samples: int) -> np.ndarray:
    """generates a test grid of coordinates"""
    cvec_s = np.linspace(low, top, samples)
    Xs, Ys, Zs = np.meshgrid(cvec_s, cvec_s, cvec_s)
    return np.vstack([Xs.flatten(), Ys.flatten(), Zs.flatten()]).T


_LoopState = tuple[int, np.ndarray, Sequence[np.ndarray], Sequence[tuple[np.ndarray, np.ndarray]],
                   np.ndarray, NearFieldExperiment]
_mp_state: _LoopState


def multiproc_inner_loop(chunk: int | tuple[int, int]) -> tuple[slice, np.ndarray]:
    """Score the assigned voxel chunk in a worker."""
    chunk_size, images, angles, precomp, coords, experiment = _mp_state
    if isinstance(chunk, tuple):
        start, stop = chunk
    else:
        offset, size = get_offset_size(len(coords))
        start, stop = chunk, min(offset + size, chunk + chunk_size)
    return _grand_loop_inner(images, angles, precomp, coords, experiment, start=start, stop=stop)


def _set_worker_state(state: _LoopState) -> None:
    global _mp_state
    _mp_state = state


def worker_init(id_state: str, id_exp: str) -> None:
    """Open shared voxel and image arrays in a spawned worker."""
    import joblib

    _set_worker_state((*joblib.load(id_state, mmap_mode='c'), joblib.load(id_exp)))


@contextlib.contextmanager
def grand_loop_pool(ncpus: int, state: _LoopState, start_method: str | None = None) -> Iterator[Pool]:
    """Share the image stack by inheritance on fork and by memory mapping on spawn."""
    context = multiprocessing.get_context(start_method)
    if context.get_start_method() == 'fork':
        with context.Pool(ncpus, _set_worker_state, (state,)) as pool:
            yield pool
    else:
        import joblib

        with tempfile.TemporaryDirectory(suffix='-nf-grand-loop') as directory:
            data = joblib.dump(state[:-1], os.path.join(directory, 'data'))[0]
            experiment = joblib.dump(state[-1], os.path.join(directory, 'experiment.gz'))[0]
            with context.Pool(ncpus, worker_init, (data, experiment)) as pool:
                yield pool


# %% Test Grid Generation


def _voxel_grid(
    x: np.ndarray, z: np.ndarray, v_bnds: Sequence[float], spacing: float,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    low, high = v_bnds
    y = [low] if low == high else np.arange(low + spacing / 2, high, spacing)
    xs, ys, zs = np.meshgrid(x, y, z)
    points = np.vstack((xs.ravel(), ys.ravel(), zs.ravel())).T
    return points, len(points), xs, ys, zs


def gen_nf_test_grid(
    cross_sectional_dim: float, v_bnds: Sequence[float], voxel_spacing: float,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    half = cross_sectional_dim / 2
    axis = np.arange(-half + voxel_spacing / 2, half, voxel_spacing)
    return _voxel_grid(axis, axis, v_bnds, voxel_spacing)


def gen_nf_test_grid_tomo(
    x_dim_pnts: int, z_dim_pnts: int, v_bnds: Sequence[float], voxel_spacing: float,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    x = (np.arange(x_dim_pnts) - x_dim_pnts / 2) * voxel_spacing
    z = (np.arange(z_dim_pnts) - z_dim_pnts / 2) * voxel_spacing
    return _voxel_grid(x, z, v_bnds, voxel_spacing)


def gen_nf_cleaned_image_stack(
    data_folder: str, img_nums: Sequence[int], dark: float | np.ndarray, nrows: int, ncols: int,
    process_type: str = 'gaussian', process_args: Sequence[float] = (4.5, 5),
    threshold: float = 1.5, ome_dilation_iter: int = 1, stem: str = 'nf_',
    num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    stack = np.empty((len(img_nums), nrows, ncols), dtype=bool)
    if np.ndim(dark) and np.shape(dark) != (nrows, ncols):
        raise ValueError('Dark image shape must match the detector')
    first, second = process_args[:2]
    for slot, frame in zip(stack, numbered_images(data_folder, img_nums, stem, num_digits, ext)):
        if frame.shape != (nrows, ncols):
            raise ValueError('Frame shape must match the dark image')
        corrected = np.subtract(frame, dark, dtype=float)
        if process_type == 'gaussian':
            smooth = filters.gaussian(corrected, sigma=first)
            closed = img.grey_closing(smooth, size=(int(second), int(second)))
            slot[:] = img.binary_fill_holes(closed > threshold)
        else:
            mask = corrected > threshold
            if first:
                mask = img.binary_erosion(mask, iterations=int(first))
            slot[:] = img.binary_dilation(mask, iterations=int(second)) if second else mask
    return img.binary_dilation(stack, iterations=ome_dilation_iter) if ome_dilation_iter else stack


def process_raw_confidence(
    raw_confidence: np.ndarray, vol_shape: Sequence[int] | None = None,
    id_remap: Sequence[int] | np.ndarray | None = None, min_thresh: float = 0.0,
    *, allow_ties: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return grain IDs and peak confidence at each voxel.

    Scores at or below the threshold and ties between distinct grain IDs get
    label -1. Multiple trials for one ID can tie. With ``allow_ties=True``
    input order breaks ties between grains, as in historical exports.
    """
    logger.info('Compiling confidence map...')
    if raw_confidence.ndim != 2 or not len(raw_confidence) or not np.isfinite(raw_confidence).all():
        raise ValueError('Expected finite confidence values with shape (trial orientations, voxels)')
    if not np.isfinite(min_thresh):
        raise ValueError('The minimum confidence threshold must be finite')
    ids = np.arange(len(raw_confidence)) if id_remap is None else np.asarray(id_remap)
    if (ids.shape != (len(raw_confidence),) or ids.dtype.kind not in 'iu'
            or np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max)):
        raise ValueError('id_remap must supply an integer grain ID for every trial orientation')
    winners = raw_confidence.argmax(axis=0)
    confidence = raw_confidence[winners, np.arange(len(winners))]
    grains = ids.astype(np.int64, copy=False)[winners]
    unassigned = confidence <= min_thresh
    if not allow_ties:
        for grain_id, scores in zip(ids, raw_confidence):
            unassigned |= (scores == confidence) & (grain_id != grains)
    grains[unassigned] = -1
    if vol_shape is not None:
        return grains.reshape(vol_shape), confidence.reshape(vol_shape)
    return grains, confidence


class _OptionalMap(TypedDict, total=False):
    id_remap: np.ndarray


def save_raw_confidence(
    save_dir: str, save_stem: str, raw_confidence: np.ndarray, id_remap: np.ndarray | None = None,
) -> None:
    logger.info('Saving raw confidence...')
    extra: _OptionalMap = {} if id_remap is None else {'id_remap': id_remap}
    np.savez(save_dir + save_stem + '_raw_confidence.npz', raw_confidence=raw_confidence, **extra)


def save_nf_data(
    save_dir: str, save_stem: str, grain_map: np.ndarray, confidence_map: np.ndarray,
    Xs: np.ndarray, Ys: np.ndarray, Zs: np.ndarray, ori_list: np.ndarray,
    id_remap: np.ndarray | None = None,
) -> None:
    logger.info('Saving grain map data...')
    extra: _OptionalMap = {} if id_remap is None else {'id_remap': id_remap}
    np.savez(save_dir + save_stem + '_grain_map_data.npz', grain_map=grain_map,
             confidence_map=confidence_map, Xs=Xs, Ys=Ys, Zs=Zs, ori_list=ori_list, **extra)


def scan_detector_parm(
    image_stack: np.ndarray, experiment: NearFieldExperiment, test_crds: np.ndarray,
    controller: ProcessController, parm_to_opt: int, parm_range: Sequence[float] | np.ndarray,
    slice_shape: Sequence[int], ang: str = 'deg',
) -> tuple[np.ndarray, np.ndarray]:
    """Scan detector distance, translation, tilt or omega offset and return confidence maps."""
    low, high, intervals = parm_range[:3]
    parm_vector = np.arange(low, high + 1e-6, (high - low) / intervals)
    if parm_to_opt > 2 and ang == 'deg':
        parm_vector = parm_vector * np.pi / 180.0

    tilt = np.array(experiment.detector_params[:3], dtype=float)
    translation = experiment.tVec_d.copy()
    # Each trial applies the offset to the original angular bounds.
    ome_range, ome_period = experiment.ome_range, experiment.ome_period
    ome_edges = experiment.ome_edges.copy()
    trial_data = np.zeros((len(parm_vector), slice_shape[0], slice_shape[1]))
    for i, value in enumerate(parm_vector):
        logger.info('cycle %d of %d', i + 1, len(parm_vector))
        if parm_to_opt in (0, 1, 2):  # distance, X center, Y center
            translation[(2, 0, 1)[int(parm_to_opt)]] = value
        elif parm_to_opt in (3, 4, 5):  # detector tilts
            tilt[int(parm_to_opt) - 3] = value
        experiment.rMat_d = xfcapi.make_detector_rmat(tilt)
        experiment.tVec_d = translation
        if parm_to_opt == 6:
            experiment.ome_range = [(ome_range[0][0] - value, ome_range[0][1] - value)]
            experiment.ome_period = (ome_period[0] - value, ome_period[1] - value)
            experiment.ome_edges = ome_edges - value
            experiment.base[2] = experiment.ome_edges[0]
        conf = test_orientations(image_stack, experiment, test_crds, controller)
        trial_data[i] = np.max(conf, axis=0).reshape(slice_shape)
    return trial_data, parm_vector


def plot_ori_map(
    grain_map: np.ndarray, confidence_map: np.ndarray, exp_maps: np.ndarray, layer_no: int,
    mat: material.Material, id_remap: Sequence[int] | np.ndarray | None = None,
) -> None:

    """Overlay the layer's confidence on grain colors for the sample Y direction."""
    grains_plot = np.squeeze(grain_map[layer_no])
    conf_plot = np.squeeze(confidence_map[layer_no])
    rgb_image = np.zeros((*grains_plot.shape, 4), dtype='float32')
    rgb_image[:, :, 3] = 1.0
    for i, orientation in enumerate(exp_maps):
        mask = grains_plot == (i if id_remap is None else id_remap[i])
        # Historical maps leave grains represented exclusively on row zero black.
        if np.any(mask[1:]):
            rotation = rotations.rotMatOfExpMap(orientation)
            color = mat.unitcell.color_orientations(rotation, ref_dir=np.array([0., 1., 0.]))
            rgb_image[mask, :3] = color[0]
    plt.figure()
    plt.imshow(rgb_image, interpolation='none')
    plt.title('Layer %d Grain Map' % layer_no)
    plt.imshow(conf_plot, vmin=0., vmax=1., interpolation='none', cmap='gray', alpha=0.5)
    plt.title('Layer %d Confidence Map' % layer_no)
    plt.show()


def build_controller(
    check: str | os.PathLike[str] | None = None, generate: str | os.PathLike[str] | None = None,
    ncpus: int = 2, chunk_size: int = 10, limit: int | None = None,
) -> ProcessController:
    progress_handler: ProgressObserver
    result_handler: ResultHandler
    try:
        import progressbar

        progress_handler = progressbar_progress_observer()
    except ImportError:
        progress_handler = null_progress_observer()

    if check is not None:
        if generate is not None:
            logger.warning(
                "generating and checking can not happen at the same time, "
                + "going with checking"
            )

        result_handler = checking_result_handler(check)
    elif generate is not None:
        result_handler = saving_result_handler(generate)
    else:
        result_handler = forgetful_result_handler()

    controller = ProcessController(
        result_handler, progress_handler, ncpus=ncpus, chunk_size=chunk_size
    )
    if limit is not None:
        controller.set_limit('coords', lambda x: min(x, limit))

    return controller
