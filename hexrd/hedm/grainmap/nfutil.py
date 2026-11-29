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
from collections.abc import Callable, Iterator, Sequence
from multiprocessing.pool import Pool
from typing import Any, Protocol, TypedDict, TypeVar
import socket
import copy

from hexrd.core import constants, material
from hexrd.core import rotations
from hexrd.core.transforms import xfcapi
from hexrd.hed.xrdutil import _project_on_detector_plane
from hexrd.hedm import xrdutil
from hexrd.hedm.grainmap.volume import output_grain_map as output_grain_map
from hexrd.hedm.grainmap.experiment import (
    NearFieldExperiment, load_instrument as load_instrument,
    load_near_field_experiment as gen_trial_exp_data,
)

from skimage.morphology import dilation as ski_dilation

import matplotlib.pyplot as plt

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


# Import of image loading, this should probably be done properly with preprocessed frame-cache binaries

import scipy.ndimage as img
import skimage.filters as filters

from hexrd.hedm.grainmap.tomoutil import numbered_images


beam = constants.beam_vec
Z_l = constants.lab_z
vInv_ref = constants.identity_6x1


# ==============================================================================
# %% SOME SCAFFOLDING
# ==============================================================================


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

    # progress handling -------------------------------------------------------

    def start(self, name: str, count: int) -> None:
        self.po.start(name, count)
        t = timeit.default_timer()
        self.timing.append((name, count, t))

    def finish(self, name: str) -> None:
        t = timeit.default_timer()
        self.po.finish()
        entry = self.timing.pop()
        assert name == entry[0]
        total = t - entry[2]
        per_item = f" ({total / entry[1]:8.6f}s per item)" if entry[1] else ""
        logger.info(f"{entry[0]} took {total:8.3f}s{per_item}.")

    def update(self, value: int) -> None:
        self.po.update(value)

    # result handler ----------------------------------------------------------

    def handle_result(self, key: str, value: object) -> None:
        logger.debug("handle_result (%(key)s)", locals())
        self.rh.handle_result(key, value)

    # value limitting ---------------------------------------------------------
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

    # configuration  ----------------------------------------------------------

    def get_process_count(self) -> int:
        return self.ncpus

    def get_chunk_size(self) -> int:
        return self.chunk_size


def null_progress_observer() -> ProgressObserver:
    class NullProgressObserver:
        def start(self, name: str, count: int) -> None:
            pass

        def update(self, value: int) -> None:
            pass

        def finish(self) -> None:
            pass

    return NullProgressObserver()


def progressbar_progress_observer() -> ProgressObserver:

    class ProgressBarProgressObserver:
        def start(self, name: str, count: int) -> None:
            from progressbar import ProgressBar, Percentage, Bar

            self.pbar = ProgressBar(widgets=[name, Percentage(), Bar()], maxval=count)
            self.pbar.start()

        def update(self, value: int) -> None:
            self.pbar.update(value)

        def finish(self) -> None:
            self.pbar.finish()

    return ProgressBarProgressObserver()


def forgetful_result_handler() -> ResultHandler:
    class ForgetfulResultHandler:
        def handle_result(self, key: str, value: object) -> None:
            pass  # do nothing

    return ForgetfulResultHandler()


def saving_result_handler(filename: str | os.PathLike[str]) -> ResultHandler:
    """returns a result handler that saves the resulting arrays into a file
    with name filename"""

    class SavingResultHandler:
        def __init__(self, file_name: str | os.PathLike[str]) -> None:
            self.filename = file_name
            self.arrays: dict[str, Any] = {}

        def handle_result(self, key: str, value: object) -> None:
            self.arrays[key] = value

        def __del__(self) -> None:
            logger.debug("Writing arrays in %(filename)s", self.__dict__)
            try:
                np.savez_compressed(open(self.filename, "wb"), **self.arrays)
            except IOError:
                logger.error("Failed to write %(filename)s", self.__dict__)

    return SavingResultHandler(filename)


def checking_result_handler(filename: str | os.PathLike[str]) -> ResultHandler:
    """returns a return handler that checks the results against a
    reference file.

    The Check will consider a FAIL either a result not present in the
    reference file (saved as a numpy savez or savez_compressed) or a
    result that differs. It will consider a PARTIAL PASS if the
    reference file has a shorter result, but the existing results
    match. A FULL PASS will happen when all existing results match

    """

    class CheckingResultHandler:
        def __init__(self, reference_file: str | os.PathLike[str]) -> None:
            """Checks the result against those save in 'reference_file'"""
            logger.info("Loading reference results from '%s'", reference_file)
            self.reference_results = np.load(open(reference_file, 'rb'))

        def handle_result(self, key: str, value: Any) -> None:
            if key in ['experiment', 'image_stack']:
                return  # ignore these

            try:
                reference = self.reference_results[key]
            except KeyError as e:
                logger.warning("%(key)s: %(e)s", locals())
                reference = None

            if reference is None:
                msg = "'{0}': No reference result."
                logger.warning(msg.format(key))

            try:
                if key == "confidence":
                    reference = reference.T
                    value = value.T

                check_len = min(len(reference), len(value))
                test_passed = np.allclose(value[:check_len], reference[:check_len])

                if not test_passed:
                    msg = "'{0}': FAIL"
                    logger.warning(msg.format(key))
                    lvl = logging.WARNING
                elif len(value) > check_len:
                    msg = "'{0}': PARTIAL PASS"
                    lvl = logging.WARNING
                else:
                    msg = "'{0}': FULL PASS"
                    lvl = logging.INFO
                logger.log(lvl, msg.format(key))
            except Exception as e:
                msg = "%(key)s: Failure trying to check the results.\n%(e)s"
                logger.error(msg, locals())

    return CheckingResultHandler(filename)


# =============================================================================
# %% OPTIMIZED BITS
# =============================================================================


# Some basic 3d algebra =======================================================
@numba.njit(nogil=True, cache=True)
def _v3_dot(a: np.ndarray, b: np.ndarray) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@numba.njit(nogil=True, cache=True)
def _m33_v3_multiply(m: np.ndarray, v: np.ndarray, dst: np.ndarray) -> np.ndarray:
    v0 = v[0]
    v1 = v[1]
    v2 = v[2]
    dst[0] = m[0, 0] * v0 + m[0, 1] * v1 + m[0, 2] * v2
    dst[1] = m[1, 0] * v0 + m[1, 1] * v1 + m[1, 2] * v2
    dst[2] = m[2, 0] * v0 + m[2, 1] * v1 + m[2, 2] * v2

    return dst


@numba.njit(nogil=True, cache=True)
def _v3_normalized(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    v0 = src[0]
    v1 = src[1]
    v2 = src[2]
    sqr_norm = v0 * v0 + v1 * v1 + v2 * v2
    inv_norm = 1.0 if sqr_norm == 0.0 else 1.0 / np.sqrt(sqr_norm)

    dst[0] = v0 * inv_norm
    dst[1] = v1 * inv_norm
    dst[2] = v2 * inv_norm

    return dst


@numba.njit(nogil=True, cache=True)
def _make_binary_rot_mat(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    v0 = src[0]
    v1 = src[1]
    v2 = src[2]

    dst[0, 0] = 2.0 * v0 * v0 - 1.0
    dst[0, 1] = 2.0 * v0 * v1
    dst[0, 2] = 2.0 * v0 * v2
    dst[1, 0] = 2.0 * v1 * v0
    dst[1, 1] = 2.0 * v1 * v1 - 1.0
    dst[1, 2] = 2.0 * v1 * v2
    dst[2, 0] = 2.0 * v2 * v0
    dst[2, 1] = 2.0 * v2 * v1
    dst[2, 2] = 2.0 * v2 * v2 - 1.0

    return dst


# code transcribed in numba from transforms module ============================


# This is equivalent to the transform module anglesToGVec, but written in
# numba. This should end in a module to share with other scripts
@numba.njit(nogil=True, cache=True)
def _anglesToGVec(angs: np.ndarray, rMat_ss: np.ndarray, rMat_c: np.ndarray) -> np.ndarray:
    """From a set of angles return them in crystal space"""
    result = np.empty_like(angs)
    for i in range(len(angs)):
        cx = np.cos(0.5 * angs[i, 0])
        sx = np.sin(0.5 * angs[i, 0])
        cy = np.cos(angs[i, 1])
        sy = np.sin(angs[i, 1])
        g0 = cx * cy
        g1 = cx * sy
        g2 = sx

        # with g being [cx*xy, cx*sy, sx]
        # result = dot(rMat_c, dot(rMat_ss[i], g))
        t0_0 = rMat_ss[i, 0, 0] * g0 + rMat_ss[i, 1, 0] * g1 + rMat_ss[i, 2, 0] * g2
        t0_1 = rMat_ss[i, 0, 1] * g0 + rMat_ss[i, 1, 1] * g1 + rMat_ss[i, 2, 1] * g2
        t0_2 = rMat_ss[i, 0, 2] * g0 + rMat_ss[i, 1, 2] * g1 + rMat_ss[i, 2, 2] * g2

        result[i, 0] = rMat_c[0, 0] * t0_0 + rMat_c[1, 0] * t0_1 + rMat_c[2, 0] * t0_2
        result[i, 1] = rMat_c[0, 1] * t0_0 + rMat_c[1, 1] * t0_1 + rMat_c[2, 1] * t0_2
        result[i, 2] = rMat_c[0, 2] * t0_0 + rMat_c[1, 2] * t0_1 + rMat_c[2, 2] * t0_2

    return result


# This is equivalent to the transform's module gvec_to_xy,
# but written in numba.
# As of now, it is not a good replacement as efficient allocation of the
# temporary arrays is not competitive with the stack allocation using in
# the C version of the code (WiP)


# tC varies per coord
# gvec_cs, rSm varies per grain
#
# gvec_cs
@numba.njit(nogil=True, cache=True)
def _gvec_to_detector_array(
    vG_sn: np.ndarray, rD: np.ndarray, rSn: np.ndarray, rC: np.ndarray,
    tD: np.ndarray, tS: np.ndarray, tC: np.ndarray,
) -> np.ndarray:
    """beamVec is the beam vector: (0, 0, -1) in this case"""
    ztol = xrdutil.epsf
    p3_l = np.empty((3,))
    tmp_vec = np.empty((3,))
    vG_l = np.empty((3,))
    tD_l = np.empty((3,))
    norm_vG_s = np.empty((3,))
    norm_beam = np.empty((3,))
    tZ_l = np.empty((3,))
    brMat = np.empty((3, 3))
    result = np.empty((len(rSn), 2))

    _v3_normalized(beam, norm_beam)
    _m33_v3_multiply(rD, Z_l, tZ_l)

    for i in range(len(rSn)):
        _m33_v3_multiply(rSn[i], tC, p3_l)
        p3_l += tS
        p3_minus_p1_l = tD - p3_l

        num = _v3_dot(tZ_l, p3_minus_p1_l)
        _v3_normalized(vG_sn[i], norm_vG_s)

        _m33_v3_multiply(rC, norm_vG_s, tmp_vec)
        _m33_v3_multiply(rSn[i], tmp_vec, vG_l)

        bDot = -_v3_dot(norm_beam, vG_l)

        if bDot < ztol or bDot > 1.0 - ztol:
            result[i, 0] = np.nan
            result[i, 1] = np.nan
            continue

        _make_binary_rot_mat(vG_l, brMat)
        _m33_v3_multiply(brMat, norm_beam, tD_l)
        denom = _v3_dot(tZ_l, tD_l)

        if denom < ztol:
            result[i, 0] = np.nan
            result[i, 1] = np.nan
            continue

        u = num / denom
        tmp_res = u * tD_l - p3_minus_p1_l
        result[i, 0] = _v3_dot(tmp_res, rD[:, 0])
        result[i, 1] = _v3_dot(tmp_res, rD[:, 1])

    return result


@numba.njit(nogil=True, cache=True)
def _quant_and_clip_confidence(
    coords: np.ndarray, angles: np.ndarray, image: np.ndarray, base: np.ndarray,
    inv_deltas: np.ndarray, clip_vals: np.ndarray, bsp: Sequence[float] | np.ndarray,
) -> float:
    """quantize and clip the parametric coordinates in coords + angles

    coords - (..., 2) array: input 2d parametric coordinates
    angles - (...) array: additional dimension for coordinates
    base   - (3,) array: base value for quantization (for each dimension)
    inv_deltas - (3,) array: inverse of the quantum size (for each dimension)
    clip_vals - (2,) array: clip size (only applied to coords dimensions)
    bsp - (2,) array: beam stop vertical position and width in mm

    clipping is performed on ranges [0, clip_vals[0]] for x and
    [0, clip_vals[1]] for y

    returns an array with the quantized coordinates, with coordinates
    falling outside the clip zone filtered out.

    """
    count = len(coords)

    in_sensor = 0
    matches = 0
    for i in range(count):
        xf = coords[i, 0]
        yf = coords[i, 1]

        # does not count intensity which is covered by the beamstop dcp 5.13.21
        if np.abs(yf - bsp[0]) < (bsp[1] / 2.0):
            continue

        xf = np.floor((xf - base[0]) * inv_deltas[0])
        if not xf >= 0.0:
            continue
        if not xf < clip_vals[0]:
            continue

        yf = np.floor((yf - base[1]) * inv_deltas[1])

        if not yf >= 0.0:
            continue
        if not yf < clip_vals[1]:
            continue

        zf = np.floor((angles[i] - base[2]) * inv_deltas[2])

        in_sensor += 1

        x, y, z = int(xf), int(yf), int(zf)

        if image[z, y, x]:
            matches += 1

    return 0 if in_sensor == 0 else float(matches) / float(in_sensor)


# ==============================================================================
# %% DIFFRACTION SIMULATION
# ==============================================================================


def get_simulate_diffractions(
    grain_params: np.ndarray, experiment: NearFieldExperiment, cache_file: str | os.PathLike[str] = 'gold_cubes.npy',
    controller: ProcessController | None = None,
) -> np.ndarray:
    """Load a cached bit-packed image stack or simulate it from the grain parameters."""
    if controller is None:
        controller = ProcessController()
    try:
        image_stack = np.load(cache_file, mmap_mode='r', allow_pickle=False)
    except Exception:
        image_stack = simulate_diffractions(
            grain_params, experiment, controller=controller
        )
        np.save(cache_file, image_stack)

    controller.handle_result('image_stack', image_stack)

    return image_stack


def simulate_diffractions(
    grain_params: np.ndarray, experiment: NearFieldExperiment, controller: ProcessController,
) -> np.ndarray:
    """actual forward simulation of the diffraction"""

    # use a packed array for the image_stack
    array_dims = (
        experiment.nframes,
        experiment.nrows,
        (experiment.ncols + 7) // 8,
    )
    image_stack = np.zeros(array_dims, dtype=np.uint8)

    count = len(grain_params)
    subprocess = 'simulate diffractions'

    rD = experiment.rMat_d
    chi = experiment.chi
    tD = experiment.tVec_d
    tS = experiment.tVec_s
    distortion = experiment.distortion

    eta_range = [
        (-np.pi, np.pi),
    ]
    ome_range = experiment.ome_range
    ome_period = experiment.ome_period

    full_hkls = xrdutil._fetch_hkls_from_planedata(experiment.plane_data)
    bMat = experiment.plane_data.latVecOps['B']
    wlen = experiment.plane_data.wavelength

    controller.start(subprocess, count)
    for i in range(count):
        rC = xfcapi.make_rmat_of_expmap(grain_params[i][0:3])
        tC = np.ascontiguousarray(grain_params[i][3:6])
        vInv_s = np.ascontiguousarray(grain_params[i][6:12])
        all_angs, _ = xrdutil.rotation_series_angles(
            full_hkls, bMat, rC, vInv_s, wlen, chi, beam, eta_range, ome_range,
        )
        if not len(all_angs):
            controller.update(i + 1)
            continue
        all_angs[:, 2] = rotations.mapAngle(all_angs[:, 2], ome_period)

        det_xy, _, valid = _project_on_detector_plane(
            all_angs, rD, rC, chi, tD, tC, tS, None if isinstance(distortion, tuple) else distortion,
        )
        if isinstance(distortion, tuple):
            function, parameters = distortion
            det_xy = function(det_xy, parameters, invert=True)
        _write_pixels(
            det_xy,
            all_angs[valid, 2],
            image_stack,
            experiment.base,
            experiment.inv_deltas,
            experiment.clip_vals,
        )

        controller.update(i + 1)

    controller.finish(subprocess)
    return image_stack


# ==============================================================================
# %% IMAGE DILATION
# ==============================================================================


def get_dilated_image_stack(
    image_stack: np.ndarray, experiment: _DilationParameters, controller: ProcessController,
    cache_file: str | os.PathLike[str] = 'gold_cubes_dilated.npy',
) -> np.ndarray:

    try:
        dilated_image_stack = np.load(cache_file, mmap_mode='r', allow_pickle=False)
    except Exception:
        dilated_image_stack = dilate_image_stack(image_stack, experiment, controller)
        np.save(cache_file, dilated_image_stack)

    return dilated_image_stack


def dilate_image_stack(
    image_stack: np.ndarray, experiment: _DilationParameters, controller: ProcessController,
) -> np.ndarray:
    """Dilate each bit-packed detector frame using the configured row and column radii."""
    subprocess = 'dilate image_stack'
    dilation_shape = np.ones(
        (2 * experiment.row_dilation + 1, 2 * experiment.col_dilation + 1),
        dtype=np.uint8,
    )
    image_stack_dilated = np.empty_like(image_stack)
    dilated = np.empty((image_stack.shape[-2], image_stack.shape[-1] << 3), dtype=bool)
    n_images = len(image_stack)
    controller.start(subprocess, n_images)
    for i_image in range(n_images):
        to_dilate = np.unpackbits(image_stack[i_image], axis=-1)
        ski_dilation(to_dilate, dilation_shape, out=dilated)
        image_stack_dilated[i_image] = np.packbits(dilated, axis=-1)
        controller.update(i_image + 1)
    controller.finish(subprocess)

    return image_stack_dilated


@numba.njit(nogil=True, cache=True)
def _write_pixels(
    coords: np.ndarray, angles: np.ndarray, image: np.ndarray,
    base: np.ndarray, inv_deltas: np.ndarray, clip_vals: np.ndarray,
) -> None:
    count = len(coords)
    for i in range(count):
        x = int(np.floor((coords[i, 0] - base[0]) * inv_deltas[0]))

        if x < 0 or x >= clip_vals[0]:
            continue

        y = int(np.floor((coords[i, 1] - base[1]) * inv_deltas[1]))

        if y < 0 or y >= clip_vals[1]:
            continue

        z = int(np.floor((angles[i] - base[2]) * inv_deltas[2]))

        if z < 0 or z >= len(image):
            continue
        x_byte = x // 8
        x_off = 7 - (x % 8)
        image[z, y, x_byte] |= 1 << x_off


def get_offset_size(n_coords: int) -> tuple[int, int]:
    offset = 0
    size = n_coords
    if USE_MPI:
        coords_per_rank = n_coords // world_size
        offset = rank * coords_per_rank

        size = coords_per_rank
        if rank == world_size - 1:
            size = n_coords - offset

    return (offset, size)


def gather_confidence(controller: ProcessController, confidence: np.ndarray, n_grains: int, n_coords: int) -> None:
    if rank == 0:
        global_confidence = np.empty(n_grains * n_coords, dtype=np.float64)
    else:
        global_confidence = None

    # Calculate the send buffer sizes
    coords_per_rank = n_coords // world_size
    send_counts = np.full(world_size, coords_per_rank * n_grains)
    send_counts[-1] = (n_coords - (coords_per_rank * (world_size - 1))) * n_grains

    if rank == 0:
        # Time how long it takes to perform the MPI gather
        controller.start('gather_confidence', 1)

    # Transpose so the data will be more easily re-shaped into its final shape
    # Must be flattened as well so the underlying data is modified...
    comm.Gatherv(confidence.T.flatten(), (global_confidence, send_counts), root=0)
    if rank == 0:
        controller.finish('gather_confidence')
        assert global_confidence is not None
        confidence = global_confidence.reshape(n_coords, n_grains).T
        controller.handle_result("confidence", confidence)


# ==============================================================================
# %% ORIENTATION TESTING
# ==============================================================================
def test_orientations(
    image_stack: np.ndarray, experiment: NearFieldExperiment, test_crds: np.ndarray,
    controller: ProcessController,
    multiprocessing_start_method: str = 'fork' if hasattr(os, 'fork') else 'spawn',
) -> np.ndarray:
    """Compute confidence for each trial grain at each voxel coordinate in mm."""
    n_grains = experiment.n_grains
    chunk_size = controller.get_chunk_size()
    ncpus = controller.get_process_count()

    all_angles = evaluate_diffraction_angles(experiment, controller)

    # generate coords =========================================================
    n_coords = controller.limit('coords', len(test_crds))

    # precompute per-grain stuff ==============================================
    # gVec_cs and rmat_ss can be precomputed, do so.
    subprocess = 'precompute gVec_cs'
    controller.start(subprocess, len(all_angles))
    precomp = []
    rotations_c = np.asarray(experiment.rMat_c).reshape(-1, 3, 3)
    for i, angs in enumerate(all_angles):
        rmat_ss = xfcapi.make_sample_rmat(experiment.chi, angs[:, 2])
        gvec_cs = _anglesToGVec(angs, rmat_ss, rotations_c[i])
        precomp.append((gvec_cs, rmat_ss))
    controller.finish(subprocess)

    # Divide coords by ranks
    (offset, size) = get_offset_size(n_coords)

    # grand loop ==============================================================
    # The near field simulation 'grand loop'. Where the bulk of computing is
    # performed. We are looking for a confidence matrix that has a n_grains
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

    # Now gather result to rank 0
    if USE_MPI:
        gather_confidence(controller, confidence, n_grains, n_coords)
    else:
        controller.handle_result("confidence", confidence)

    return confidence


def evaluate_diffraction_angles(
    experiment: NearFieldExperiment, controller: ProcessController | None = None,
) -> list[np.ndarray]:
    """Uses simulateGVecs to generate the angles used per each grain.
    returns a list containg one array per grain.

    experiment -- a bag of experiment values, including the grains specs
                  and other required parameters.
    """
    # extract required data from experiment
    exp_maps = experiment.exp_maps
    plane_data = experiment.plane_data
    detector_params = experiment.detector_params
    pixel_size = experiment.pixel_size
    ome_range = experiment.ome_range
    ome_period = experiment.ome_period

    panel_dims_expanded = [(-10, -10), (10, 10)]
    subprocess = 'evaluate diffraction angles'
    if controller is None:
        controller = ProcessController()
    controller.start(subprocess, len(exp_maps))
    all_angles = []
    ref_gparams = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    for i, exp_map in enumerate(exp_maps):
        gparams = np.hstack([exp_map, ref_gparams])
        sim_results = xrdutil.simulateGVecs(
            plane_data,
            detector_params,
            gparams,
            panel_dims=panel_dims_expanded,
            pixel_pitch=pixel_size,
            ome_range=ome_range,
            ome_period=ome_period,
            distortion=None,
        )
        all_angles.append(sim_results[2])
        controller.update(i + 1)
    controller.finish(subprocess)

    return all_angles


def _grand_loop_inner(
    image_stack: np.ndarray, angles: Sequence[np.ndarray],
    precomp: Sequence[tuple[np.ndarray, np.ndarray]], coords: np.ndarray,
    experiment: NearFieldExperiment, start: int = 0, stop: int | None = None,
) -> tuple[slice, np.ndarray]:
    """Score each trial grain at the voxel coordinates in [start, stop)."""
    stop = len(coords) if stop is None else min(len(coords), stop)
    confidence = np.zeros((len(angles), stop - start))
    distort: Callable[[np.ndarray], np.ndarray] | None = None
    if experiment.distortion is not None:
        if isinstance(experiment.distortion, tuple):
            function, parameters = experiment.distortion

            def distort(xy: np.ndarray) -> np.ndarray:
                return function(xy, parameters, invert=True)
        else:
            distort = experiment.distortion.apply_inverse

    rotations_c = np.asarray(experiment.rMat_c).reshape(-1, 3, 3)
    for grain, (gvecs, sample_rotations) in enumerate(precomp):
        omegas = angles[grain][:, 2]
        for column, coordinate in enumerate(coords[start:stop]):
            xy = xfcapi.gvec_to_xy(gvecs, experiment.rMat_d, sample_rotations,
                                   rotations_c[grain], experiment.tVec_d, experiment.tVec_s,
                                   coordinate)
            if distort is not None:
                xy = distort(xy)
            confidence[grain, column] = _quant_and_clip_confidence(
                xy, omegas, image_stack, experiment.base, experiment.inv_deltas,
                experiment.clip_vals, experiment.bsp,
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


def gen_nf_dark(
    data_folder: str, img_nums: Sequence[int], num_for_dark: int, nrows: int, ncols: int,
    dark_type: str = 'median', stem: str = 'nf_', num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    numbers = (img_nums[i] for i in range(num_for_dark))
    stack = np.empty((num_for_dark, nrows, ncols))
    for slot, frame in zip(stack, numbered_images(data_folder, numbers, stem, num_digits, ext)):
        slot[:] = frame
    if dark_type == 'median':
        return np.median(stack, axis=0, overwrite_input=True)
    if dark_type == 'min':
        return np.min(stack, axis=0)
    raise ValueError(f'Unknown dark image reduction {dark_type!r}')


def gen_nf_cleaned_image_stack(
    data_folder: str, img_nums: Sequence[int], dark: np.ndarray, nrows: int, ncols: int,
    process_type: str = 'gaussian', process_args: Sequence[float] = (4.5, 5),
    threshold: float = 1.5, ome_dilation_iter: int = 1, stem: str = 'nf_',
    num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    stack = np.empty((len(img_nums), nrows, ncols), dtype=bool)
    first, second = process_args[:2]
    for slot, frame in zip(stack, numbered_images(data_folder, img_nums, stem, num_digits, ext)):
        corrected = frame - dark
        if process_type == 'gaussian':
            smooth = filters.gaussian(corrected, sigma=first)
            closed = img.grey_closing(smooth, size=(int(second), int(second)))
            slot[:] = img.binary_fill_holes(closed > threshold)
        else:
            eroded = img.binary_erosion(corrected > threshold, iterations=int(first))
            slot[:] = img.binary_dilation(eroded, iterations=int(second))
    return img.binary_dilation(stack, iterations=ome_dilation_iter)


def process_raw_confidence(
    raw_confidence: np.ndarray, vol_shape: Sequence[int] | None = None,
    id_remap: Sequence[int] | np.ndarray | None = None, min_thresh: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    logger.info('Compiling confidence map...')
    confidence = np.max(raw_confidence, axis=0)
    grains = np.argmax(raw_confidence, axis=0)
    if vol_shape is not None:
        confidence, grains = confidence.reshape(vol_shape), grains.reshape(vol_shape)
    grains[confidence <= min_thresh] = -1
    if id_remap is not None:
        # Preserve the original remapping interval [0, largest indexed grain).
        last = grains.max()
        mask = (grains >= 0) & (grains < last)
        grains[mask] = np.asarray(id_remap)[grains[mask]]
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
    # 0-distance
    # 1-x center
    # 2-y center
    # 3-xtilt
    # 4-ytilt
    # 5-ztilt

    parm_vector = np.arange(
        parm_range[0],
        parm_range[1] + 1e-6,
        (parm_range[1] - parm_range[0]) / parm_range[2],
    )

    if parm_to_opt > 2 and ang == 'deg':
        parm_vector = parm_vector * np.pi / 180.0

    multiprocessing_start_method = 'fork' if hasattr(os, 'fork') else 'spawn'

    tilt = np.array(experiment.detector_params[:3], dtype=float)
    ome_range = copy.copy(experiment.ome_range)
    ome_period = copy.copy(experiment.ome_period)
    ome_edges = copy.copy(experiment.ome_edges)

    num_parm_pts = len(parm_vector)

    trial_data = np.zeros([num_parm_pts, slice_shape[0], slice_shape[1]])

    tmp_td = copy.copy(experiment.tVec_d)
    for jj in np.arange(num_parm_pts):
        logger.info(f'cycle {jj + 1} of {num_parm_pts}')

        if parm_to_opt in (0, 1, 2):  # distance, x center, y center
            tmp_td[(2, 0, 1)[int(parm_to_opt)]] = parm_vector[jj]
        elif parm_to_opt in (3, 4, 5):
            tilt[int(parm_to_opt) - 3] = parm_vector[jj]
        experiment.rMat_d = xfcapi.make_detector_rmat(tilt)
        experiment.tVec_d = tmp_td

        if parm_to_opt == 6:

            experiment.ome_range = [
                (
                    ome_range[0][0] - parm_vector[jj],
                    ome_range[0][1] - parm_vector[jj],
                )
            ]
            experiment.ome_period = (
                ome_period[0] - parm_vector[jj],
                ome_period[1] - parm_vector[jj],
            )
            experiment.ome_edges = np.array(ome_edges - parm_vector[jj])
            experiment.base[2] = experiment.ome_edges[0]

        conf = test_orientations(
            image_stack,
            experiment,
            test_crds,
            controller,
            multiprocessing_start_method,
        )

        trial_data[jj] = np.max(conf, axis=0).reshape(slice_shape)

    return trial_data, parm_vector


def plot_ori_map(
    grain_map: np.ndarray, confidence_map: np.ndarray, exp_maps: np.ndarray, layer_no: int,
    mat: material.Material, id_remap: Sequence[int] | np.ndarray | None = None,
) -> None:

    grains_plot = np.squeeze(grain_map[layer_no, :, :])
    conf_plot = np.squeeze(confidence_map[layer_no, :, :])
    n_grains = len(exp_maps)

    rgb_image = np.zeros(
        [grains_plot.shape[0], grains_plot.shape[1], 4], dtype='float32'
    )
    rgb_image[:, :, 3] = 1.0

    for ii in range(n_grains):
        if id_remap is not None:
            this_grain = np.where(np.squeeze(grains_plot) == id_remap[ii])
        else:
            this_grain = np.where(np.squeeze(grains_plot) == ii)
        if np.sum(this_grain[0]) > 0:

            ori = exp_maps[ii, :]

            rmats = rotations.rotMatOfExpMap(ori)
            rgb = mat.unitcell.color_orientations(
                rmats, ref_dir=np.array([0.0, 1.0, 0.0])
            )

            # color mapping
            rgb_image[this_grain[0], this_grain[1], 0] = rgb[0][0]
            rgb_image[this_grain[0], this_grain[1], 1] = rgb[0][1]
            rgb_image[this_grain[0], this_grain[1], 2] = rgb[0][2]

    plt.figure()
    plt.imshow(rgb_image, interpolation='none')
    plt.title('Layer %d Grain Map' % layer_no)
    plt.imshow(
        conf_plot,
        vmin=0.0,
        vmax=1.0,
        interpolation='none',
        cmap='gray',
        alpha=0.5,
    )
    plt.title('Layer %d Confidence Map' % layer_no)
    plt.show()


def build_controller(
    check: str | os.PathLike[str] | None = None, generate: str | os.PathLike[str] | None = None,
    ncpus: int = 2, chunk_size: int = 10, limit: int | None = None,
) -> ProcessController:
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
