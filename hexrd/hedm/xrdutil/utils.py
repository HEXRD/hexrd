#! /usr/bin/env python3
# ============================================================
# Copyright (c) 2012, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by Joel Bernier <bernier2@llnl.gov> and others.
# LLNL-CODE-529294.
# All rights reserved.
#
# This file is part of HEXRD. For details on dowloading the source,
# see the file COPYING.
#
# Please also see the file LICENSE.
#
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License (as published by the Free
# Software Foundation) version 2.1 dated February 1999.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the IMPLIED WARRANTY OF MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE. See the terms and conditions of the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program (see file LICENSE); if not, write to
# the Free Software Foundation, Inc., 59 Temple Place, Suite 330,
# Boston, MA 02111-1307 USA or visit <http://www.gnu.org/licenses/>.
# ============================================================


from concurrent.futures import Executor
from functools import cached_property, lru_cache, partial
from itertools import pairwise
from typing import Callable, Iterator, Literal, Optional, Union, Any, Sequence, overload
from hexrd.core.distortion.distortionabc import DistortionABC

import numba
import numpy as np
from numpy.typing import NDArray

from hexrd.core import constants
from hexrd.core import matrixutil as mutil
from hexrd.core import rotations as rot
from hexrd.core import gridutil as gutil

from hexrd.hed.xrdutil.utils import _project_on_detector_plane
from hexrd.core.material.crystallography import processWavelength, PlaneData

from hexrd.core.transforms import xfcapi

from hexrd.core import distortion as distortion_pkg

from hexrd.core.deprecation import deprecated

# =============================================================================
# PARAMETERS
# =============================================================================

distortion_key = 'distortion'

d2r = piby180 = constants.d2r
r2d = constants.r2d

epsf = constants.epsf  # ~2.2e-16
ten_epsf = 10 * epsf  # ~2.2e-15
sqrt_epsf = constants.sqrt_epsf  # ~1.5e-8

bHat_l_DFLT = constants.beam_vec.flatten()
eHat_l_DFLT = constants.eta_vec.flatten()

nans_1x2 = np.nan * np.ones((1, 2))

# =============================================================================
# FUNCTIONS
# =============================================================================


def _zproject(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.cos(x) * np.sin(y) - np.sin(x) * np.cos(y)


def zproject_sph_angles(
    invecs: np.ndarray,
    chi: float = 0.0,
    method: str = 'stereographic',
    source: str = 'd',
    use_mask: bool = False,
    invert_z: bool = False,
    rmat: Optional[np.ndarray] = None,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """
    Projects spherical angles to 2-d mapping.

    Parameters
    ----------
    invec : array_like
        The (n, 3) array of input points, interpreted via the 'source' kwarg.
    chi : scalar, optional
        The inclination angle of the sample frame. The default is 0..
    method : str, optional
        Mapping type spec, either 'stereographic' or 'equal-area'.
        The default is 'stereographic'.
    source : str, optional
        The type specifier of the input vectors, either 'd', 'q', or 'g'.
            'd' signifies unit diffraction vectors as (2theta, eta, omega),
            'q' specifies unit scattering vectors as (2theta, eta, omega),
            'g' specifies unit vectors in the sample frame as (x, y, z).
        The default is 'd'.
    use_mask : bool, optional
        If True, trim points not on the +z hemishpere (polar angles > 90).
        The default is False.
    invert_z : bool, optional
        If True, invert the Z-coordinates of the unit vectors calculated from
        the input angles. The default is False.
    rmat : numpy.ndarry, shape=(3, 3), optional
        Array representing a change of basis (rotation) to appy to the
        calculated unit vectors. The default is None.

    Raises
    ------
    RuntimeError
        If method not in ('stereographic', 'equal-area').

    Returns
    -------
    numpy.ndarray or tuple
        If use_mask = False, then the array of n mapped input points with shape
        (n, 2).  If use_mask = True, then the first element is the ndarray of
        mapped points with shape (<=n, 2), and the second is a bool array with
        shape (n,) marking the point that fell on the upper hemishpere.
        .

    Notes
    -----
    CAVEAT: +Z axis projections only!!!
    TODO: check mask application.
    """
    assert isinstance(source, str), "source kwarg must be a string"

    invecs = np.atleast_2d(invecs)
    if source.lower() == 'd':
        spts_s = xfcapi.angles_to_dvec(invecs, chi=chi)
    elif source.lower() == 'q':
        spts_s = xfcapi.angles_to_gvec(invecs, chi=chi)
    elif source.lower() == 'g':
        spts_s = invecs

    if rmat is not None:
        spts_s = np.dot(spts_s, rmat.T)

    if invert_z:
        spts_s[:, 2] = -spts_s[:, 2]

    # filter based on hemisphere
    if use_mask:
        pzi = spts_s[:, 2] <= 0
        spts_s = spts_s[pzi, :]

    if method.lower() == 'stereographic':
        ppts = np.vstack(
            [
                spts_s[:, 0] / (1.0 - spts_s[:, 2]),
                spts_s[:, 1] / (1.0 - spts_s[:, 2]),
            ]
        ).T
    elif method.lower() == 'equal-area':
        chords = spts_s + np.tile([0, 0, 1], (len(spts_s), 1))
        scl = np.tile(mutil.rowNorm(chords), (2, 1)).T
        ucrd = mutil.unitVector(
            np.hstack([chords[:, :2], np.zeros((len(spts_s), 1))]).T
        )

        ppts = ucrd[:2, :].T * scl
    else:
        raise RuntimeError(f"method '{method}' not recognized")

    if use_mask:
        return ppts, pzi
    else:
        return ppts


def make_polar_net(
    ndiv: int = 24, projection: str = 'stereographic', max_angle: float = 120.0
) -> np.ndarray:
    """
    TODO: options for generating net boundaries; fixed to Z proj.
    """
    ndiv_tth = int(np.floor(0.5 * ndiv)) + 1
    wtths = np.radians(np.linspace(0, 1, num=ndiv_tth, endpoint=True) * max_angle)
    wetas = np.radians(np.linspace(-1, 1, num=ndiv + 1, endpoint=True) * 180.0)
    weta_gen = np.radians(np.linspace(-1, 1, num=181, endpoint=True) * 180.0)
    pts = []
    for eta in wetas:
        net_ang = np.vstack([[wtths[0], wtths[-1]], np.tile(eta, 2), np.zeros(2)]).T
        pts.append(zproject_sph_angles(net_ang, method=projection, source='d'))
        pts.append(np.nan * np.ones((1, 2)))
    for tth in wtths[1:]:
        net_ang = np.vstack(
            [tth * np.ones_like(weta_gen), weta_gen, np.zeros_like(weta_gen)]
        ).T
        pts.append(zproject_sph_angles(net_ang, method=projection, source='d'))
        pts.append(nans_1x2)

    return np.vstack(pts)


validateAngleRanges = xfcapi.validate_angle_ranges


@deprecated(removal_date='2025-01-01')
def simulateOmeEtaMaps(
    omeEdges: np.ndarray, etaEdges: np.ndarray, planeData: PlaneData, expMaps: np.ndarray,
    chi: float = 0.0, etaTol: float | None = None, omeTol: float | None = None,
    etaRanges: Sequence | None = None, omeRanges: Sequence | None = None,
    bVec: np.ndarray = constants.beam_vec, eVec: np.ndarray = constants.eta_vec,
    vInv: np.ndarray = constants.identity_6x1,
) -> np.ndarray:
    """Paint predicted reflections into (ring, omega, eta) occupancy maps.

    Bin edges and optional dilation tolerances are in degrees. Angle ranges
    and chi are in radians. Exponential maps are columns of a (3, n) array.
    """
    omega, eta = (np.radians(np.sort(edges)) for edges in (omeEdges, etaEdges))
    nr, nc = len(omega) - 1, len(eta) - 1
    dr = 1 if omeTol is None else round(np.radians(omeTol) / abs(omega[1] - omega[0]))
    dc = 1 if etaTol is None else round(np.radians(etaTol) / abs(eta[1] - eta[0]))
    if omeRanges is None:
        omeRanges = [(omega[0], omega[-1])]
    if etaRanges is None:
        etaRanges = [(eta[0], eta[-1])]
    hkls = planeData.getSymHKLs()
    maps = np.zeros((len(hkls), nr, nc))
    rotations = [xfcapi.make_rmat_of_expmap(v) for v in np.ascontiguousarray(expMaps.T)]
    for ring, family in enumerate(hkls):
        reflections = np.ascontiguousarray(family.T, dtype=float)
        for rotation in rotations:
            angles = np.vstack(xfcapi.oscill_angles_of_hkls(
                reflections, chi, rotation, planeData.latVecOps['B'], planeData.wavelength,
                beam_vec=bVec.ravel(), eta_vec=eVec.ravel(), v_inv=vInv.ravel()))
            if np.all(np.isnan(angles)):
                continue
            for axis, edges in ((1, eta), (2, omega)):
                angles[:, axis] = rot.mapAngle(angles[:, axis], [edges[0], edges[0] + 2*np.pi])
            angles = angles[_eta_omega_mask(angles, etaRanges, omeRanges)]
            rows = np.searchsorted(omega, angles[:, 2], side='right') - 1
            cols = np.searchsorted(eta, angles[:, 1], side='right') - 1
            valid = (rows >= 0) & (rows < nr) & (cols >= 0) & (cols < nc)
            if dr <= 0 and dc <= 0:
                maps[ring, rows[valid], cols[valid]] = 1
            else:
                for r, c in zip(rows[valid], cols[valid]):
                    if dr >= 0 and dc >= 0:
                        maps[ring, max(0,r-dr):r+dr+1, max(0,c-dc):c+dc+1] = 1
    return maps


def _fetch_hkls_from_planedata(pd: PlaneData) -> np.ndarray:
    return np.hstack(pd.getSymHKLs(withID=True)).T


AngleRanges = Sequence[Sequence[float] | np.ndarray] | np.ndarray


def _eta_omega_mask(
    angles: np.ndarray, eta_ranges: AngleRanges, omega_ranges: AngleRanges
) -> NDArray[np.bool_]:
    """Select both angular coordinates, including wrapped and clockwise scan wedges."""
    def allowed(values: np.ndarray, ranges: AngleRanges) -> NDArray[np.bool_]:
        if len(ranges) == 1:
            return xfcapi.validate_angle_ranges(values, *ranges[0])
        starts, stops = np.asarray(ranges).reshape(-1, 2).T
        return xfcapi.validate_angle_ranges(values, starts, stops)

    # A descending wedge sets the scan direction for all subsequent wedges.
    bounds = []
    clockwise = False
    for start, stop in omega_ranges:
        clockwise |= stop - start < 0
        bounds.append((stop, start) if clockwise else (start, stop))
    return allowed(angles[:, 1], eta_ranges) & allowed(angles[:, 2], bounds)


@overload
def _filter_hkls_eta_ome(
    hkls: np.ndarray, angles: np.ndarray, eta_range: AngleRanges, ome_range: AngleRanges,
    return_mask: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def _filter_hkls_eta_ome(
    hkls: np.ndarray, angles: np.ndarray, eta_range: AngleRanges, ome_range: AngleRanges,
    return_mask: Literal[True],
) -> tuple[np.ndarray, np.ndarray, NDArray[np.bool_]]: ...


def _filter_hkls_eta_ome(
    hkls: np.ndarray, angles: np.ndarray, eta_range: AngleRanges, ome_range: AngleRanges,
    return_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, NDArray[np.bool_]]:
    """Select angles and HKLs for both Bragg solutions, optionally returning their mask."""
    mask = _eta_omega_mask(angles, eta_range, ome_range)
    selected = angles[mask], np.vstack((hkls, hkls))[mask]
    return (*selected, mask) if return_mask else selected


def _dvec_to_angs(
    dvecs: np.ndarray, bvec: np.ndarray, evec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert lab-frame diffraction vectors (N, 3) to two-theta and eta."""
    y_axis = np.cross(evec, bvec)
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(bvec, y_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    cosine = np.dot(bvec, dvecs.T)
    outside = np.abs(cosine) > 1.0
    cosine[outside] = np.sign(cosine[outside])
    planar = dvecs - cosine[:, None] * bvec
    return np.arccos(cosine), np.arctan2(np.dot(y_axis, planar.T), np.dot(x_axis, planar.T))


def rotation_series_angles(
    hkls: np.ndarray,
    bmat: np.ndarray,
    rotation: np.ndarray,
    stretch: np.ndarray,
    wavelength: float,
    chi: float,
    beam: np.ndarray,
    eta_ranges: AngleRanges,
    omega_ranges: AngleRanges,
) -> tuple[np.ndarray, np.ndarray]:
    """Return allowed Bragg angles and corresponding HKLs for both omega solutions."""
    solutions = xfcapi.oscill_angles_of_hkls(
        hkls[:, 1:], chi, rotation, bmat, wavelength, v_inv=stretch, beam_vec=beam
    )
    return _filter_hkls_eta_ome(hkls, np.vstack(solutions), eta_ranges, omega_ranges)


def simulateGVecs(
    pd: PlaneData,
    detector_params: np.ndarray,
    grain_params: np.ndarray,
    ome_range: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
    ome_period: tuple[float, float] = (-np.pi, np.pi),
    eta_range: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
    panel_dims: Sequence[tuple[float, float]] = ((-204.8, -204.8), (204.8, 204.8)),
    pixel_pitch: tuple[float, float] = (0.2, 0.2),
    distortion: Optional[DistortionABC] = None,
    beam_vector: np.ndarray = constants.beam_vec,
    energy_correction: Optional[dict[str, float]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one grain on a rectangular panel with bounds in mm.

    The detector vector holds tilt, translation, chi and stage translation.
    Return IDs, HKLs, angles, XY positions and angular pixel sizes.
    """
    rMat_d = xfcapi.make_detector_rmat(detector_params[:3])
    tVec_d = np.ascontiguousarray(detector_params[3:6])
    chi = detector_params[6]
    tVec_s = np.ascontiguousarray(detector_params[7:10])
    rMat_c = xfcapi.make_rmat_of_expmap(grain_params[:3])
    tVec_c = np.ascontiguousarray(grain_params[3:6])
    vInv_s = np.ascontiguousarray(grain_params[6:12])
    beam_vector = np.ascontiguousarray(beam_vector)

    wavelength = apply_correction_to_wavelength(
        pd.wavelength, energy_correction, tVec_s, tVec_c
    )
    angles, hkls = rotation_series_angles(
        _fetch_hkls_from_planedata(pd),
        pd.latVecOps['B'],
        rMat_c,
        vInv_s,
        wavelength,
        chi,
        beam_vector,
        eta_range,
        ome_range,
    )
    if not len(angles):
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    xy, rotations, _ = _project_on_detector_plane(
        angles,
        rMat_d,
        rMat_c,
        chi,
        tVec_d,
        tVec_c,
        tVec_s,
        distortion,
        beamVec=beam_vector,
    )
    indices = np.flatnonzero(
        np.all((xy >= panel_dims[0]) & (xy <= panel_dims[1]), axis=1)
    )
    xy, angles, hkls = xy[indices], angles[indices], hkls[indices]
    angles[:, 2] = rot.mapAngle(angles[:, 2], ome_period)
    sizes = angularPixelSize(
        xy,
        pixel_pitch,
        rMat_d,
        rotations[0],
        tVec_d,
        tVec_s,
        tVec_c,
        distortion=distortion,
        beamVec=beam_vector,
    )
    return hkls[:, 0], hkls[:, 1:], angles, xy, sizes


@numba.njit(nogil=True, cache=True)
def _expand_pixels(
    original: np.ndarray, w: float, h: float, result: np.ndarray
) -> np.ndarray:
    hw = 0.5 * w
    hh = 0.5 * h
    for el in range(len(original)):
        x, y = original[el, 0], original[el, 1]
        result[el * 4 + 0, 0] = x - hw
        result[el * 4 + 0, 1] = y - hh
        result[el * 4 + 1, 0] = x + hw
        result[el * 4 + 1, 1] = y - hh
        result[el * 4 + 2, 0] = x + hw
        result[el * 4 + 2, 1] = y + hh
        result[el * 4 + 3, 0] = x - hw
        result[el * 4 + 3, 1] = y + hh

    return result


@numba.njit(nogil=True, cache=True)
def _compute_max(tth: np.ndarray, eta: np.ndarray, result: np.ndarray) -> np.ndarray:
    period = 2 * np.pi
    for start in range(0, len(tth), 4):
        max_tth, max_eta = 0.0, 0.0
        for a, b in ((0, 3), (0, 1), (1, 2), (2, 3)):
            first, second = start + a, start + b
            max_tth = np.maximum(np.abs(tth[first] - tth[second]), max_tth)
            shifted = eta[first] - eta[second] + np.pi
            if not 0 <= shifted < period:
                shifted = np.remainder(shifted, period)
            max_eta = np.maximum(np.abs(shifted - np.pi), max_eta)
        result[start // 4, 0], result[start // 4, 1] = max_tth, max_eta
    return result


def angularPixelSize(
    xy_det: np.ndarray,
    xy_pixelPitch: tuple[float, float],
    rMat_d: np.ndarray,
    rMat_s: np.ndarray,
    tVec_d: np.ndarray,
    tVec_s: np.ndarray,
    tVec_c: np.ndarray,
    distortion: Optional[DistortionABC] = None,
    beamVec: Optional[np.ndarray] = None,
    etaVec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Calculate angular pixel sizes on a detector.

    * choices to beam vector and eta vector specs have been supressed
    * assumes xy_det in UNWARPED configuration
    """
    xy_det = np.atleast_2d(xy_det)
    if distortion is not None:  # !!! check this logic
        xy_det = distortion.apply(xy_det)
    if beamVec is None:
        beamVec = constants.beam_vec
    if etaVec is None:
        etaVec = constants.eta_vec

    # Verify that rMat_s is only 2D (a single matrix).
    # Arrays of matrices were previously provided, which `xy_to_gvec`
    # cannot currently handle.
    if rMat_s.ndim != 2:
        msg = (
            f'rMat_s should have 2 dimensions, but has {rMat_s.ndim} '
            'dimensions instead'
        )
        raise ValueError(msg)

    xy_expanded = np.empty((len(xy_det) * 4, 2), dtype=xy_det.dtype)
    xy_expanded = _expand_pixels(
        xy_det, xy_pixelPitch[0], xy_pixelPitch[1], xy_expanded
    )

    rmat_b = xfcapi.make_beam_rmat(beamVec, etaVec)

    gvec_space, _ = xfcapi.xy_to_gvec(
        xy_expanded,
        rMat_d,
        rMat_s,
        tVec_d,
        tVec_s,
        tVec_c,
        rmat_b=rmat_b,
    )
    result = np.empty_like(xy_det)
    return _compute_max(gvec_space[0], gvec_space[1], result)


Patch = tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]


@numba.njit(cache=True)
def _angular_offsets(count: int, width: float) -> np.ndarray:
    return np.radians(np.arange(count + 1) * width / count - 0.5 * width)


@lru_cache(maxsize=128)
def _reflection_grid(
    ntth: int, neta: int, tth_tol: float, eta_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    tth, eta = np.meshgrid(_angular_offsets(ntth, tth_tol), _angular_offsets(neta, eta_tol))
    offsets = np.column_stack((tth.ravel(), eta.ravel(), np.zeros(tth.size)))
    connectivity = gutil.cellConnectivity(neta, ntth, origin='ll')
    offsets.flags.writeable = connectivity.flags.writeable = False
    return offsets, connectivity


_PixelGrid = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]


@numba.njit(cache=True, nogil=True)
def _planar_pixels(
    angles: np.ndarray, origin: np.ndarray, rows: np.ndarray, cols: np.ndarray,
    rotation: np.ndarray, step: np.ndarray, edge: np.ndarray,
    shape: tuple[int, int], error: float, tth_tol: float, eta_tol: float,
) -> _PixelGrid:
    """Intersect a separable angular grid with a plane for integer pixel lookup.

    Use the full projection near grazing incidence, detector edges and pixel
    boundaries where rounding could change the discrete sample.
    """
    tth = angles[0] + _angular_offsets(rows.shape[1], tth_tol)
    eta = angles[1] + _angular_offsets(rows.shape[0], eta_tol)
    radius = np.tan((tth[1:] + tth[:-1] + tth[:-1] + tth[1:]) * .25)
    azimuth = (eta[1:] + eta[1:] + eta[:-1] + eta[:-1]) * .25
    if tth.min() < 1e-5 or tth.max() > 1.4:
        return tth, eta, rows, cols, False
    intercept = (origin[:2] - edge) / step
    tilt = rotation[2, :2] / step
    unsafe = False
    for r, angle in enumerate(azimuth):
        c, s = np.cos(angle), np.sin(angle)
        # In panel axes the ray components are affine in tan(two-theta).
        # Convert the two in-plane components to pixels once per eta.
        cx = (rotation[0, 0]*c + rotation[1, 0]*s) / step[0]
        cy = (rotation[0, 1]*c + rotation[1, 1]*s) / step[1]
        cz = rotation[0, 2]*c + rotation[1, 2]*s
        for j, tangent in enumerate(radius):
            normal = tangent*cz - rotation[2, 2]
            valid_ray = (abs(normal) >= .1) & (origin[2] * normal < 0)
            distance = -origin[2] / (normal if valid_ray else 1.)
            col = intercept[0] + distance * (tangent*cx - tilt[0])
            row = intercept[1] + distance * (tangent*cy - tilt[1])
            inside = (row > 0) & (row < shape[0] - 1) & (col > 0) & (col < shape[1] - 1)
            near_edge = (abs(col - np.rint(col)) < error) | (abs(row - np.rint(row)) < error)
            unsafe |= (not valid_ray) | (not inside) | near_edge
            if inside:
                rows[r, j], cols[r, j] = int(row), int(col)
    return tth, eta, rows, cols, not unsafe


@numba.njit(cache=True, nogil=True)
def _project_pixel_batch(
    angles: np.ndarray, origins: np.ndarray, buffers: tuple, projection: tuple,
    edges: np.ndarray, safe: np.ndarray, bounds: tuple[int, int],
) -> None:
    rows, cols, shapes, offsets = buffers
    for i in range(*bounds):
        section = slice(offsets[i], offsets[i + 1])
        shape = (shapes[i, 0], shapes[i, 1])
        if not shape[0] or not shape[1]:
            raise ValueError("invalid spot patch dimensions")
        tth, eta, _, _, safe[i] = _planar_pixels(
            angles[i], origins[i], rows[section].reshape(shape), cols[section].reshape(shape), *projection
        )
        edges[i, 0], edges[i, 1], edges[i, 2], edges[i, 3] = tth[0], tth[1], eta[0], eta[1]


def _pixel_ranges(offsets: np.ndarray) -> list[tuple[int, int]]:
    """Split consecutive reflections among four workers by sampled pixel count."""
    cuts = np.searchsorted(offsets, (offsets[-1] // 4) * np.arange(1, 4)).tolist()
    return [(a, b) for a, b in pairwise([0, *cuts, len(offsets) - 1]) if a < b]


class _PixelPatches(Sequence[Patch]):
    """Contiguous sampling grids and angular edges; materialize individual patches on demand."""

    buffers: tuple[np.ndarray, ...] | None = None
    edges: np.ndarray | None = None

    def __init__(self, build: Callable[..., Iterator[Patch]]) -> None:
        self._build = build
        remaining = list(build(_batch=self))
        if self.buffers is None:
            self.records = remaining

    @cached_property
    def records(self) -> list[Patch]:
        return list(self._build())

    @overload
    def __getitem__(self, index: int) -> Patch: ...

    @overload
    def __getitem__(self, index: slice) -> list[Patch]: ...

    def __getitem__(self, index: int | slice) -> Patch | list[Patch]:
        return self.records[index]

    def __len__(self) -> int:
        return len(self.edges) if self.edges is not None else len(self.records)

    def project(
        self, shapes: np.ndarray, angles: np.ndarray, origins: np.ndarray,
        projection: tuple, executor: Executor | None,
    ) -> np.ndarray:
        offsets = np.r_[0, np.cumsum(shapes.prod(axis=1))]
        rows = np.empty(offsets[-1], dtype=np.int32)
        self.buffers = rows, np.empty_like(rows), shapes, offsets
        self.edges = np.empty((len(angles), 4))
        safe = np.empty(len(angles), dtype=bool)
        run = partial(_project_pixel_batch, angles, origins, self.buffers, projection, self.edges, safe)
        if executor is None or offsets[-1] < 65536:
            run((0, len(angles)))
        else:
            list(executor.map(run, _pixel_ranges(offsets)))
        return np.flatnonzero(~safe)


def make_reflection_patches(
    instr_cfg: dict[str, Any],
    tth_eta: NDArray[np.float64],
    ang_pixel_size: NDArray[np.float64],
    omega: Optional[NDArray[np.float64]] = None,
    tth_tol: float = 0.2,
    eta_tol: float = 1.0,
    rmat_c: NDArray[np.float64] = np.eye(3),
    tvec_c: NDArray[np.float64] = np.zeros((3, 1)),
    npdiv: int = 1,
    quiet: bool = False,
    compute_areas_func: Callable = gutil.compute_areas,
    *,
    full_output: bool = True,
    pixels_only: bool = False,
    executor: Executor | None = None,
    _batch: _PixelPatches | None = None,
) -> Iterator[Patch]:
    """Yield angular vertices, vertex XY, connectivity, areas, sample XY and pixels.

    ``full_output=False`` skips vertex projection and areas, returning empty
    coordinate/area arrays and shared connectivity. Sampling remains identical.
    Nearest-neighbor extraction uses ``pixels_only`` to request pixel indices
    and angular edge coordinates. Other fields may then be empty.
    """
    detector = instr_cfg['detector']
    rmat_d, tvec_d, chi, tvec_s = extract_detector_transformation(instr_cfg)
    nrows, ncols = detector['pixels']['rows'], detector['pixels']['columns']
    dy, dx = detector['pixels']['size']
    # Retain the historical edge arithmetic for anisotropic pixels.
    row_edges = np.arange(nrows + 1)[::-1] * dx - 0.5 * nrows * dy
    col_edges = np.arange(ncols + 1) * dy - 0.5 * ncols * dx
    distortion_cfg = detector.get(distortion_key)
    distortion = None
    if distortion_cfg is not None:
        try:
            distortion = distortion_pkg.get_mapping(
                distortion_cfg['function_name'], distortion_cfg['parameters']
            )
        except KeyError:
            raise RuntimeError('problem with distortion specification') from None
    beam = np.r_[instr_cfg['beam']['vector']]

    def project(angles: np.ndarray) -> np.ndarray:
        return _project_on_detector_plane(
            angles,
            rmat_d,
            rmat_c,
            chi,
            tvec_d,
            tvec_c,
            tvec_s,
            distortion,
            beamVec=beam,
        )[0]

    omega = np.zeros(len(tth_eta)) if omega is None else omega.ravel()
    full_angs = np.column_stack((tth_eta, omega))

    shapes = (npdiv * np.ceil([tth_tol, eta_tol] /
              np.minimum(np.degrees(ang_pixel_size), [tth_tol, eta_tol]))).astype(int)

    def grids() -> Iterator[tuple]:
        for angles, (ntth, neta) in zip(full_angs, shapes):
            offsets, connectivity = _reflection_grid(ntth, neta, tth_tol, eta_tol)
            vertices = angles + offsets
            centers = gutil.cellCentroids(vertices[:, :2], connectivity)
            yield vertices, connectivity, neta, ntth, np.column_stack(
                (centers, np.full(len(centers), angles[2]))
            )

    def samples(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            xy,
            gutil.cellIndices(row_edges, xy[:, 1]),
            gutil.cellIndices(col_edges, xy[:, 0]),
        )

    if (pixels_only and not full_output and distortion is None
            and np.max(np.abs(beam.ravel() - [0., 0., -1.])) < 1e-15
            and np.max(np.abs(rmat_c.T @ rmat_c - np.eye(3))) < 1e-14 and len(omega)):
        # In the lab frame the scattered rays depend only on two-theta and eta.
        # The crystal orientation cancels, and omega moves the ray origin.
        origins = xfcapi.make_sample_rmat(chi, omega).reshape(-1, 3, 3) @ tvec_c.ravel()
        origins = (origins + tvec_s.ravel() - tvec_d.ravel()) @ rmat_d
        pixel_step = np.array([col_edges[1] - col_edges[0], row_edges[1] - row_edges[0]])
        edge = np.array([col_edges[0], row_edges[0]])
        scale = 1 + np.sum(np.abs(tvec_c)) + np.sum(np.abs(tvec_s)) + np.sum(np.abs(tvec_d))
        error = 1e-10 * scale / min(abs(pixel_step))
        projection = (rmat_d, pixel_step, edge, (nrows, ncols), error, tth_tol, eta_tol)
        def fallback(i: int) -> Patch:
            return next(make_reflection_patches(
                instr_cfg, tth_eta[i:i+1], ang_pixel_size[i:i+1], omega[i:i+1], tth_tol,
                eta_tol, rmat_c, tvec_c, npdiv, full_output=False,
            ))

        if _batch is not None:
            for i in _batch.project(shapes[:, ::-1], full_angs, origins, projection, executor):
                patch = fallback(i)
                assert _batch.buffers is not None and _batch.edges is not None
                rows, cols, _, offsets = _batch.buffers
                section = slice(offsets[i], offsets[i + 1])
                np.clip(patch[-1][0].ravel(), 0, nrows - 1, out=rows[section])
                np.clip(patch[-1][1].ravel(), 0, ncols - 1, out=cols[section])
                tth, eta = patch[0]
                _batch.edges[i] = tth[0, 0], tth[0, 1], eta[0, 0], eta[1, 0]
            return
        for i, ((ntth, neta), angles, origin) in enumerate(zip(shapes, full_angs, origins)):
            tth, eta, rows, cols, safe = _planar_pixels(
                angles, origin, np.empty((neta, ntth), np.int32), np.empty((neta, ntth), np.int32), *projection
            )
            if safe:
                empty = np.empty(0)
                yield ((tth[None, :], eta[:, None]), (empty, empty), empty, empty, (empty, empty), (rows, cols))
            else:
                yield fallback(i)
        return

    patches = grids() if full_output else list(grids())
    projected = None
    if isinstance(patches, list) and patches:
        lengths = [len(patch[4]) for patch in patches]
        # A SIMD tail uses scalar arithmetic. Keep those projections independent
        # so neighboring patches cannot change the rounding of their final ray.
        width = getattr(xfcapi.cpp_transforms, '_angle_batch_size', None)
        if width and all(length % width == 0 for length in lengths):
            centers = np.concatenate([patch[4] for patch in patches])
            if executor is not None and len(centers) >= 16384:
                step = (len(centers) // 4 // 64 + 1) * 64
                chunks = (centers[i : i + step] for i in range(0, len(centers), step))
                xy = np.vstack(list(executor.map(project, chunks)))
            else:
                xy = project(centers)
            cuts = np.cumsum(lengths)[:-1]
            projected = zip(*(np.split(arr, cuts) for arr in samples(xy)))
    for vertices, cached_connectivity, neta, ntth, centers in patches:
        shape = (neta + 1, ntth + 1)
        vertex_xy = (np.empty(0), np.empty(0))
        areas = np.empty(0)
        connectivity = cached_connectivity
        if full_output:
            connectivity = cached_connectivity.copy()
            xy = project(vertices)
            areas = compute_areas_func(xy, connectivity).reshape(neta, ntth)
            vertex_xy = xy[:, 0].reshape(shape), xy[:, 1].reshape(shape)
        xy, rows, cols = (
            samples(project(centers)) if projected is None else next(projected)
        )
        yield (
            (vertices[:, 0].reshape(shape), vertices[:, 1].reshape(shape)),
            vertex_xy,
            connectivity,
            areas,
            (xy[:, 0].reshape(neta, ntth), xy[:, 1].reshape(neta, ntth)),
            (rows.reshape(neta, ntth), cols.reshape(neta, ntth)),
        )


def extract_detector_transformation(
    detector_params: Union[dict[str, Any], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return detector rotation/translation and sample chi/translation.

    Accept an instrument configuration or the legacy ten-parameter vector.
    """
    if isinstance(detector_params, dict):
        rMat_d = xfcapi.make_rmat_of_expmap(
            np.array(detector_params['detector']['transform']['tilt'])
        )
        tVec_d = np.r_[detector_params['detector']['transform']['translation']]
        chi = detector_params['oscillation_stage']['chi']
        tVec_s = np.r_[detector_params['oscillation_stage']['translation']]
    else:
        assert len(detector_params) >= 10, "detector parameters must have length >= 10"
        rMat_d = xfcapi.make_rmat_of_expmap(detector_params[:3])
        tVec_d = np.ascontiguousarray(detector_params[3:6])
        chi = detector_params[6]
        tVec_s = np.ascontiguousarray(detector_params[7:10])
    return rMat_d, tVec_d, chi, tVec_s


def apply_correction_to_wavelength(
    wavelength: float,
    energy_correction: Optional[dict[str, float]] = None,
    tvec_s: Optional[NDArray[np.float64]] = None,
    tvec_c: Optional[NDArray[np.float64]] = None,
) -> float:
    """Adjust wavelength (angstroms) for a linear beam-energy gradient.

    The correction specifies an x or y axis, the intercept position in mm, and
    the energy slope in eV/mm. Sample and crystal translations accept flat or
    column vectors. An empty correction returns the supplied wavelength.
    """
    if not energy_correction:
        return wavelength
    assert tvec_s is not None and tvec_c is not None
    c = constants.keVToAngstrom(1)
    ind = 1 if energy_correction['axis'] == 'y' else 0
    position = (
        np.ravel(tvec_c)[ind] + np.ravel(tvec_s)[ind] - energy_correction['intercept']
    )

    # The slope is in eV/mm. Convert to keV.
    adjustment = position * energy_correction['slope'] / 1e3

    # Convert to keV, apply the adjustment, and then convert back to wavelength
    return c / (c / wavelength + adjustment)
