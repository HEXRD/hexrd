# -*- coding: utf-8 -*-
"""NumPy interfaces to the native diffraction geometry transforms."""

from typing import Any, Callable, NoReturn, Optional, Tuple, Sequence
import numpy as np
from numpy.typing import NDArray

from hexrd.core.extensions import transforms_c_api
from hexrd.core.extensions import transforms as cpp_transforms
from hexrd.core.distortion.distortionabc import DistortionABC
from hexrd.core import constants as cnst


def _angle_rows(angs: NDArray[np.float64]) -> NDArray[np.float64]:
    if angs.shape[-1] == 2:
        angs = np.hstack((angs, np.zeros(angs.shape[:-1] + (1,))))
    return np.ascontiguousarray(np.atleast_2d(angs))


def angles_to_gvec(
    angs: NDArray[np.float64],
    beam_vec: NDArray[np.float64] = cnst.beam_vec,
    eta_vec: NDArray[np.float64] = cnst.eta_vec,
    chi: float = 0.0,
    rmat_c: NDArray[np.float64] = cnst.identity_3x3,
) -> NDArray[np.float64]:
    """Convert beam-frame (two-theta, eta[, omega]) in radians to unit G vectors.

    The beam and eta directions define the lab frame, chi tilts the sample
    about lab X, and rmat_c rotates crystal to sample. A missing omega is zero.
    A single input returns one vector. Rows of angles return rows of vectors.
    """
    result = cpp_transforms.anglesToGVec(
        _angle_rows(angs), beam_vec.ravel(), eta_vec.ravel(), chi, rmat_c
    )
    return result[0] if angs.ndim == 1 else result


def angles_to_dvec(
    angs: NDArray[np.float64],
    beam_vec: NDArray[np.float64] = cnst.beam_vec,
    eta_vec: NDArray[np.float64] = cnst.eta_vec,
    chi: float = 0.0,
    rmat_c: NDArray[np.float64] = cnst.identity_3x3,
) -> NDArray[np.float64]:
    """Return rows of unit diffraction vectors in the same frames as angles_to_gvec."""
    return cpp_transforms.anglesToDVec(
        _angle_rows(angs), beam_vec.ravel(), eta_vec.ravel(), chi, rmat_c
    )


def makeGVector(
    hkl: NDArray[np.float64], bMat: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map (3, n) HKL columns through the reciprocal-to-crystal basis and normalize."""
    if hkl.shape[0] != 3:
        raise ValueError('hkl input must be (3, n)')
    return unit_vector(np.dot(bMat, hkl))


def gvec_to_xy(
    gvec_c: NDArray[np.float64],
    rmat_d: NDArray[np.float64],
    rmat_s: NDArray[np.float64],
    rmat_c: NDArray[np.float64],
    tvec_d: NDArray[np.float64],
    tvec_s: NDArray[np.float64],
    tvec_c: NDArray[np.float64],
    beam_vec: Optional[NDArray[np.float64]] = None,
    vmat_inv: Optional[NDArray[np.float64]] = None,
    bmat: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Project crystal-frame G vectors onto the detector and return their (x, y) pairs.

    Each row of gvec_c is a three-vector. A single vector returns one pair.
    rmat_d and rmat_s rotate detector and sample coordinates into lab coordinates.
    Supply one sample rotation for all vectors or one per row. rmat_c rotates
    crystal to sample. tvec_d and tvec_s locate the detector and sample origins in
    lab coordinates, and tvec_c locates the crystal origin in sample coordinates.
    beam_vec is the lab-frame incident direction, defaulting to (0, 0, -1).
    A failed Bragg condition or plane intersection returns a pair of NaNs.
    vmat_inv and bmat are accepted for compatibility and have no effect.
    """
    project = (
        transforms_c_api.gvecToDetectorXYArray
        if np.ndim(rmat_s) > 2
        else transforms_c_api.gvecToDetectorXY
    )
    result = project(
        np.ascontiguousarray(np.atleast_2d(gvec_c)),
        np.ascontiguousarray(rmat_d),
        np.ascontiguousarray(rmat_s),
        np.ascontiguousarray(rmat_c),
        tvec_d.ravel(),
        tvec_s.ravel(),
        tvec_c.ravel(),
        (cnst.beam_vec if beam_vec is None else beam_vec).ravel(),
    )
    return result[0] if gvec_c.ndim == 1 else result


def xy_to_gvec(
    xy_d: NDArray[np.float64],
    rmat_d: NDArray[np.float64],
    rmat_s: NDArray[np.float64],
    tvec_d: NDArray[np.float64],
    tvec_s: NDArray[np.float64],
    tvec_c: NDArray[np.float64],
    rmat_b: Optional[NDArray[np.float64]] = None,
    distortion: Optional[DistortionABC] = None,
    output_ref: Optional[bool] = False,
) -> tuple[NDArray[np.float64], ...]:
    """
    Takes a list cartesian (x, y) pairs in the DETECTOR FRAME and calculates
    the associated reciprocal lattice (G) vectors and (bragg angle, azimuth)
    pairs with respect to the specified beam and azimth (eta) reference
    directions.

    Parameters
    ----------
    xy_d : array_like
        (n, 2) array of n (x, y) coordinates in DETECTOR FRAME
    rmat_d : array_like
        (3, 3) COB matrix taking components in the
        DETECTOR FRAME to the LAB FRAME
    rmat_s : array_like
        (3, 3) COB matrix taking components in the
        SAMPLE FRAME to the LAB FRAME
    tvec_d : array_like
        (3, ) translation vector connecting LAB FRAME to DETECTOR FRAME
    tvec_s : array_like
        (3, ) translation vector connecting LAB FRAME to SAMPLE FRAME
    tvec_c : array_like
        (3, ) translation vector connecting SAMPLE FRAME to CRYSTAL FRAME
    rmat_b : array_like, optional
        (3, 3) COB matrix taking components in the BEAM FRAME to the LAB FRAME;
        defaults to None, which implies the standard setting of identity.
    distortion : distortion class, optional
        Default is None
    output_ref : bool, optional
        If True, prepends the apparent bragg angle and azimuth with respect to
        the SAMPLE FRAME (ignoring effect of non-zero tvec_c)

    Returns
    -------
    array_like
        (n, 2) ndarray containing the (tth, eta) pairs associated with each
        (x, y) associated with gVecs
    array_like
        (n, 3) ndarray containing the associated G vector directions in the
        LAB FRAME
    array_like, optional
        if output_ref is True
    """
    # It seems that the output_ref version is not present as the argument
    # gets ignored

    rmat_b = rmat_b if rmat_b is not None else cnst.identity_3x3

    # the code seems to ignore this argument, assume output_ref == True not
    # implemented
    assert not output_ref, 'output_ref not implemented'

    if distortion is not None:
        xy_d = distortion.apply_inverse(xy_d)

    xy_d = np.ascontiguousarray(np.atleast_2d(xy_d))
    rmat_d = np.ascontiguousarray(rmat_d)
    rmat_s = np.ascontiguousarray(rmat_s)
    tvec_d = np.ascontiguousarray(tvec_d.flatten())
    tvec_s = np.ascontiguousarray(tvec_s.flatten())
    tvec_c = np.ascontiguousarray(tvec_c.flatten())
    beam_vec = np.ascontiguousarray((-rmat_b[:, 2]).flatten())
    eta_vec = np.ascontiguousarray(rmat_b[:, 0].flatten())
    return transforms_c_api.detectorXYToGvec(
        xy_d, rmat_d, rmat_s, tvec_d, tvec_s, tvec_c, beam_vec, eta_vec
    )


def oscill_angles_of_hkls(
    hkls: NDArray[np.float64],
    chi: float,
    rmat_c: NDArray[np.float64],
    bmat: NDArray[np.float64],
    wavelength: float,
    v_inv: Optional[NDArray[np.float64]] = None,
    beam_vec: NDArray[np.float64] = cnst.beam_vec,
    eta_vec: NDArray[np.float64] = cnst.eta_vec,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Takes a list of unit reciprocal lattice vectors in crystal frame to the
    specified detector-relative frame, subject to the conditions:

    1) the reciprocal lattice vector must be able to satisfy a bragg condition
    2) the associated diffracted beam must intersect the detector plane

    Parameters
    ----------
    hkls       -- (n, 3) ndarray of n reciprocal lattice vectors
                  in the CRYSTAL FRAME
    chi        -- float representing the inclination angle of the
                  oscillation axis (std coords)
    rmat_c     -- (3, 3) ndarray, the COB taking CRYSTAL FRAME components
                  to SAMPLE FRAME
    bmat       -- (3, 3) ndarray, the COB taking RECIPROCAL LATTICE components
                  to CRYSTAL FRAME
    wavelength -- float representing the x-ray wavelength in Angstroms

    Optional Keyword Arguments:
    v_inv      -- (6, ) ndarray, vec representation inverse stretch tensor
                  components in the SAMPLE FRAME. The default is None, which
                  implies a strain-free state (i.e. V = I).
    beam_vec -- (3, 1) mdarray containing the incident beam direction
               components in the LAB FRAME
    eta_vec  -- (3, 1) mdarray containing the reference azimuth direction
               components in the LAB FRAME

    Outputs:
    ome0 -- (n, 3) ndarray containing the feasible (tTh, eta, ome) triplets
            for each input hkl (first solution)
    ome1 -- (n, 3) ndarray containing the feasible (tTh, eta, ome) triplets
            for each input hkl (second solution)

    Notes:
    ------------------------------------------------------------------------
    The reciprocal lattice vector, G, will satisfy the the Bragg condition
    when:

        b.T * G / ||G|| = -sin(theta)

    where b is the incident beam direction (k_i) and theta is the Bragg
    angle consistent with G and the specified wavelength. The components of
    G in the lab frame in this case are obtained using the crystal
    orientation, Rc, and the single-parameter oscillation matrix, Rs(ome):

        Rs(ome) * Rc * G / ||G||

    The equation above can be rearranged to yield an expression of the form:

        a*sin(ome) + b*cos(ome) = c

    which is solved using the relation:

        a*sin(x) + b*cos(x) = sqrt(a**2 + b**2) * sin(x + alpha)

        --> sin(x + alpha) = c / sqrt(a**2 + b**2)

    where:

        alpha = atan2(b, a)

     The solutions are:

                /
                |       arcsin(c / sqrt(a**2 + b**2)) - alpha
            x = <
                |  pi - arcsin(c / sqrt(a**2 + b**2)) - alpha
                \

    There is a double root in the case the reflection is tangent to the
    Debye-Scherrer cone (c**2 = a**2 + b**2), and no solution if the
    Laue condition cannot be satisfied (filled with NaNs in the results
    array here)
    """
    # this was oscillAnglesOfHKLs
    hkls = np.array(hkls, dtype=float, order='C')
    if v_inv is None:
        v_inv = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    else:
        v_inv = np.ascontiguousarray(v_inv.flatten())
    rmat_c = np.ascontiguousarray(rmat_c)
    beam_vec = np.ascontiguousarray(beam_vec.flatten())
    eta_vec = np.ascontiguousarray(eta_vec.flatten())
    bmat = np.ascontiguousarray(bmat)
    return transforms_c_api.oscillAnglesOfHKLs(
        hkls, chi, rmat_c, bmat, wavelength, v_inv, beam_vec, eta_vec
    )


def unit_vector(vec_in: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Normalize the input vector(s) to unit length.

    Parameters
    ----------
    vec_in : ndarray
        The input vector(s) (n,3) to normalize.

    Returns
    -------
    ndarray
        The normalized vector(s) of the same shape as the input.

    Raises
    ------
    ValueError
        If the input vector(s) do not have the correct shape.
    """
    vec_in = np.ascontiguousarray(vec_in)
    if vec_in.ndim == 1:
        return transforms_c_api.unitRowVector(vec_in)
    elif vec_in.ndim == 2:
        return transforms_c_api.unitRowVectors(vec_in)
    else:
        raise ValueError(
            "incorrect arg shape; must be 1-d or 2-d, yours is %d-d" % (vec_in.ndim)
        )


def make_detector_rmat(tilt_angles: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Form the (3, 3) tilt rotations from the tilt angle list:

    tilt_angles = [gamma_Xl, gamma_Yl, gamma_Zl] in radians
    Returns the (3, 3) rotation matrix from the detector frame to the lab frame
    """
    t_angles = np.ascontiguousarray(np.r_[tilt_angles].flatten())
    return transforms_c_api.makeDetectorRotMat(t_angles)


# make_sample_rmat in CAPI is split between makeOscillRotMat
# and makeOscillRotMatArray...


def make_oscill_rmat(oscillAngles):
    chi, ome = oscillAngles
    ome = np.atleast_1d(ome)
    result = transforms_c_api.makeOscillRotMat(chi, ome)
    return result.reshape((3, 3))


def make_oscill_rmat_array(chi, omeArray):
    arg = np.ascontiguousarray(omeArray)
    return transforms_c_api.makeOscillRotMat(chi, arg)


def make_sample_rmat(
    chi: float, ome: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the sample-to-lab matrix at omega, or one matrix per omega value."""
    values = np.atleast_1d(ome)
    rotations = cpp_transforms.makeOscillRotMat(chi, np.ascontiguousarray(values))
    return rotations.reshape(len(values), 3, 3) if values is ome else rotations


def make_rmat_of_expmap(
    exp_map: Sequence[float] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Calculate the rotation matrix of an exponential map.

    Parameters
    ----------
    exp_map : array_like
        A 3-element sequence representing the exponential map n*phi.

    Returns
    -------
    NDArray[np.float64]
        A 3x3 rotation matrix representing the input exponential map
    """
    arg = np.ascontiguousarray(exp_map).flatten()
    return cpp_transforms.make_rot_mat_of_exp_map(arg)


def make_binary_rmat(axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Create a 180 degree rotation matrix about the input axis.

    Parameters
    ----------
    axis : ndarray
        3-element sequence representing the rotation axis, in radians.

    Returns
    -------
    ndarray
        A 3x3 rotation matrix representing a 180 degree rotation about the
        input axis.
    """

    arg = np.ascontiguousarray(axis.flatten())
    return cpp_transforms.make_binary_rot_mat(arg)


def make_beam_rmat(
    bvec_l: NDArray[np.float64], evec_l: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Creates a COB matrix from the beam frame to the lab frame
    Note: beam and eta vectors must not be colinear

    Parameters
    ----------
    bvec_l : ndarray
        The beam vector in the lab frame, The (3, ) incident beam propagation
        vector components in the lab frame.
        the default is [0, 0, -1], which is the standard setting.
    evec_l : ndarray
        Vector defining eta=0 in the lab frame.  Defaults to [1,0,0]
    """
    arg1 = np.ascontiguousarray(bvec_l.flatten())
    arg2 = np.ascontiguousarray(evec_l.flatten())
    return transforms_c_api.makeEtaFrameRotMat(arg1, arg2)


def validate_angle_ranges(
    ang_list: float | NDArray[np.float64],
    start_angs: float | NDArray[np.float64],
    stop_angs: float | NDArray[np.float64],
    ccw: bool = True,
) -> NDArray[np.bool_]:
    """
    Find out if angles are in the CCW or CW range from start to stop

    Parameters
    ----------
    ang_list : ndarray
        The list of angles to validate
    start_angs : ndarray
        The starting angles
    stop_angs : ndarray
        The stopping angles
    ccw : bool, optional
        If True, the angles are in the CCW range from start to stop.
        Defaults to True.

    Returns
    -------
    ndarray
        List of bools indicating if the angles are in the correct range

    """
    ang_list = np.atleast_1d(ang_list).astype(np.double, order='C')
    start_angs = np.atleast_1d(start_angs).astype(np.double, order='C')
    stop_angs = np.atleast_1d(stop_angs).astype(np.double, order='C')

    return transforms_c_api.validateAngleRanges(ang_list, start_angs, stop_angs, ccw)


def rotate_vecs_about_axis(
    angle: float | NDArray[np.float64],
    axis: NDArray[np.float64],
    vecs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Rotate vectors about an axis

    Parameters
    ----------
    angle : array_like
        Array of angles (len==1 or n)
    axis : ndarray
        Array of unit vectors (shape == (3,1) or (3,n))
    vecs : ndarray
        Array of vectors to rotate (shape == (3,n))

    Returns
    -------
    ndarray
        Array of rotated vectors (shape == (3,n))
    """
    angle = np.asarray(angle)
    axis = np.ascontiguousarray(axis.T)
    vecs = np.ascontiguousarray(vecs.T)
    result = transforms_c_api.rotate_vecs_about_axis(angle, axis, vecs)
    return result.T


def quat_distance(
    q1: NDArray[np.float64], q2: NDArray[np.float64], qsym: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Distance between two quaternions, taking quaternions of symmetry into account.

    Parameters
    ----------
    q1 : arary_like
        First quaternion.
    q2 : arary_like
        Second quaternion.
    qsym : ndarray
        List of symmetry quaternions.

    Returns
    -------
    float
        The distance between the two quaternions.
    """
    q1 = np.ascontiguousarray(q1.flatten())
    q2 = np.ascontiguousarray(q2.flatten())
    # C module expects quaternions in row major, numpy code in column major.
    qsym = np.ascontiguousarray(qsym.T)
    return transforms_c_api.quat_distance(q1, q2, qsym)


def _retired_transform(name: str, replacement: str) -> Callable[..., NoReturn]:
    guide = 'https://github.com/HEXRD/hexrd/wiki/old_xfcapi-Conversion-Guide'

    def retired(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError(
            f"{name} is deprecated, refer to the transition instructions here: {guide}#{name.lower()}"
        )

    retired.__name__ = retired.__qualname__ = name
    retired.__doc__ = f"Deprecated alias for {replacement}."
    return retired


anglesToGVec = _retired_transform('anglesToGVec', 'angles_to_gvec')
anglesToDVec = _retired_transform('anglesToDVec', 'angles_to_dvec')
detectorXYToGvec = _retired_transform('detectorXYToGvec', 'xy_to_gvec')
gvecToDetectorXY = _retired_transform('gvecToDetectorXY', 'gvec_to_xy')
gvecToDetectorXYArray = _retired_transform('gvecToDetectorXYArray', 'gvec_to_xy')
oscillAnglesOfHKLs = _retired_transform('oscillAnglesOfHKLs', 'oscill_angles_of_hkls')
angularDifference = _retired_transform('angularDifference', 'angular_difference')
makeEtaFrameRotMat = _retired_transform('makeEtaFrameRotMat', 'make_beam_rmat')
makeOscillRotMat = _retired_transform('makeOscillRotMat', 'make_oscill_rmat')
makeOscillRotMatArray = _retired_transform(
    'makeOscillRotMatArray', 'make_oscill_rmat_array'
)
makeRotMatOfExpMap = _retired_transform('makeRotMatOfExpMap', 'make_rmat_of_expmap')
makeRotMatOfQuat = _retired_transform('makeRotMatOfQuat', 'make_rot_mat_of_quat')
mapAngle = _retired_transform('mapAngle', 'map_angle')
rowNorm = _retired_transform('rowNorm', 'row_norm')
unitRowVector = _retired_transform('unitRowVector', 'unit_vector')
