# -*- coding: utf-8 -*-
# =============================================================================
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
# =============================================================================
#
# Module containing functions relevant to rotations
#
import sys
from hexrd.core.utils.decorators import _lazy_njit

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing import TYPE_CHECKING, Literal, Optional, Sequence

from hexrd.core.deprecation import deprecated
from hexrd.core import constants as cnst
from hexrd.core.matrixutil import (
    columnNorm,
    unitVector,
    findDuplicateVectors,
    multMatArray,
    nullSpace,
)
from hexrd.core.utils.warnings import ignore_warnings


class _LazyRotation:
    def __getattr__(self, name):
        from scipy.spatial.transform import Rotation

        return getattr(Rotation, name)


if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation as R
else:
    R = _LazyRotation()


# =============================================================================
# Module Data
# =============================================================================

angularUnits: Literal['radians', 'degrees'] = 'radians'  # module-level angle units
periodDict = {'degrees': 360.0, 'radians': 2 * np.pi}
conversion_to_dict = {'degrees': cnst.r2d, 'radians': cnst.d2r}

I3 = cnst.identity_3x3  # (3, 3) identity matrix

# axes orders, all permutations
axes_orders = [
    'xyz',
    'zyx',
    'zxy',
    'yxz',
    'yzx',
    'xzy',
    'xyx',
    'xzx',
    'yxy',
    'yzy',
    'zxz',
    'zyz',
]

sq3by2 = np.sqrt(3.0) / 2.0
piby2 = np.pi / 2.0
piby3 = np.pi / 3.0
piby4 = np.pi / 4.0
piby6 = np.pi / 6.0

# =============================================================================
# Functions
# =============================================================================


def arccosSafe(cosines):
    """
    Protect against numbers slightly larger than 1 in magnitude
    due to round-off
    """
    cosines = np.atleast_1d(cosines)
    if (np.abs(cosines) > 1.00001).any():
        raise RuntimeError(f"Failed to take arccos of {cosines}")
    return np.arccos(np.clip(cosines, -1.0, 1.0))


#
#  ==================== Quaternions
#


def _quat_to_scipy_rotation(q: NDArray[np.float64]) -> R:
    """
    Scipy has quaternions in a differnt order, this method converts them
    q must be a 2d array of shape (4, n).
    """
    return R.from_quat(np.roll(q.T, -1, axis=1))


def _scipy_rotation_to_quat(r: R) -> NDArray[np.float64]:
    quat = np.roll(np.atleast_2d(r.as_quat()), 1, axis=1).T
    # Fix quat would work, but it does too much.  Only need to check positive
    quat *= np.sign(quat[0, :])
    return quat


def checked_quaternions(values: np.ndarray) -> np.ndarray:
    """Validate scalar-first unit columns and normalize small serialization errors in bounded blocks."""
    quaternions = np.asarray(values)
    if quaternions.ndim != 2 or quaternions.shape[0] != 4:
        raise ValueError('Orientations must have shape (4, n)')
    if quaternions.dtype.kind not in 'iuf':
        raise ValueError('Quaternions must be real numbers')
    result = quaternions
    tolerance = 8 * np.finfo(np.float64).eps
    for start in range(0, quaternions.shape[1], 262144):
        section = slice(start, start + 262144)
        block = quaternions[:, section]
        with np.errstate(over='ignore', invalid='ignore'):
            norms = np.sqrt(np.einsum('ij,ij->j', block, block, dtype=np.float64))
        if not np.all(np.isfinite(norms) & (np.abs(norms - 1) <= 1e-5)):
            raise ValueError('Orientations must be finite unit quaternions')
        adjust = abs(norms - 1) > tolerance
        if np.any(adjust):
            if result is quaternions:
                result = quaternions.astype(np.float64, copy=True)
            result[:, section][:, adjust] = block[:, adjust] / norms[adjust]
    return result


def _quat_columns(q: np.ndarray) -> np.ndarray:
    if q.ndim != 3:
        return q
    assert q.shape[1] == 4, "your 3-d quaternion array isn't the right shape"
    return q.transpose(0, 2, 1).reshape(-1, 4).T


def _restore_quats(columns: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if len(shape) == 3:
        return columns.T.reshape(shape[0], shape[2], 4).transpose(0, 2, 1)
    return columns


def fixQuat(q: np.ndarray) -> np.ndarray:
    """Normalize scalar-first quaternion columns and choose nonnegative scalar parts."""
    columns = unitVector(_quat_columns(q))
    negative = columns[0] < 0
    columns[:, negative] = -1 * columns[:, negative]
    return _restore_quats(columns, q.shape)


def invertQuat(q: np.ndarray) -> np.ndarray:
    """Invert quaternion columns and normalize their signs."""
    signs = np.broadcast_to([[-1], [1], [1], [1]], (4, q.shape[1]))
    return fixQuat(signs * q)


def _symmetry_orbit(q: np.ndarray, symmetry: str | np.ndarray, side: str) -> np.ndarray:
    """Group all symmetry-equivalent columns of each input quaternion consecutively."""
    if isinstance(symmetry, str):
        symmetry = quatOfLaueGroup(symmetry)
    operators = quatProductMatrix(symmetry, side)
    count = len(operators) * q.shape[1]
    return np.dot(operators, q).transpose(2, 0, 1).reshape(count, 4).T


def misorientation(q1: np.ndarray, q2: np.ndarray,
                   symmetries: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the minimum angle in radians from q1 (4, 1) to each q2 column.

    Supply crystal symmetry alone or (crystal, sample) quaternion operators.
    The second output contains every minimizing quaternion, including ties,
    grouped by input orientation.
    """
    if not isinstance(q1, np.ndarray) or not isinstance(q2, np.ndarray):
        raise RuntimeError("quaternion args are not of type `numpy ndarray'")
    if q1.ndim != 2 or q2.ndim != 2:
        raise RuntimeError("quaternion args are the wrong shape; must be 2-d (columns)")
    if q1.shape[1] != 1:
        raise RuntimeError("first argument should be a single quaternion, got shape %s" % (q1.shape,))

    if symmetries is None:
        identity = np.array([[1.], [0.], [0.], [0.]])
        symmetries = (identity, identity)
    elif len(symmetries) == 1:
        if not isinstance(symmetries[0], np.ndarray):
            raise RuntimeError("symmetry argument is not an numpy array")
        symmetries += (np.array([[1.], [0.], [0.], [0.]]),)
    elif len(symmetries) > 2:
        raise RuntimeError("symmetry argument has %d entries; should be 1 or 2" % len(symmetries))
    elif len(symmetries) == 2 and not all(isinstance(sym, np.ndarray) for sym in symmetries):
        raise RuntimeError("symmetry arguments are not an numpy arrays")

    crystal, sample = symmetries[0], symmetries[1]
    inverse = quatProductMatrix(invertQuat(q1), mult='right').squeeze()
    equivalent = _symmetry_orbit(_symmetry_orbit(q2, crystal, 'right'), sample, 'left')
    relative = fixQuat(np.dot(inverse, equivalent))
    scalars = relative[0].reshape(q2.shape[1], crystal.shape[1] * sample.shape[1])
    best = scalars.max(axis=1)
    indices = np.flatnonzero(scalars == best[:, None])
    return 2 * arccosSafe(best), np.take(relative, indices, axis=1)


def quatProduct(q1, q2):
    """
    Product of two unit quaternions.

    qp = quatProduct(q2, q1)

    q2, q1 are 4 x n, arrays whose columns are
           quaternion parameters

    qp is 4 x n, an array whose columns are the
       quaternion parameters of the product; the
       first component of qp is nonnegative

    If R(q) is the rotation corresponding to the
    quaternion parameters q, then

    R(qp) = R(q2) R(q1)
    """
    rot_1 = _quat_to_scipy_rotation(q1)
    rot_2 = _quat_to_scipy_rotation(q2)
    rot_p = rot_2 * rot_1
    return _scipy_rotation_to_quat(rot_p)


def quatProductMatrix(quats: np.ndarray, mult: str = 'right') -> np.ndarray:
    """Build one 4×4 product matrix for each scalar-first quaternion column.

    Right multiplication maps q to q*h for each input h. Left multiplication
    maps q to h*q. The result has shape (n, 4, 4).
    """
    if quats.shape[0] != 4:
        raise RuntimeError("input is the wrong size along the 0-axis")
    n = quats.shape[1]
    w, x, y, z = quats
    # Each tuple is a column of the product operator.
    if mult == 'right':
        qmats = ((w, x, y, z), (-x, w, -z, y), (-y, z, w, -x), (-z, -y, x, w))
    elif mult == 'left':
        qmats = ((w, x, y, z), (-x, w, z, -y), (-y, -z, w, x), (-z, y, -x, w))
    columns = np.array(qmats).reshape(16, n).T
    return columns.reshape(n, 4, 4).swapaxes(1, 2)


def quatOfAngleAxis(angle, rotaxis):
    """
    make an hstacked array of quaternions from arrays of angle/axis pairs
    """
    angle = np.atleast_1d(angle)
    n = len(angle)

    if rotaxis.shape[1] == 1:
        rotaxis = np.tile(rotaxis, (1, n))
    elif rotaxis.shape[1] != n:
        raise RuntimeError("rotation axes argument has incompatible shape")

    # Normalize the axes
    rotaxis = unitVector(rotaxis)
    rot = R.from_rotvec((angle * rotaxis).T)
    return _scipy_rotation_to_quat(rot)


def _orientation_columns(values: ArrayLike, width: int) -> np.ndarray:
    columns = np.atleast_2d(values)
    if len(columns) == 1:
        assert columns.shape[1] == width, f"your input quaternion must have {width} elements"
        return columns.reshape(width, 1)
    assert len(columns) == width, f"your input quaternions must have shape ({width}, n) for n > 1"
    return columns


def quatOfExpMap(expMaps: ArrayLike) -> np.ndarray:
    """Convert (3,) or (3, n) rotation vectors in radians to scalar-first unit quaternions.

    A single rotation returns a vector. Quaternion signs follow the nonnegative
    scalar convention used for HEDM orientations.
    """
    rotations = R.from_rotvec(_orientation_columns(expMaps, 3).T)
    return _scipy_rotation_to_quat(rotations).squeeze()


def quatOfRotMat(r_mat):
    """
    Generate quaternions from rotation matrices
    """
    return _scipy_rotation_to_quat(R.from_matrix(r_mat))


def quatAverageCluster(q_in, qsym):
    """ """
    assert q_in.ndim == 2, 'input must be 2-s hstacked quats'

    # renormalize
    q_in = unitVector(q_in)

    # check to see num of quats is > 1
    if q_in.shape[1] < 3:
        if q_in.shape[1] == 1:
            q_bar = q_in
        else:
            ma, mq = misorientation(
                q_in[:, 0].reshape(4, 1), q_in[:, 1].reshape(4, 1), (qsym,)
            )

            q_bar = quatProduct(
                q_in[:, 0].reshape(4, 1),
                quatOfExpMap(0.5 * ma * unitVector(mq[1:])).reshape(4, 1),
            )
    else:
        # first drag to origin using first quat (arb!)
        q0 = q_in[:, 0].reshape(4, 1)
        qrot = np.dot(quatProductMatrix(invertQuat(q0), mult='left'), q_in)

        # second, re-cast to FR
        qrot = toFundamentalRegion(qrot.squeeze(), crysSym=qsym)

        # compute arithmetic average
        q_bar = unitVector(np.average(qrot, axis=1).reshape(4, 1))

        # unrotate!
        q_bar = np.dot(quatProductMatrix(q0, mult='left'), q_bar)

        # re-map
        q_bar = toFundamentalRegion(q_bar, crysSym=qsym)
    return q_bar


def quatAverage(q_in, qsym):
    """ """
    assert q_in.ndim == 2, 'input must be 2-s hstacked quats'

    # renormalize
    q_in = unitVector(q_in)

    # check to see num of quats is > 1
    if q_in.shape[1] < 3:
        if q_in.shape[1] == 1:
            q_bar = q_in
        else:
            ma, mq = misorientation(
                q_in[:, 0].reshape(4, 1), q_in[:, 1].reshape(4, 1), (qsym,)
            )
            q_bar = quatProduct(
                q_in[:, 0].reshape(4, 1),
                quatOfExpMap(0.5 * ma * unitVector(mq[1:].reshape(3, 1))),
            )
    else:
        # use first quat as initial guess
        phi = 2.0 * np.arccos(q_in[0, 0])
        if phi <= np.finfo(float).eps:
            x0 = np.zeros(3)
        else:
            n = unitVector(q_in[1:, 0].reshape(3, 1))
            x0 = phi * n.flatten()
        from scipy.optimize import leastsq

        results = leastsq(quatAverage_obj, x0, args=(q_in, qsym))
        phi = np.sqrt(sum(results[0] * results[0]))
        if phi <= np.finfo(float).eps:
            q_bar = np.c_[1.0, 0.0, 0.0, 0.0].T
        else:
            n = results[0] / phi
            q_bar = np.hstack([np.cos(0.5 * phi), np.sin(0.5 * phi) * n]).reshape(4, 1)
    return q_bar


def quatAverage_obj(xi_in, quats, qsym):
    phi = np.sqrt(sum(xi_in.flatten() * xi_in.flatten()))
    if phi <= np.finfo(float).eps:
        q0 = np.c_[1.0, 0.0, 0.0, 0.0].T
    else:
        n = xi_in.flatten() / phi
        q0 = np.hstack([np.cos(0.5 * phi), np.sin(0.5 * phi) * n])
    resd = misorientation(q0.reshape(4, 1), quats, (qsym,))[0]
    return resd


def expMapOfQuat(quats: ArrayLike) -> np.ndarray:
    """Convert (4,) or (4, n) scalar-first unit quaternions to rotation vectors in radians."""
    return _quat_to_scipy_rotation(_orientation_columns(quats, 4)).as_rotvec().T.squeeze()


def rotMatOfExpMap(expMap):
    """
    Make a rotation matrix from an expmap
    """
    if expMap.ndim == 1:
        expMap = expMap.reshape(3, 1)

    return R.from_rotvec(expMap.T).as_matrix().squeeze()


@deprecated(new_func="Use `rotMatOfExpMap` instead", removal_date="2025-07-01")
def rotMatOfExpMap_orig(expMap):  # pragma: no cover
    return rotMatOfExpMap(expMap)


@deprecated(new_func="Use `rotMatOfExpMap` instead", removal_date="2025-07-01")
def rotMatOfExpMap_opt(expMap):  # pragma: no cover
    return rotMatOfExpMap(expMap)


@_lazy_njit
def _rotmatofquat(quat):
    n = quat.shape[1]
    # Write the result directly. Array expressions and hstack allocate many
    # temporaries and require expensive Numba compilation for each layout.
    rmats = np.empty((n, 3, 3), dtype=quat.dtype)
    for i in range(n):
        a, b, c, d = quat[0, i], quat[1, i], quat[2, i], quat[3, i]
        rmats[i, 0, 0] = a**2 + b**2 - c**2 - d**2
        rmats[i, 0, 1] = 2 * b * c - 2 * a * d
        rmats[i, 0, 2] = 2 * a * c + 2 * b * d
        rmats[i, 1, 0] = 2 * a * d + 2 * b * c
        rmats[i, 1, 1] = a**2 - b**2 + c**2 - d**2
        rmats[i, 1, 2] = 2 * c * d - 2 * a * b
        rmats[i, 2, 0] = 2 * b * d - 2 * a * c
        rmats[i, 2, 1] = 2 * a * b + 2 * c * d
        rmats[i, 2, 2] = a**2 - b**2 - c**2 + d**2
    return rmats


def rotMatOfQuat(quat: np.ndarray) -> np.ndarray:
    """Return (n, 3, 3) rotation matrices for scalar-first quaternion columns.

    A single quaternion gives a (3, 3) matrix. The input magnitude is retained
    in the quadratic rotation formula.
    """
    if quat.shape[0] != 4:
        raise RuntimeError("input is the wrong shape")
    if quat.ndim == 1:
        quat = quat.reshape(4, 1)

    if quat.dtype == np.float64:
        # The standard workflow needs no JIT initialization to convert a
        # handful of symmetry quaternions or a batch of trial orientations.
        from hexrd.core.extensions import transforms

        rmat = transforms.quaternionRotations(np.ascontiguousarray(quat.T))
    else:
        rmat = _rotmatofquat(quat)

    return np.squeeze(rmat)


def angleAxisOfRotMat(rot_mat):
    """
    Extracts angle and axis invariants from rotation matrices.

    Parameters
    ----------
    R : numpy.ndarray
        The (3, 3) or (n, 3, 3) array of rotation matrices.
        Note that these are assumed to be proper orthogonal.

    Raises
    ------
    RuntimeError
        If `R` is not an shape is not (3, 3) or (n, 3, 3).

    Returns
    -------
    phi : numpy.ndarray
        The (n, ) array of rotation angles for the n input
        rotation matrices.
    n : numpy.ndarray
        The (3, n) array of unit rotation axes for the n
        input rotation matrices.

    """
    if not isinstance(rot_mat, np.ndarray):
        raise RuntimeError('Input must be a 2 or 3-d ndarray')
    else:
        rdim = rot_mat.ndim
        if rdim == 2:
            rot_mat = np.tile(rot_mat, (1, 1, 1))
        elif rdim == 3:
            pass
        else:
            raise RuntimeError(
                "rot_mat array must be (3, 3) or (n, 3, 3); "
                "input has dimension %d" % (rdim)
            )

    rot_vec = R.from_matrix(rot_mat).as_rotvec()
    angs = np.linalg.norm(rot_vec, axis=1)
    axes = unitVector(rot_vec.T)
    return angs, axes


def _check_axes_order(x):
    if not isinstance(x, str):
        raise RuntimeError("argument must be str")
    axo = x.lower()
    if axo not in axes_orders:
        raise RuntimeError("order '%s' is not a valid choice" % x)
    return axo


def _check_is_rmat(x):
    x = np.asarray(x)
    if x.shape != (3, 3):
        raise RuntimeError("shape of input must be (3, 3)")
    chk1 = np.linalg.det(x)
    chk2 = np.sum(np.abs(np.eye(3) - np.dot(x, x.T)))
    if 1.0 - np.abs(chk1) < cnst.sqrt_epsf and chk2 < cnst.sqrt_epsf:
        return x
    else:
        raise RuntimeError("input is not an orthogonal matrix")


def make_rmat_euler(tilt_angles, axes_order, extrinsic=True):
    """
    Generate rotation matrix from Euler angles.

    Parameters
    ----------
    tilt_angles : array_like
        The (3, ) list of Euler angles in RADIANS.
    axes_order : str
        The axes order specification (case-insensitive).  This must be one
        of the following: 'xyz', 'zyx'
                          'zxy', 'yxz'
                          'yzx', 'xzy'
                          'xyx', 'xzx'
                          'yxy', 'yzy'
                          'zxz', 'zyz'
    extrinsic : bool, optional
        Flag denoting the convention.  If True, the convention is
        extrinsic (passive); if False, the convention is
        instrinsic (active). The default is True.

    Returns
    -------
    numpy.ndarray
        The (3, 3) rotation matrix corresponding to the input specification.

    TODO: add kwarg for unit selection for `tilt_angles`
    TODO: input checks
    """
    axo = _check_axes_order(axes_order)
    if not extrinsic:
        axo = axo.upper()

    return R.from_euler(axo, tilt_angles).as_matrix()


def angles_from_rmat_xyz(rmat):
    """
    Calculate passive x-y-z Euler angles from a rotation matrix.

    Parameters
    ----------
    rmat : TYPE
        DESCRIPTION.

    Returns
    -------
    rx : TYPE
        DESCRIPTION.
    ry : TYPE
        DESCRIPTION.
    rz : TYPE
        DESCRIPTION.

    """
    rmat = _check_is_rmat(rmat)

    # Ignore Gimbal Lock warning. It is okay.
    with ignore_warnings(UserWarning):
        return R.from_matrix(rmat).as_euler('xyz')


def angles_from_rmat_zxz(rmat):
    """
    Calculate active z-x-z Euler angles from a rotation matrix.

    Parameters
    ----------
    rmat : TYPE
        DESCRIPTION.

    Returns
    -------
    alpha : TYPE
        DESCRIPTION.
    beta : TYPE
        DESCRIPTION.
    gamma : TYPE
        DESCRIPTION.

    """
    rmat = _check_is_rmat(rmat)

    # Ignore Gimbal Lock warning. It is okay.
    with ignore_warnings(UserWarning):
        return R.from_matrix(rmat).as_euler('ZXZ')


class RotMatEuler(object):
    def __init__(self, angles, axes_order, extrinsic=True, units=angularUnits):
        """
        Abstraction of a rotation matrix defined by Euler angles.

        Parameters
        ----------
        angles : array_like
            The (3, ) list of Euler angles in RADIANS.
        axes_order : str
            The axes order specification (case-insensitive).  This must be one
            of the following:

                'xyz', 'zyx'
                'zxy', 'yxz'
                'yzx', 'xzy'
                'xyx', 'xzx'
                'yxy', 'yzy'
                'zxz', 'zyz'

        extrinsic : bool, optional
            Flag denoting the convention.  If True, the convention is
            extrinsic (passive); if False, the convention is
            instrinsic (active). The default is True.

        Returns
        -------
        None.

        TODO: add check that angle input is array-like, len() = 3?
        TODO: add check on extrinsic as bool
        """
        self._axes = np.eye(3)
        self._axes_dict = dict(x=0, y=1, z=2)

        # these will be properties
        self._angles = angles
        self._axes_order = _check_axes_order(axes_order)
        self._extrinsic = extrinsic
        if units.lower() not in periodDict.keys():
            raise RuntimeError("angular units '%s' not understood" % units)
        self._units = units

    @property
    def angles(self):
        return self._angles

    @angles.setter
    def angles(self, x):
        x = np.atleast_1d(x).flatten()
        if len(x) == 3:
            self._angles = x
        else:
            raise RuntimeError("input must be array-like with __len__ = 3")

    @property
    def axes_order(self):
        return self._axes_order

    @axes_order.setter
    def axes_order(self, x):
        axo = _check_axes_order(x)
        self._axes_order = axo

    @property
    def extrinsic(self):
        return self._extrinsic

    @extrinsic.setter
    def extrinsic(self, x):
        if isinstance(x, bool):
            self._extrinsic = x
        else:
            raise RuntimeError("input must be a bool")

    @property
    def units(self):
        return self._units

    @units.setter
    def units(self, x):
        if isinstance(x, str) and x in periodDict.keys():
            if self._units != x:
                # !!! we are changing units; update self.angles
                self.angles = conversion_to_dict[x] * np.asarray(self.angles)
            self._units = x
        else:
            raise RuntimeError("input must be 'degrees' or 'radians'")

    @property
    def rmat(self):
        """
        Return the rotation matrix.

        As calculated from angles, axes_order, and convention.

        Returns
        -------
        numpy.ndarray
            The (3, 3) proper orthogonal matrix according to the specification.

        """
        angs_in = self.angles
        if self.units == 'degrees':
            angs_in = conversion_to_dict['radians'] * angs_in
        self._rmat = make_rmat_euler(angs_in, self.axes_order, self.extrinsic)
        return self._rmat

    @rmat.setter
    def rmat(self, x):
        """
        Update class via input rotation matrix.

        Parameters
        ----------
        x : array_like
            A (3, 3) array to be interpreted as a rotation matrix.

        Returns
        -------
        None
        """
        rmat = _check_is_rmat(x)
        self._rmat = rmat

        axo = self.axes_order
        if not self.extrinsic:
            axo = axo.upper()

        # Ignore Gimbal Lock warning. It is okay.
        with ignore_warnings(UserWarning):
            self._angles = R.from_matrix(rmat).as_euler(axo, self.units == 'degrees')

    @property
    def exponential_map(self):
        """
        The matrix invariants of self.rmat as exponential map parameters

        Returns
        -------
        NDArray[np.float64]
            The (3, ) array representing the exponential map parameters of
            the encoded rotation (self.rmat).

        """
        phi, n = angleAxisOfRotMat(self.rmat)
        return phi * n.flatten()

    @exponential_map.setter
    def exponential_map(self, x):
        """
        Updates encoded rotation via exponential map parameters

        Parameters
        ----------
        x : array_like
            The (3, ) vector representing exponential map parameters of a
            rotation.

        Returns
        -------
        None.

        Notes
        -----
        Updates the encoded rotation from expoential map parameters via
        self.rmat property
        """
        x = np.atleast_1d(x).flatten()
        assert len(x) == 3, "input must have exactly 3 elements"
        self.rmat = rotMatOfExpMap(x.reshape(3, 1))  # use local func


#
#  ==================== Fiber
#


def distanceToFiber(c: ArrayLike, s: ArrayLike, q: np.ndarray, qsym: np.ndarray,
                    centrosymmetry: bool = False, bmatrix: np.ndarray = I3) -> np.ndarray:
    """Smallest angle (radians) from each orientation to the fiber taking c to s.

    c is a reciprocal-lattice direction and s a sample direction, each a
    3-vector. q and qsym contain quaternion columns. With centrosymmetry,
    both senses of the plane normal contribute to the minimum.
    """
    crystal, sample = np.asarray(c), np.asarray(s)
    if len(crystal) != 3 or len(sample) != 3:
        raise RuntimeError('c and/or s are not 3-vectors')
    normals = applySym(unitVector(np.dot(bmatrix, crystal)), qsym, centrosymmetry)
    direction = unitVector(sample.reshape(3, 1))
    count, multiplicity = q.shape[1], normals.shape[1]
    rotations = rotMatOfQuat(q)
    if count == 1:
        cosine = np.dot(direction.T, np.dot(rotations, normals)).max()
    else:
        rotated = multMatArray(rotations, np.tile(normals, (count, 1, 1)))
        rows = rotated.swapaxes(1, 2).reshape(count * multiplicity, 3)
        cosine = np.dot(direction.T, rows.T).reshape(count, multiplicity).max(1)
    return arccosSafe(np.array(cosine))


def _prepare_fiber(hkl: ArrayLike, b_matrix: np.ndarray, divisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the rotations around a crystal plane normal for all its measured spots."""
    crystal = unitVector(np.dot(b_matrix, np.asarray(hkl).reshape(3, 1)))
    phi = np.arange(divisions) * (2 * np.pi / float(divisions))
    quats = quatOfAngleAxis(phi, np.tile(crystal[:, 0], (divisions, 1)).T)
    return crystal, quatProductMatrix(quats, 'right')


def _sample_fiber(crystal: np.ndarray, rotations: np.ndarray, sample: ArrayLike) -> np.ndarray:
    axis = unitVector(np.asarray(sample).reshape(3, 1)) + crystal
    norm = columnNorm(axis).squeeze()
    axis = axis / norm if norm > cnst.sqrt_epsf else nullSpace(crystal)[:, :1]
    return np.dot(rotations, np.vstack((np.zeros(1), axis))).transpose(2, 1, 0)


def discreteFiber(c: ArrayLike, s: ArrayLike, B: np.ndarray = I3, ndiv: int = 120,
                  invert: bool = False, csym: str | np.ndarray | None = None,
                  ssym: str | np.ndarray | None = None) -> list[np.ndarray]:
    """Sample ndiv orientations mapping reciprocal-lattice direction c to sample direction s.

    Return a one-element list of scalar-first quaternion columns. B maps the
    HKL to crystal coordinates. csym selects the crystal fundamental region.
    The historical invert argument is accepted for compatibility.
    """
    fiber = _sample_fiber(*_prepare_fiber(c, B, ndiv), s)
    if csym is None:
        return [fixQuat(fiber).squeeze()]
    return [toFundamentalRegion(fiber.squeeze(), crysSym=csym, sampSym=ssym)]


def mapAngle(
    ang: ArrayLike,
    ang_range: Optional[Sequence[float] | NDArray[np.float64]] = None,
    units: Literal['degrees', 'radians'] = angularUnits,
) -> NDArray[np.float64]:
    """Map an angle into a specified period"""
    if units == 'degrees':
        period = 360.0
    elif units == 'radians':
        period = 2.0 * np.pi
    else:
        raise RuntimeError("unknown angular units: " + units)

    angles = np.atleast_1d(np.asarray(ang, dtype=np.float64))
    if not np.isfinite(angles).all():
        angles = np.nan_to_num(angles)

    min_val = -period / 2
    max_val = period / 2

    # if we have a specified angular range, use that
    if ang_range is not None:
        ang_range = np.atleast_1d(np.asarray(ang_range, dtype=np.float64))

        min_val = ang_range.min()
        max_val = ang_range.max()

        width = max_val - min_val
        if width != period and not np.allclose(width, period):
            raise RuntimeError('range is incomplete!')

    val = np.mod(angles - min_val, max_val - min_val) + min_val
    # Map to the closer value on the boundary: angles landing exactly on the
    # lower edge that started above it belong to the upper edge. Consumers
    # binning over a full period (e.g. eta-omega map builders) rely on this.
    val[(val == min_val) & (angles > min_val)] = max_val
    return val


# TODO: Delete this function.
def angularDifference_orig(angList0, angList1, units=angularUnits):  # pragma: no cover
    """
    Do the proper (acute) angular difference in the context of a branch cut.

    *) Default angular range in the code is [-pi, pi]
    *) ... maybe more efficient not to vectorize?
    """
    if units == 'radians':
        period = 2 * np.pi
    elif units == 'degrees':
        period = 360.0
    else:
        raise RuntimeError(
            "'%s' is an unrecognized option for angular units!" % (units)
        )

    # take difference as arrays
    diffAngles = np.asarray(angList0) - np.asarray(angList1)

    return np.abs(np.mod(diffAngles + 0.5 * period, period) - 0.5 * period)


def angularDifference_opt(angList0, angList1, units=angularUnits):
    """
    Do the proper (acute) angular difference in the context of a branch cut.

    *) Default angular range in the code is [-pi, pi]
    """
    period = periodDict[units]
    d = np.abs(angList1 - angList0)
    return np.minimum(d, period - d)


angularDifference = angularDifference_opt


def applySym(vec, qsym, csFlag=False, cullPM=False, tol=cnst.sqrt_epsf):
    """
    Apply symmetry group to a single 3-vector (columnar) argument.

    csFlag : centrosymmetry flag
    cullPM : cull +/- flag
    """
    nsym = qsym.shape[1]
    Rsym = rotMatOfQuat(qsym)
    if nsym == 1:
        Rsym = np.array(
            [
                Rsym,
            ]
        )
    allhkl = (
        multMatArray(Rsym, np.tile(vec, (nsym, 1, 1))).swapaxes(1, 2).reshape(nsym, 3).T
    )

    if csFlag:
        allhkl = np.hstack([allhkl, -1 * allhkl])
    _, uid = findDuplicateVectors(allhkl, tol=tol, equivPM=cullPM)

    return allhkl[np.ix_(list(range(3)), uid)]


# =============================================================================
# Symmetry functions
# =============================================================================


def toFundamentalRegion(q: np.ndarray, crysSym: str | np.ndarray = 'Oh',
                        sampSym: str | np.ndarray | None = None) -> np.ndarray:
    """Choose the crystal-symmetry equivalent quaternion closest to the identity.

    Inputs have shape (4, n) or (batch, 4, n). Supply a Laue group name or
    quaternion columns for crystal symmetry. Sample-symmetry reduction raises
    NotImplementedError.
    """
    columns = _quat_columns(q)
    symmetry = quatOfLaueGroup(crysSym) if isinstance(crysSym, str) else crysSym
    equivalent = _symmetry_orbit(columns, symmetry, 'right')
    if sampSym is not None:
        # Validate the sample operators before reporting the unsupported reduction.
        _symmetry_orbit(equivalent, sampSym, 'left')
        raise NotImplementedError
    equivalent = fixQuat(equivalent)
    count, multiplicity = columns.shape[1], symmetry.shape[1]
    scalars = equivalent[0].reshape(count, multiplicity)
    indices = np.argmax(scalars, axis=1) + [i * multiplicity for i in range(count)]
    return _restore_quats(equivalent[:, indices], q.shape)


def _laue_groups() -> dict[str, tuple[str, np.ndarray]]:
    """Proper rotations, in HEXRD operator order and Nye's crystal basis."""
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    identity = [(0., *x)]

    def rotations(order: int, *axes: tuple[float, float, float]) -> list[tuple]:
        step = 2 * np.pi / order
        return [(i * step, *axis) for axis in axes for i in range(1, order)]

    orthorhombic = rotations(2, x, y, z)
    tetragonal = rotations(4, z)
    trigonal = rotations(3, z)
    hexagonal = rotations(6, z)
    basal = rotations(2, x, (-0.5, sq3by2, 0), (-0.5, -sq3by2, 0))
    face_axes = ((1, 1, 0), (-1, 1, 0), (1, 0, 1), (0, 1, 1), (-1, 0, 1), (0, -1, 1))
    body_diagonals = rotations(3, (1, 1, 1), (-1, 1, 1), (-1, -1, 1), (1, -1, 1))
    groups = {
        'ci': ('triclinic', []),
        'c2h': ('monoclinic', rotations(2, y)),
        'd2h': ('orthorhombic', orthorhombic),
        'c4h': ('tetragonal', tetragonal),
        'd4h': ('tetragonal', tetragonal + rotations(2, x, y, *face_axes[:2])),
        'c3i': ('trigonal', trigonal),
        'd3d': ('trigonal', trigonal + basal),
        'c6h': ('hexagonal', hexagonal),
        'd6h': ('hexagonal', hexagonal + basal + rotations(2, (sq3by2, 0.5, 0), y, (-sq3by2, 0.5, 0))),
        'th': ('cubic', orthorhombic + body_diagonals),
        'oh': ('cubic', rotations(4, x, y, z) + body_diagonals + rotations(2, *face_axes)),
    }
    return {tag: (lattice, np.array(identity + operators).T.copy())
            for tag, (lattice, operators) in groups.items()}


_LAUE_GROUPS = _laue_groups()
_LAUE_ALIASES = {'s2': 'ci', 'vh': 'd2h', 's6': 'c3i'}


def _laue_group(tag: str) -> tuple[str, np.ndarray]:
    if not isinstance(tag, str):
        raise RuntimeError("entered flag is not a string!")
    tag = tag.lower()
    try:
        return _LAUE_GROUPS[_LAUE_ALIASES.get(tag, tag)]
    except KeyError:
        raise RuntimeError(f"unrecognized symmetry group {tag!r}; see quatOfLaueGroup") from None


def ltypeOfLaueGroup(tag: str) -> str:
    """Return the lattice type for a Schoenflies Laue group symbol."""
    return _laue_group(tag)[0]


def quatOfLaueGroup(tag: str) -> NDArray[np.float64]:
    """
    Return quaternion representation of requested symmetry group.

    Parameters
    ----------
    tag : str
        A case-insensitive string representing the Schoenflies symbol for the
        desired Laue group.  The 14 available choices are:

              Class           Symbol      N
             -------------------------------
              Triclinic       Ci (S2)     1
              Monoclinic      C2h         2
              Orthorhombic    D2h (Vh)    4
              Tetragonal      C4h         4
                              D4h         8
              Trigonal        C3i (S6)    3
                              D3d         6
              Hexagonal       C6h         6
                              D6h         12
              Cubic           Th          12
                              Oh          24

    Raises
    ------
    RuntimeError
        For invalid symmetry group tag.

    Returns
    -------
    qsym : (4, N) ndarray
        the quaterions associated with each element of the chosen symmetry
        group having n elements (dep. on group -- see INPUTS list above).

    Notes
    -----
    The conventions used for assigning a RHON basis, {x1, x2, x3}, to each
    point group are consistent with those published in Appendix B of [1]_.

    References
    ----------
    [1] Nye, J. F., ``Physical Properties of Crystals: Their
    Representation by Tensors and Matrices'', Oxford University Press,
    1985. ISBN 0198511655
    """
    _, angle_axis = _laue_group(tag)
    return np.array(quatOfAngleAxis(angle_axis[0], angle_axis[1:]).T, order='C').T
