import numpy as np
import numba

from hexrd.core.constants import FZtypeArray, FZorderArray
from hexrd.core import constants


@numba.njit(cache=True, nogil=True)
def getFZtypeandOrder(pgnum: int) -> np.ndarray:
    FZtype = FZtypeArray[pgnum - 1]
    FZorder = FZorderArray[pgnum - 1]
    return np.array([FZtype, FZorder])


@numba.njit(cache=True, nogil=True)
def insideCyclicFZ(ro: np.ndarray, FZorder: int) -> bool:
    axis = ro[1] if FZorder == 2 else ro[2]
    return axis == 0.0 if ro[3] == np.inf else abs(axis * ro[3]) <= constants.BP[FZorder - 1]


@numba.njit(cache=True, nogil=True)
def insideDihedralFZ(ro: np.ndarray, FZorder: int) -> bool:
    if not np.isfinite(ro[3]):
        return False
    x, y, z = ro[:3] * ro[3]
    if not abs(z) <= constants.BP[FZorder - 1]:
        return False
    if FZorder == 2:
        return abs(x) <= 1 and abs(y) <= 1
    s = np.sqrt(3.0) / 2
    if FZorder == 3:
        # HEXRD's trigonal crystal frame has a twofold axis along x.
        return abs(.5*x + s*y) <= 1 and abs(.5*x - s*y) <= 1 and abs(x) <= 1
    if FZorder == 4:
        r = 1. / np.sqrt(2.)
        return abs(x) <= 1 and abs(y) <= 1 and r*abs(x+y) <= 1 and r*abs(x-y) <= 1
    if FZorder == 6:
        return (abs(.5*x+s*y) < 1 and abs(s*x+.5*y) < 1 and abs(.5*x-s*y) < 1
                and abs(s*x-.5*y) < 1 and abs(x) <= 1 and abs(y) <= 1)
    raise ValueError('Dihedral order must be 2, 3, 4 or 6')


@numba.njit(cache=True, nogil=True)
def insideCubicFZ(ro: np.ndarray, kwrd: str) -> bool:
    x, y, z = abs(ro[0]*ro[3]), abs(ro[1]*ro[3]), abs(ro[2]*ro[3])
    return (kwrd != 'oct' or max(x, y, z) - constants.BP[3] <= 1e-8) and x+y+z-1 <= 1e-8


@numba.njit(cache=True, nogil=True)
def insideFZ(ro: np.ndarray, pgnum: int) -> bool:
    kind, order = FZtypeArray[pgnum - 1], FZorderArray[pgnum - 1]
    if kind == 0:
        return True
    if kind == 1:
        return insideCyclicFZ(ro, order)
    if ro[3] == np.inf:
        return False
    if kind == 2:
        return insideDihedralFZ(ro, order)
    return insideCubicFZ(ro, 'oct' if kind == 4 else 'tet')
