import numpy as np
from numba import njit
from hexrd.core import constants

ap_2 = constants.cuA_2
sc = constants.sc


@njit(cache=True, nogil=True)
def getPyramid(xyz: np.ndarray) -> int | None:
    x, y, z = xyz
    if abs(x) <= abs(z) and abs(y) <= abs(z):
        return 1 if z >= 0 else 2
    if abs(z) <= abs(x) and abs(y) <= abs(x):
        return 3 if x >= 0 else 4
    if abs(x) <= abs(y) and abs(z) <= abs(y):
        return 5 if y >= 0 else 6
    return None


@njit(cache=True, nogil=True)
def cu2ro(cu: np.ndarray) -> np.ndarray:
    ho = cu2ho(cu)
    return ho2ro(ho)


@njit(cache=True, nogil=True)
def cu2ho(cu: np.ndarray) -> np.ndarray:
    ma = np.max(np.abs(cu))
    assert ma <= ap_2, "point outside cubochoric grid"
    pyd = getPyramid(cu)

    if pyd == 1 or pyd == 2:
        sXYZ = cu
    elif pyd == 3 or pyd == 4:
        sXYZ = np.array([cu[1], cu[2], cu[0]])
    else:  # Finite in-cube points belong to one of the six pyramids.
        sXYZ = np.array([cu[2], cu[0], cu[1]])

    xyz = sXYZ * sc
    ma = abs(xyz[2])
    if ma < 1e-8:
        return np.array([0.0, 0.0, 0.0])

    ma2 = max(abs(xyz[0]), abs(xyz[1]))
    if ma2 < 1e-8:
        LamXYZ = np.array([0.0, 0.0, constants.pref * xyz[2]])

    else:
        swap = abs(xyz[1]) > abs(xyz[0])
        major, minor = (xyz[1], xyz[0]) if swap else (xyz[0], xyz[1])
        angle = (np.pi / 12.0) * minor / major
        c, s = np.cos(angle), np.sin(angle)
        q = constants.prek * major / np.sqrt(np.sqrt(2.0) - c)
        T1, T2 = (np.sqrt(2.0) * c - 1.0) * q, np.sqrt(2.0) * s * q
        if swap:
            T1, T2 = T2, T1
        c = T1**2 + T2**2
        s = np.pi * c / (24.0 * xyz[2] ** 2)
        c = np.sqrt(np.pi) * c / np.sqrt(24.0) / xyz[2]
        q = np.sqrt(1.0 - s)
        LamXYZ = np.array([T1 * q, T2 * q, constants.pref * xyz[2] - c])

    if pyd == 1 or pyd == 2:
        return LamXYZ
    elif pyd == 3 or pyd == 4:
        return np.array([LamXYZ[2], LamXYZ[0], LamXYZ[1]])
    else:
        return np.array([LamXYZ[1], LamXYZ[2], LamXYZ[0]])


@njit(cache=True, nogil=True)
def ho2ro(ho: np.ndarray) -> np.ndarray:
    ax = ho2ax(ho)
    return ax2ro(ax)


@njit(cache=True, nogil=True)
def ho2ax(ho: np.ndarray) -> np.ndarray:
    hmag = np.linalg.norm(ho[:]) ** 2
    if hmag < 1e-8:
        return np.array([0.0, 0.0, 1.0, 0.0])
    hm = hmag
    hn = ho / np.sqrt(hmag)
    s = constants.tfit[0] + constants.tfit[1] * hmag
    for ii in range(2, 21):
        hm = hm * hmag
        s = s + constants.tfit[ii] * hm
    s = 2.0 * np.arccos(s)
    diff = np.abs(s - np.pi)
    if diff < 1e-8:
        return np.array([hn[0], hn[1], hn[2], np.pi])
    else:
        return np.array([hn[0], hn[1], hn[2], s])


@njit(cache=True, nogil=True)
def ax2ro(ax: np.ndarray) -> np.ndarray:
    if np.abs(ax[3]) < 1e-8:
        return np.array([0.0, 0.0, 1.0, 0.0])

    elif np.abs(ax[3] - np.pi) < 1e-8:
        return np.array([ax[0], ax[1], ax[2], np.inf])

    else:
        return np.array([ax[0], ax[1], ax[2], np.tan(ax[3] * 0.5)])


@njit(cache=True, nogil=True)
def ro2qu(ro: np.ndarray) -> np.ndarray:
    ax = ro2ax(ro)
    return ax2qu(ax)


@njit(cache=True, nogil=True)
def ro2ax(ro: np.ndarray) -> np.ndarray:
    if np.abs(ro[3]) < 1e-8:
        return np.array([0.0, 0.0, 1.0, 0.0])
    elif ro[3] == np.inf:
        return np.array([ro[0], ro[1], ro[2], np.pi])
    else:
        ang = 2.0 * np.arctan(ro[3])
        mag = 1.0 / np.linalg.norm(ro[0:3])
        return np.array([ro[0] * mag, ro[1] * mag, ro[2] * mag, ang])


@njit(cache=True, nogil=True)
def ax2qu(ro: np.ndarray) -> np.ndarray:
    if np.abs(ro[3]) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    else:
        c = np.cos(ro[3] * 0.5)
        s = np.sin(ro[3] * 0.5)
        return np.array([c, ro[0] * s, ro[1] * s, ro[2] * s])
