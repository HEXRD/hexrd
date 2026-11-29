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
    return ho2ro(cu2ho(cu))


@njit(cache=True, nogil=True)
def cu2ho(cu: np.ndarray) -> np.ndarray:
    assert np.max(np.abs(cu)) <= ap_2, "point outside cubochoric grid"
    pyramid = getPyramid(cu)
    # Rotate the dominant axis to Z for the Lambert projection.
    iz = 2 if pyramid in (1, 2) else 0 if pyramid in (3, 4) else 1
    ix, iy = (iz + 1) % 3, (iz + 2) % 3
    x, y, z = cu[ix] * sc, cu[iy] * sc, cu[iz] * sc
    result = np.zeros(3)
    if abs(z) < 1e-8:
        return result
    if max(abs(x), abs(y)) < 1e-8:
        result[iz] = constants.pref * z
    else:
        swap = abs(y) > abs(x)
        major, minor = (y, x) if swap else (x, y)
        angle = (np.pi / 12.0) * minor / major
        c, s = np.cos(angle), np.sin(angle)
        q = constants.prek * major / np.sqrt(np.sqrt(2.0) - c)
        T1, T2 = (np.sqrt(2.0) * c - 1.0) * q, np.sqrt(2.0) * s * q
        if swap:
            T1, T2 = T2, T1
        c = T1**2 + T2**2
        s = np.pi * c / (24.0 * z ** 2)
        c = np.sqrt(np.pi) * c / np.sqrt(24.0) / z
        q = np.sqrt(1.0 - s)
        result[ix], result[iy], result[iz] = T1 * q, T2 * q, constants.pref * z - c
    return result

@njit(cache=True, nogil=True)
def ho2ro(ho: np.ndarray) -> np.ndarray:
    return ax2ro(ho2ax(ho))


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
    return np.array([hn[0], hn[1], hn[2], np.pi if abs(s - np.pi) < 1e-8 else s])


@njit(cache=True, nogil=True)
def ax2ro(ax: np.ndarray) -> np.ndarray:
    if np.abs(ax[3]) < 1e-8:
        return np.array([0.0, 0.0, 1.0, 0.0])

    tangent = np.inf if abs(ax[3] - np.pi) < 1e-8 else np.tan(ax[3] * 0.5)
    return np.array([ax[0], ax[1], ax[2], tangent])


@njit(cache=True, nogil=True)
def ro2qu(ro: np.ndarray) -> np.ndarray:
    return ax2qu(ro2ax(ro))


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
