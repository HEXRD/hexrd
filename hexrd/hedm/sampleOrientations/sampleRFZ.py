from collections import deque
from typing import Callable

import numpy as np
import numba
from numba import prange

from hexrd.hedm.sampleOrientations.conversions import cu2ro, ro2qu
from hexrd.hedm.sampleOrientations.rfz import insideFZ
from hexrd.core import constants


@numba.njit(cache=True, nogil=True, parallel=True)
def _layers(pgnum: int, limit: int, delta: float, shift: float, ap_2: float,
            first: int, stop: int, paired: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cubic = constants.FZtypeArray[pgnum - 1] == 4
    side = 2 * limit + 1
    counts = np.zeros(stop - first, dtype=np.int64)
    values = np.empty((len(counts), side**2, 4))
    mirrors = np.empty((len(counts) if paired else 0, side**2, 4))
    for slab in prange(len(counts)):
        x = (first + slab + shift) * delta
        reflect = cubic and shift == 0 and x != 0
        quadrant = np.empty((limit + 1 if reflect else 0, limit + 1, 4))
        if reflect:
            for j in range(1, limit + 1):
                for k in range(1, limit + 1):
                    ro = cu2ro(np.array([x, j*delta, k*delta]))
                    if insideFZ(ro, pgnum):
                        quadrant[j, k] = ro2qu(ro)
                    else:
                        quadrant[j, k, 0] = np.nan
        count = 0
        for j in range(-limit, limit + 1):
            y = (j + shift) * delta
            for k in range(-limit, limit + 1):
                z = (k + shift) * delta
                if reflect and j and k:
                    q = quadrant[abs(j), abs(k)]
                    if np.isnan(q[0]):
                        continue
                    if q[1] != 0 and q[2] != 0 and q[3] != 0:
                        qy, qz = (-q[2] if j < 0 else q[2]), (-q[3] if k < 0 else q[3])
                        values[slab, count] = q[0], q[1], qy, qz
                        if paired:
                            mirrors[slab, count] = q[0], -q[1], qy, qz
                        count += 1
                        continue
                if max(abs(x), abs(y), abs(z)) <= ap_2:
                    ro = cu2ro(np.array([x, y, z]))
                    if insideFZ(ro, pgnum):
                        values[slab, count] = ro2qu(ro)
                        if paired and x != 0:
                            # Compute coordinate planes directly to preserve signed zeros.
                            mirrors[slab, count] = ro2qu(cu2ro(np.array([-x, y, z])))
                        count += 1
        counts[slab] = count
    return values, mirrors, counts


def _sample(pgnum: int, N: int, delta: float, shift: float, ap_2: float,
            progress: Callable | None = None) -> np.ndarray:
    # At half the cubochoric radius the rotation already exceeds the cubic bound
    # 2 atan(sqrt(3) tan(pi/8)), including insideCubicFZ's tolerance.
    cubic = constants.FZtypeArray[pgnum - 1] == 4 and delta > 0
    limit = min(N, int(np.ceil(.5*ap_2/delta + abs(shift)))) if cubic else N
    paired = cubic and shift == 0
    step = max(numba.get_num_threads(), 1_048_576 // (2*limit+1)**2)
    layers = range(0 if paired else -limit, limit+1, step)
    slabs: deque[np.ndarray] = deque()
    for first in progress(layers) if progress is not None else layers:
        values, mirror, counts = _layers(pgnum, limit, delta, shift, ap_2,
                                         first, min(first+step, limit+1), paired)
        for i, count in enumerate(counts):
            if count:
                slabs.append(values[i, :count].copy())
                if paired and first+i:
                    slabs.appendleft(mirror[i, :count].copy())
        del values, mirror
    # Release slabs as their rows enter the final grid. Holding both complete
    # copies costs another 2.38 GiB for a 0.25-degree cubic search.
    result = np.empty((sum(len(slab) for slab in slabs), 4))
    offset = 0
    while slabs:
        slab = slabs.popleft()
        result[offset:offset + len(slab)] = slab
        offset += len(slab)
    return result


class sampleRFZ:
    """Sample scalar-first quaternions in a point group's fundamental zone in HEXRD's crystal frame.

    Uses the equal-volume cubochoric grid of Singh and De Graef (2016),
    MSMSE 24, 085013. Spacing is in degrees. Default grids contain the origin,
    and special grids sample cell midpoints. Setting a parameter regenerates
    the orientations. An optional progress wrapper receives the slab iterator.
    """

    pgnum: int
    sampling_type: str
    avg_ang_spacing: float

    def __init__(self, pgnum: int, sampling_type: str = 'default',
                 average_angular_spacing: float = 3.0, progress: Callable | None = None) -> None:
        self._progress = progress
        self.ap_2 = constants.cuA_2
        self.pgnum = pgnum
        self.sampling_type = sampling_type
        self.avg_ang_spacing = average_angular_spacing

    def sampling_N(self) -> np.int32:
        """Number of cubochoric grid steps from Singh and De Graef, equations 9–10."""
        scale, offset = {'default': (131.97049, .03732), 'special': (125.70471, .07127)}[
            self.sampling_type.lower()]
        step = self.avg_ang_spacing - offset
        n = np.rint(scale / step) if step > 0 else 0
        if not 1 <= n <= np.iinfo(np.int32).max:
            raise ValueError(f'Angular spacing {self.avg_ang_spacing}° gives no representable cubochoric grid')
        return np.int32(n)

    def sample(self) -> None:
        n = self.cubN
        self.orientations = _sample(self.pgnum, int(n), self.ap_2 / n, self.shift, self.ap_2, self._progress)

    def sample_if_possible(self) -> None:
        required_attributes = ('pgnum', 'avg_ang_spacing', 'sampling_type')
        if not all(hasattr(self, x) for x in required_attributes):
            return

        self.sample()

    def __setattr__(self, name: str, value: object) -> None:
        if name not in ('pgnum', 'sampling_type', 'avg_ang_spacing'):
            object.__setattr__(self, name, value)
            return
        if name == 'pgnum' and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= 32):
            raise ValueError('Crystallographic point group number must be an integer from 1 to 32')
        if name == 'sampling_type':
            if not isinstance(value, str) or value.lower() not in ('default', 'special'):
                raise ValueError(f'Unknown sampling type {value!r}')
            value = value.lower()
        previous = self.__dict__.get(name)
        object.__setattr__(self, name, value)
        try:
            self.sample_if_possible()
        except BaseException:
            if previous is None:
                del self.__dict__[name]
            else:
                self.__dict__[name] = previous
            raise

    @property
    def cubN(self) -> np.int32:
        return self.sampling_N()

    @property
    def shift(self) -> float:
        if self.sampling_type == 'default':
            return 0.0
        elif self.sampling_type == 'special':
            return 0.5
        raise ValueError(f'Unknown sampling type {self.sampling_type!r}')

    @property
    def delta(self) -> float:
        return self.ap_2 / self.cubN
