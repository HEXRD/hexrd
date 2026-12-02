"""Handle omega (specimen rotation) metadata

* OmegaWedges class specifies omega metadata in wedges
"""

from os import PathLike
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

from .baseclass import ImageSeries
from .process import ProcessedImageSeries as ProcessedImageSeries


class _Wedge(TypedDict):
    ostart: float
    ostop: float
    nsteps: int
    delta: NotRequired[float]


class OmegaImageSeries(ImageSeries):
    """ImageSeries with omega metadata"""

    DFLT_TOL = 1.0e-6
    TAU = 360

    def __init__(self, ims: ImageSeries) -> None:
        if 'omega' not in ims.metadata:
            raise OmegaSeriesError('Imageseries has no omega metadata')
        self._omega: NDArray[np.float64] = np.asarray(ims.metadata['omega'])
        if self._omega.ndim != 2 or self._omega.shape[1] != 2 or self._omega.size == 0:
            raise OmegaSeriesError('omega metadata must have a nonempty (frames, 2) shape')
        if len(ims) != len(self._omega):
            raise OmegaSeriesError(f'omega array mismatch: array has {len(self._omega)} frames, expecting {len(ims)}')
        super().__init__(ims)
        self._make_wedges()

    def _make_wedges(self, tol: float = DFLT_TOL) -> None:
        om = self.omega
        widths = om[:, 1] - om[:, 0]
        if not np.isfinite(om).all() or np.any(om[:, 1] <= om[:, 0]):
            raise OmegaSeriesError('omega array must be increasing within each frame and finite')
        delta = widths[0]
        starts = [0]
        gaps = np.abs(om[1:, 0] - om[:-1, 1]) > tol
        if np.any(gaps) or np.any(np.abs(widths[1:] - delta) > tol):
            for i, width in enumerate(widths[1:], 1):
                if gaps[i - 1] or abs(width - delta) > tol:
                    starts.append(i)
                    delta = width

        self._omegawedges = OmegaWedges(len(om))
        self._wedge_om = np.empty((len(starts), 3))
        self._wedge_f = np.empty((len(starts), 2), dtype=int)
        for i, (first, end) in enumerate(zip(starts, [*starts[1:], len(om)])):
            start, stop, steps = om[first, 0], om[end - 1, 1], end - first
            self._omegawedges.addwedge(start, stop, steps)
            self._wedge_om[i] = start, stop, (stop - start) / steps
            self._wedge_f[i] = first, steps

    @property
    def omega(self) -> NDArray[np.float64]:
        """return omega range array (nframes, 2)"""
        return self._omega

    @property
    def omegawedges(self) -> 'OmegaWedges':
        """OmegaWedges instance"""
        return self._omegawedges

    @property
    def nwedges(self) -> int:
        """number of omega wedges (angular sections)"""
        return self.omegawedges.nwedges

    def wedge(self, i: int) -> _Wedge:
        """return i'th wedge as a dictionary"""
        d = self.omegawedges.wedges[i]
        d['delta'] = (d['ostop'] - d['ostart']) / d['nsteps']
        return d

    def omega_to_frame(self, om: float) -> tuple[int, int]:
        """Return the frame and first wedge containing omega, or (-1, -1)."""
        for i in range(len(self._wedge_om)):
            start = self._wedge_om[i, 0]
            mapped = start + (om - start) % self.TAU
            if mapped < self._wedge_om[i, 1]:
                frame = int(np.floor((mapped - start) / self._wedge_om[i, 2]))
                return self._wedge_f[i, 0] + min(frame, self._wedge_f[i, 1] - 1), i
        return -1, -1

    def omegarange_to_frames(self, omin: float, omax: float) -> list[int] | tuple[()]:
        """Return frames between angles in one wedge or across a full-turn boundary."""
        f0, w0 = self.omega_to_frame(omin)
        if w0 < 0:
            return ()
        f1, w1 = self.omega_to_frame(omax)
        if w1 < 0:
            return ()
        if w0 == w1 and f1 == f0:
            span = omax - omin
            if abs(span) < self.TAU and span % self.TAU < self._wedge_om[w0, 2]:
                return [f0]
            if abs(self._wedge_om[w0, 1] - self._wedge_om[w0, 0] - self.TAU) < self.DFLT_TOL:
                return [*range(f0, sum(self._wedge_f[w0])), *range(self._wedge_f[w0, 0], f0)]
            return ()
        if w0 == w1 and f1 > f0:
            return list(range(f0, f1 + 1))
        gap = self._wedge_om[w1, 0] - self._wedge_om[w0, 1]
        if np.mod(abs(gap), self.TAU) < self.DFLT_TOL:
            return [*range(f0, sum(self._wedge_f[w0])), *range(self._wedge_f[w1, 0], f1 + 1)]
        return ()


class OmegaWedges:
    """Piecewise linear omega ranges covering a fixed number of frames."""

    def __init__(self, nframes: int) -> None:
        self.nframes = nframes
        self._wedges: list[_Wedge] = []

    @property
    def omegas(self) -> NDArray[np.float64]:
        """Return (start, stop) omega values for every frame, in degrees."""
        if self.nframes != self.wframes:
            raise OmegaSeriesError(
                f'number of frames ({self.nframes}) does not match number of wedge frames ({self.wframes})'
            )
        result = np.zeros((self.nframes, 2))
        start = 0
        for wedge in self.wedges:
            stop = start + wedge['nsteps']
            edges = np.linspace(wedge['ostart'], wedge['ostop'], wedge['nsteps'] + 1)
            frames = slice(start, stop) if 0 <= start <= stop <= self.nframes else range(start, stop)
            result[frames, 0], result[frames, 1] = edges[:-1], edges[1:]
            start = stop
        return result

    @property
    def nwedges(self) -> int:
        return len(self._wedges)

    @property
    def wedges(self) -> list[_Wedge]:
        return self._wedges

    def addwedge(self, ostart: float, ostop: float, nsteps: int, loc: int | None = None) -> None:
        """Insert a wedge at loc, or append it when loc is omitted."""
        self.wedges.insert(self.nwedges if loc is None else loc,
                           {'ostart': ostart, 'ostop': ostop, 'nsteps': nsteps})

    def delwedge(self, i: int) -> None:
        self._wedges.pop(i)

    @property
    def wframes(self) -> int:
        """Number of frames covered by the current wedges."""
        return int(np.sum([w['nsteps'] for w in self.wedges]))

    def save_omegas(self, fname: str | PathLike) -> None:
        """Save the per-frame omega array as a NumPy file."""
        np.save(fname, self.omegas)


class OmegaSeriesError(Exception):
    def __init__(self, value: str) -> None:
        self.value = value

    def __str__(self) -> str:
        return repr(self.value)
