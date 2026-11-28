"""Detector-grouped reflection measurements and the grain least-squares problem."""

from __future__ import annotations

from dataclasses import field
from typing import Any, Mapping, NamedTuple

import numpy as np
from pydantic.dataclasses import dataclass
from scipy import optimize

from hexrd.core import constants, matrixutil as mutil, rotations
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.transforms import xfcapi
from hexrd.hedm.xrdutil import apply_correction_to_wavelength

SpotResults = dict[str, list[list[Any]]]
Transform = tuple[np.ndarray, np.ndarray, float, np.ndarray]


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class ReflectionData:
    """HKL columns (3, n) and measured XY/omega rows (n, 3).

    XY includes distortion and uses instrument lengths; omega uses radians.
    """

    hkls: np.ndarray
    xyo: np.ndarray

    def __post_init__(self) -> None:
        if self.xyo.ndim != 2 or self.xyo.shape[1] != 3:
            raise ValueError('xyo must have shape (n, 3)')
        if self.hkls.shape != (3, len(self.xyo)):
            raise ValueError('hkls must have shape (3, n) matching xyo')

    def __len__(self) -> int:
        return len(self.xyo)

    def select(self, keep: np.ndarray) -> ReflectionData:
        return ReflectionData(self.hkls[:, keep], self.xyo[keep])

    @classmethod
    def from_spots(cls, spots: list[list[Any]]) -> ReflectionData:
        """Read pull_spots summaries once at the extraction boundary."""
        if not spots:
            return cls(np.empty((3, 0)), np.empty((0, 3)))
        return cls(
            np.vstack([s[2] for s in spots]).T,
            np.column_stack(([s[7] for s in spots], [s[6][-1] for s in spots])),
        )

    @classmethod
    def from_spot_table(cls, table: np.ndarray) -> ReflectionData:
        """Read the standard spots_*.out table, including single-row tables."""
        table = np.atleast_2d(table)
        return cls(table[:, 2:5].T, table[:, [15, 16, 12]])


Reflections = Mapping[str, ReflectionData]


class _PanelData(NamedTuple):
    hkls: np.ndarray
    measured: np.ndarray
    reciprocal: np.ndarray
    transform: Transform


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class GrainFitProblem:
    """Fixed geometry and undistorted observations for solve/score/prediction."""

    instrument: HEDMInstrument
    reflections: Reflections
    bmat: np.ndarray
    wavelength: float
    _panels: dict[str, _PanelData] = field(init=False, default_factory=dict, repr=False)
    _measured: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        unknown = set(self.reflections) - self.instrument.detectors.keys()
        if unknown:
            raise ValueError(f'Unknown reflection detectors: {sorted(unknown)}')
        for name, panel in self.instrument.detectors.items():
            data = self.reflections.get(name)
            if data is None or not len(data):
                continue
            measured = data.xyo
            if panel.distortion is not None:
                measured = np.vstack(
                    [panel.distortion.apply(measured[:, :2]).T, measured[:, 2]]
                ).T
            self._panels[name] = _PanelData(
                data.hkls,
                measured,
                np.dot(self.bmat, data.hkls),
                (
                    panel.rmat,
                    panel.tvec.copy(),
                    self.instrument.chi,
                    self.instrument.tvec.copy(),
                ),
            )
        if not self._panels:
            raise ValueError('At least one measured reflection is required')
        object.__setattr__(
            self, '_measured', np.vstack([p.measured for p in self._panels.values()])
        )

    def predict(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict (x, y, omega) rows in the undistorted detector frame."""
        instrument = self.instrument
        rotation = xfcapi.make_rmat_of_expmap(parameters[:3])
        centroid = parameters[3:6].reshape(3, 1)
        stretch = mutil.vecMVToSymm(parameters[6:])
        wavelength = apply_correction_to_wavelength(
            self.wavelength,
            instrument.energy_correction,
            instrument.tvec,
            centroid,
        )
        calculated = {}
        for name, data in self._panels.items():
            rd, td, chi, ts = data.transform
            sample = np.dot(stretch, np.dot(rotation, data.reciprocal))
            crystal = mutil.unitVector(np.dot(rotation.T, sample))
            _, omega = matchOmegas(
                data.measured,
                data.hkls,
                chi,
                rotation,
                self.bmat,
                wavelength,
                vInv=parameters[6:],
                beamVec=instrument.beam_vector,
                etaVec=instrument.eta_vector,
                omePeriod=omega_period,
            )
            xy = xfcapi.gvec_to_xy(
                crystal.T,
                rd,
                xfcapi.make_sample_rmat(chi, omega),
                rotation,
                td,
                ts,
                centroid,
                beam_vec=instrument.beam_vector,
            )
            if np.any(np.isnan(xy)):
                raise RuntimeError(
                    'infeasible pFull: may want to scale back finite difference step size'
                )
            calculated[name] = np.column_stack((xy, omega))
        return calculated

    def residual(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
    ) -> np.ndarray:
        """Flatten detector-ordered (dx, dy, angular distance) rows for MINPACK."""
        panels = self.predict(parameters, omega_period)
        calculated = next(iter(panels.values())) if len(panels) == 1 else np.vstack(list(panels.values()))
        calculated[:, :2] -= self._measured[:, :2]
        calculated[:, 2] = rotations.angularDifference(
            calculated[:, 2], self._measured[:, 2]
        )
        return calculated.ravel()

    def chisq(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
        parameter_count: int = 12,
    ) -> float:
        residual = self.residual(parameters, omega_period)
        denominator = residual.size - parameter_count - 1.0
        return float((1.0 / denominator if denominator else 1.0) * sum(residual**2))

    def fit(
        self,
        parameters: np.ndarray,
        vary: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        xtol: float = np.sqrt(np.finfo(float).eps),
        ftol: float = np.sqrt(np.finfo(float).eps),
    ) -> np.ndarray:
        """Refine in place with historical settings and unmapped omega branches."""
        vary = np.ones(12, dtype=bool) if vary is None else vary
        scale = np.ones(12) if scale is None else scale

        def objective(values: np.ndarray) -> np.ndarray:
            parameters[vary] = values
            return self.residual(parameters)

        fitted, _ = optimize.leastsq(
            objective,
            parameters[vary],
            diag=1.0 / scale[vary].flatten(),
            factor=0.1,
            xtol=xtol,
            ftol=ftol,
        )
        parameters[vary] = fitted
        return parameters


bVec_ref, eta_ref = constants.beam_vec, constants.eta_vec
vInv_ref = np.r_[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def matchOmegas(
    xyo_det: np.ndarray,
    hkls_idx: np.ndarray,
    chi: float,
    rMat_c: np.ndarray,
    bMat: np.ndarray,
    wavelength: float,
    vInv: np.ndarray = vInv_ref,
    beamVec: np.ndarray = bVec_ref,
    etaVec: np.ndarray = eta_ref,
    omePeriod: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each measured omega to the nearer oscillation-angle solution."""
    measured = xyo_det[:, 2]
    angles = xfcapi.oscill_angles_of_hkls(
        hkls_idx.T,
        chi,
        rMat_c,
        bMat,
        wavelength,
        v_inv=vInv,
        beam_vec=beamVec,
        eta_vec=etaVec,
    )
    if np.any(np.isnan(angles[0])):
        invalid = np.flatnonzero(np.isnan(angles[0][:, 0]))
        families = ''.join('%d  %d  %d\n' % tuple(hkls_idx[:, i]) for i in invalid)
        raise RuntimeError(
            'Infeasible parameters for hkls:\n'
            + families
            + 'you may need to deselect this hkl family.'
        )
    first, second = (a[:, 2] for a in angles)
    if omePeriod is not None:
        measured = rotations.mapAngle(measured, omePeriod)
        first, second = rotations.mapAngle(first, omePeriod), rotations.mapAngle(second, omePeriod)
    distances = rotations.angularDifference(measured, np.stack((first, second)))
    # A stable two-way sort keeps solution zero on ties and sorts NaNs last.
    choose_second = (distances[1] < distances[0]) | (np.isnan(distances[0]) & ~np.isnan(distances[1]))
    return np.stack((~choose_second, choose_second)), np.where(choose_second, second, first)
