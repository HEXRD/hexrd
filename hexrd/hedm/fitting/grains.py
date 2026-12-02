"""Detector-grouped reflection measurements and the grain least-squares problem."""

from __future__ import annotations

from dataclasses import field
from functools import cached_property, lru_cache
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
from pydantic.dataclasses import dataclass
from scipy import optimize

from hexrd.core import constants, matrixutil as mutil, rotations
from hexrd.core.extensions import transforms as native
from hexrd.core.instrument import CylindricalDetector, HEDMInstrument
from hexrd.core.transforms import xfcapi
from hexrd.hedm.xrdutil import apply_correction_to_wavelength

SpotResults = dict[str, list[list[Any]]]


class GrainFitError(RuntimeError):
    """The observations or solver could not determine the requested grain parameters."""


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
    detector_rotation: np.ndarray
    detector_translation: np.ndarray
    chi: float
    stage_translation: np.ndarray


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
            if isinstance(panel, CylindricalDetector):
                raise NotImplementedError('grain refinement requires planar detectors')
            measured = data.xyo
            if panel.distortion is not None:
                measured = np.vstack((panel.distortion.apply(measured[:, :2]).T, measured[:, 2])).T
            self._panels[name] = _PanelData(
                data.hkls, measured, np.dot(self.bmat, data.hkls), panel.rmat,
                panel.tvec.flatten(), self.instrument.chi, self.instrument.tvec.flatten(),
            )
        if not self._panels:
            raise ValueError('At least one measured reflection is required')
        object.__setattr__(self, '_measured', np.vstack([p.measured for p in self._panels.values()]))

    @cached_property
    def _hkl_sources(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Distinct HKL rows and their observation indices for native float64 fits."""
        sources = {}
        for name, panel in self._panels.items():
            if panel.reciprocal.dtype == np.float64:
                rows = np.ascontiguousarray(panel.hkls.T, dtype=np.float64)
                # Byte keys preserve signed zeros and NaN representations.
                unique, indices = np.unique(rows.view('V24').ravel(), return_inverse=True)
                sources[name] = unique.view(np.float64).reshape(-1, 3), indices
        return sources

    def predict(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict (x, y, omega) rows in the undistorted detector frame."""
        return self._calculate(parameters, omega_period, residual=False)

    def _calculate(
        self, parameters: np.ndarray, omega_period: np.ndarray | list[float] | None,
        *, residual: bool,
    ) -> dict[str, np.ndarray]:
        instrument = self.instrument
        centroid, inverse_stretch = parameters[3:6], parameters[6:]
        rotation = None
        native_fit = (residual and omega_period is None and self._measured.dtype == np.float64
                      and type(parameters) is np.ndarray and parameters.dtype == np.float64
                      and parameters.shape == (12,))
        evaluate = native._GrainResidual(parameters) if native_fit else None
        beam = instrument.beam_vector.ravel()
        wavelength = apply_correction_to_wavelength(
            self.wavelength, instrument.energy_correction, instrument.tvec, centroid
        )
        calculated = {}
        start = 0
        for name, data in self._panels.items():
            end = start + len(data.measured)
            reference = self._measured[start:end]
            start = end
            if evaluate is not None and name in self._hkl_sources:
                unique, indices = self._hkl_sources[name]
                rows = evaluate(
                    data.reciprocal, data.hkls.T, unique, indices, self.bmat, wavelength,
                    instrument.eta_vector.ravel(), data.measured, reference, data.chi, data.detector_rotation,
                    data.detector_translation, data.stage_translation, beam,
                )
                if rows is not None:
                    calculated[name] = rows
                    continue
            if rotation is None:
                rotation = xfcapi.make_rmat_of_expmap(parameters[:3])
                stretch = mutil.vecMVToSymm(inverse_stretch)
            crystal = rotation.T.dot(stretch.dot(rotation.dot(data.reciprocal)))
            geometry = (data.chi, data.detector_rotation, rotation, data.detector_translation,
                        data.stage_translation, centroid, beam)
            _, omega = matchOmegas(
                data.measured, data.hkls, data.chi, rotation, self.bmat, wavelength,
                vInv=inverse_stretch, beamVec=beam, etaVec=instrument.eta_vector,
                omePeriod=omega_period,
            )
            rows = native._projectGrain(crystal, omega, *geometry)
            if residual:
                rows[:, :2] -= reference[:, :2]
                rows[:, 2] = rotations.angularDifference(rows[:, 2], reference[:, 2])
            calculated[name] = rows
        return calculated

    def residual(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
    ) -> np.ndarray:
        """Flatten detector-ordered (dx, dy, angular distance) rows for MINPACK."""
        panels = self._calculate(parameters, omega_period, residual=True)
        calculated = next(iter(panels.values())) if len(panels) == 1 else np.vstack(list(panels.values()))
        return calculated.ravel()

    def chisq(
        self,
        parameters: np.ndarray,
        omega_period: np.ndarray | list[float] | None = None,
        parameter_count: int = 12,
    ) -> float:
        squares = self.residual(parameters, omega_period) ** 2
        denominator = squares.size - parameter_count - 1.0
        # Preserve the historical left-to-right sum, including its rounding.
        total = np.add.accumulate(squares, out=squares)[-1]
        return float((1.0 / denominator if denominator else 1.0) * total)

    def fit(
        self,
        parameters: np.ndarray,
        vary: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        xtol: float = np.sqrt(np.finfo(float).eps),
        ftol: float = np.sqrt(np.finfo(float).eps),
    ) -> np.ndarray:
        """Refine in place with historical settings and unmapped omega branches."""
        selected = slice(None) if vary is None else vary
        scale = np.ones(12) if scale is None else scale
        if parameters[selected].size == 12:
            hkls = np.hstack([panel.hkls for panel in self._panels.values()])
            if np.linalg.matrix_rank(hkls) < 3:
                raise GrainFitError('the measured HKLs do not span three dimensions for a twelve-parameter fit')
        trial = parameters.copy()

        @lru_cache(maxsize=1)
        def evaluate(key: bytes) -> np.ndarray:
            # MINPACK repeats identical initial evaluations while checking the objective.
            return self.residual(trial)

        def objective(values: np.ndarray) -> np.ndarray:
            trial[selected] = values
            return evaluate(trial.tobytes())

        fitted, status = optimize.leastsq(
            objective,
            parameters[selected],
            diag=1.0 / scale[selected].ravel(),
            factor=0.1,
            xtol=xtol,
            ftol=ftol,
        )
        if status not in (1, 2, 3, 4) or not np.isfinite(fitted).all():
            raise GrainFitError(f'least-squares refinement failed (MINPACK status {status})')
        parameters[selected] = fitted
        return parameters


bVec_ref, eta_ref = constants.beam_vec, constants.eta_vec
vInv_ref = constants.identity_6x1.copy()


def matchOmegas(
    xyo_det: np.ndarray,
    hkls_idx: np.ndarray,
    chi: float,
    rMat_c: np.ndarray,
    bMat: np.ndarray,
    wavelength: float,
    vInv: np.ndarray | None = vInv_ref,
    beamVec: np.ndarray = bVec_ref,
    etaVec: np.ndarray = eta_ref,
    omePeriod: np.ndarray | Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each measured omega to the nearer oscillation-angle solution."""
    first, second = native._grainOmegaSolutions(
        hkls_idx.T, chi, rMat_c, bMat, wavelength,
        vInv_ref if vInv is None else np.ravel(vInv),
        np.ravel(beamVec), np.ravel(etaVec),
    )
    if np.isnan(first).any():
        invalid = np.flatnonzero(np.isnan(first[:, 0]))
        families = ''.join('%d  %d  %d\n' % tuple(hkls_idx[:, i]) for i in invalid)
        raise RuntimeError(
            'Infeasible parameters for hkls:\n'
            + families
            + 'you may need to deselect this hkl family.'
        )
    measured, first, second = xyo_det[:, 2], first[:, 2], second[:, 2]
    if measured.shape != first.shape:
        measured, first, second = np.broadcast_arrays(measured, first, second)
    if omePeriod is not None:
        measured, first, second = rotations.mapAngle((measured, first, second), omePeriod)
    return native._closestOmegas(measured, first, second)
