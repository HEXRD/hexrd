"""Single-crystal calibration from detector positions and rotation angles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast
import logging

import numpy as np

from hexrd.core import matrixutil as mutil
from hexrd.core.rotations import angularDifference
from hexrd.core.transforms import xfcapi
from hexrd.hedm import xrdutil

from hexrd.core.fitting.calibration.abstract_grain import AbstractGrainCalibrator
from hexrd.core.fitting.calibration.lmfit_param_handling import (
    DEFAULT_EULER_CONVENTION,
    EULER_CONVENTION_TYPES,
)
from hexrd.hedm.fitting import grains as grainutil

if TYPE_CHECKING:
    from hexrd.core.instrument import HEDMInstrument
    from hexrd.core.material.material import Material

logger = logging.getLogger(__name__)


PanelPicks = Mapping[str, Sequence[np.ndarray]]


class GrainCalibrator(AbstractGrainCalibrator):
    """HEDM grain calibration with measured (x, y, omega) picks per detector."""

    type = 'grain'

    def __init__(
        self, instr: HEDMInstrument, material: Material, grain_params: np.ndarray,
        ome_period: Sequence[float] | np.ndarray | None, index: int = 0,
        default_refinements: Sequence[bool] | None = None, calibration_picks: dict | None = None,
        euler_convention: EULER_CONVENTION_TYPES = DEFAULT_EULER_CONVENTION,
    ) -> None:
        super().__init__(instr, material, grain_params, default_refinements, calibration_picks, euler_convention)
        self.ome_period = ome_period
        self.index = index

    @property
    def name(self) -> str:
        return f'{self.material.name}_{self.index}'

    def autopick_points(self) -> None:
        raise NotImplementedError

    def _evaluate(self, data: dict | None = None) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
        if data is None:
            data = self.data_dict
        assert data is not None
        hkls, picks = {}, {}
        for name in self.instr.detectors:
            xyo = np.asarray(data['pick_xys'][name], dtype=float)
            valid = ~np.isnan(xyo[:, 0])
            hkls[name] = [np.asarray(data['hkls'][name], dtype=int)[valid, :]]
            picks[name] = [xyo[valid, :]]
        return hkls, picks

    def residual(self, calibration_data: dict | None = None) -> np.ndarray:
        hkls, picks = self._evaluate(calibration_data)
        return cast(np.ndarray, sxcal_obj_func(
            [self.grain_params], self.instr, picks, hkls, self.bmatx, self.ome_period,
        ))

    def model(self) -> dict[str, list[np.ndarray]]:
        hkls, picks = self._evaluate()
        return cast(dict[str, list[np.ndarray]], sxcal_obj_func(
            [self.grain_params], self.instr, picks, hkls, self.bmatx, self.ome_period, sim_only=True,
        ))


def sxcal_obj_func(
    grain_params: Sequence[np.ndarray], instr: HEDMInstrument, xyo_det: PanelPicks,
    hkls_idx: PanelPicks, bmat: np.ndarray, ome_period: Sequence[float] | np.ndarray | None,
    sim_only: bool = False,
) -> np.ndarray | dict[str, list[np.ndarray]]:
    """Predict each grain's (x, y, omega), or flatten residuals in panel/grain order."""
    panels: dict[str, list[np.ndarray]] = {name: [] for name in instr.detectors}
    observations: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {name: [] for name in panels}
    for i, grain in enumerate(grain_params):
        rotation = xfcapi.make_rmat_of_expmap(grain[:3])
        centroid, inverse_stretch = grain[3:6], grain[6:]
        stretch = mutil.vecMVToSymm(inverse_stretch)
        wavelength = xrdutil.apply_correction_to_wavelength(
            instr.beam_wavelength, instr.energy_correction, instr.tvec, centroid,
        )
        for name, panel in instr.detectors.items():
            hkls = hkls_idx[name][i].T
            xyo = xyo_det[name][i]
            # Normalize in the sample frame before projecting in the crystal frame.
            sample = mutil.unitVector(stretch @ (rotation @ (bmat @ hkls)))
            _, omega = grainutil.matchOmegas(
                xyo, hkls, instr.chi, rotation, bmat, wavelength,
                vInv=inverse_stretch, beamVec=instr.beam_vector,
                etaVec=instr.eta_vector, omePeriod=ome_period,
            )
            sample_rotation = xfcapi.make_sample_rmat(instr.chi, np.ascontiguousarray(omega))
            xy = xfcapi.gvec_to_xy(
                (rotation.T @ sample).T, panel.rmat, sample_rotation, rotation,
                panel.tvec, instr.tvec, centroid, beam_vec=instr.beam_vector,
            )
            if np.any(np.isnan(xy)):
                logger.warning("infeasible parameters: may want to scale back finite difference step size")
            measured = xyo[:, :2]
            if panel.distortion is not None:
                measured = panel.distortion.apply(measured)
            observations[name].append((measured, xyo[:, 2]))
            panels[name].append(np.vstack((xy.T, omega)).T)
    if sim_only:
        return panels
    predicted = np.vstack([row for rows in panels.values() for row in rows])
    xy_obs, omega_obs = zip(*(pair for rows in observations.values() for pair in rows))
    xy_error = predicted[:, :2] - np.vstack(xy_obs)
    omega_error = angularDifference(predicted[:, 2], np.concatenate(omega_obs))
    return np.column_stack((xy_error, omega_error)).ravel()
