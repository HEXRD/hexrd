import logging

import numpy as np
from numpy.typing import NDArray

from hexrd.core import matrixutil as mutil
from hexrd.core.rotations import angularDifference
from hexrd.core.transforms import xfcapi
from hexrd.hedm import xrdutil

from hexrd.core.fitting.calibration.abstract_grain import AbstractGrainCalibrator
from hexrd.core.fitting.calibration.lmfit_param_handling import (
    DEFAULT_EULER_CONVENTION,
)
from hexrd.hedm.fitting import grains as grainutil

logger = logging.getLogger(__name__)


class GrainCalibrator(AbstractGrainCalibrator):
    """This is for HEDM grain calibration"""

    type = 'grain'

    def __init__(
        self,
        instr,
        material,
        grain_params,
        ome_period,
        index=0,
        default_refinements=None,
        calibration_picks=None,
        euler_convention=DEFAULT_EULER_CONVENTION,
    ):
        super().__init__(
            instr,
            material,
            grain_params,
            default_refinements,
            calibration_picks,
            euler_convention,
        )
        self.ome_period = ome_period
        self.index = index

    @property
    def name(self):
        return f'{self.material.name}_{self.index}'

    def autopick_points(self):
        # We could call `pull_spots()` here to perform auto-picking.
        raise NotImplementedError

    def _evaluate(
        self, masks: dict[str, NDArray[np.bool_]] | None = None
    ) -> tuple[dict[str, list[NDArray[np.int_]]], dict[str, list[NDArray[np.float64]]]]:
        data_dict = self.data_dict

        # grab reflection data from picks input
        pick_hkls_dict = {}
        pick_xys_dict = {}
        for det_key in self.instr.detectors:
            # find valid reflections and recast hkls to int
            xys = np.asarray(data_dict['pick_xys'][det_key], dtype=float)
            hkls = np.asarray(data_dict['hkls'][det_key], dtype=int)

            valid_idx = ~np.isnan(xys[:, 0]) if masks is None else masks[det_key]

            # fill local dicts
            pick_hkls_dict[det_key] = [np.atleast_2d(hkls[valid_idx, :])]
            pick_xys_dict[det_key] = [np.atleast_2d(xys[valid_idx, :])]

        return pick_hkls_dict, pick_xys_dict

    def residual(self):
        pick_hkls_dict, pick_xys_dict = self._evaluate()

        return sxcal_obj_func(
            [self.grain_params],
            self.instr,
            pick_xys_dict,
            pick_hkls_dict,
            self.bmatx,
            self.ome_period,
        )

    def feasible_mask(self) -> dict[str, NDArray[np.bool_]]:
        """Mark picks that have an omega solution at the current parameters."""
        instr = self.instr
        wavelength = xrdutil.apply_correction_to_wavelength(
            instr.beam_wavelength,
            instr.energy_correction,
            instr.tvec,
            self.grain_params[3:6],
        )
        masks = {}
        for key in instr.detectors:
            xys = np.asarray(self.data_dict['pick_xys'][key], dtype=float)
            # Same check that makes matchOmegas() raise
            oangs0, _ = xfcapi.oscill_angles_of_hkls(
                np.asarray(self.data_dict['hkls'][key], dtype=float),
                instr.chi,
                xfcapi.make_rmat_of_expmap(self.grain_params[:3]),
                self.bmatx,
                wavelength,
                v_inv=self.grain_params[6:],
                beam_vec=instr.beam_vector,
                eta_vec=instr.eta_vector,
            )
            masks[key] = ~np.isnan(xys[:, 0]) & ~np.isnan(oangs0).any(axis=1)
        return masks

    def model(self) -> dict[str, list[NDArray[np.float64]]]:
        """Predict one row per input pick, using NaN for unavailable solutions."""
        masks = self.feasible_mask()
        pick_hkls_dict, pick_xys_dict = self._evaluate(masks)

        results = sxcal_obj_func(
            [self.grain_params],
            self.instr,
            pick_xys_dict,
            pick_hkls_dict,
            self.bmatx,
            self.ome_period,
            sim_only=True,
        )
        for key, mask in masks.items():
            predicted = np.full((len(mask), 3), np.nan)
            predicted[mask] = results[key][0]
            results[key] = [predicted]
        return results


# Objective function for multigrain fitting
def sxcal_obj_func(
    grain_params, instr, xyo_det, hkls_idx, bmat, ome_period, sim_only=False
):
    ngrains = len(grain_params)

    # assign some useful params
    wavelength = instr.beam_wavelength
    bvec = instr.beam_vector
    chi = instr.chi
    tvec_s = instr.tvec
    energy_correction = instr.energy_correction

    # right now just stuck on the end and assumed
    # to all be the same length... FIX THIS
    xy_unwarped = {}
    meas_omes = {}
    calc_omes = {}
    calc_xy = {}

    # loop over panels
    npts_tot = 0
    for det_key, panel in instr.detectors.items():
        rmat_d = panel.rmat
        tvec_d = panel.tvec

        xy_unwarped[det_key] = []
        meas_omes[det_key] = []
        calc_omes[det_key] = []
        calc_xy[det_key] = []

        for ig, grain in enumerate(grain_params):
            ghkls = hkls_idx[det_key][ig]
            xyo = xyo_det[det_key][ig]

            npts_tot += len(xyo)

            xy_unwarped[det_key].append(xyo[:, :2])
            meas_omes[det_key].append(xyo[:, 2])
            if panel.distortion is not None:  # do unwarping
                tvec_c = grain[3:6]
                rmat_s_meas = xfcapi.make_sample_rmat(chi, xyo[:, 2])
                origins = panel.diffraction_origins(rmat_s_meas, tvec_s, tvec_c)
                xy_unwarped[det_key][ig] = panel.apply_distortion(
                    xy_unwarped[det_key][ig], origin=origins
                )

            # transform G-vectors:
            # 1) convert inv. stretch tensor from MV notation in to 3x3
            # 2) take reciprocal lattice vectors from CRYSTAL to SAMPLE frame
            # 3) apply stretch tensor
            # 4) normalize reciprocal lattice vectors in SAMPLE frame
            # 5) transform unit reciprocal lattice vetors back to CRYSAL frame
            rmat_c = xfcapi.make_rmat_of_expmap(grain[:3])
            tvec_c = grain[3:6]
            vinv_s = grain[6:]
            gvec_c = np.dot(bmat, ghkls.T)
            vmat_s = mutil.vecMVToSymm(vinv_s)
            ghat_s = mutil.unitVector(np.dot(vmat_s, np.dot(rmat_c, gvec_c)))
            ghat_c = np.dot(rmat_c.T, ghat_s)

            # Apply an energy correction according to grain position
            corrected_wavelength = xrdutil.apply_correction_to_wavelength(
                wavelength,
                energy_correction,
                tvec_s,
                tvec_c,
            )

            match_omes, calc_omes_tmp = grainutil.matchOmegas(
                xyo,
                ghkls.T,
                chi,
                rmat_c,
                bmat,
                corrected_wavelength,
                vInv=vinv_s,
                beamVec=bvec,
                etaVec=instr.eta_vector,
                omePeriod=ome_period,
            )

            rmat_s_arr = xfcapi.make_sample_rmat(
                chi, np.ascontiguousarray(calc_omes_tmp)
            )
            calc_xy_tmp = xfcapi.gvec_to_xy(
                ghat_c.T, rmat_d, rmat_s_arr, rmat_c, tvec_d, tvec_s, tvec_c,
                beam_vec=bvec,
            )
            if np.any(np.isnan(calc_xy_tmp)):
                logger.warning(
                    "infeasible parameters: may want to scale back "
                    "finite difference step size"
                )

            calc_omes[det_key].append(calc_omes_tmp)
            calc_xy[det_key].append(calc_xy_tmp)

    # return values
    if sim_only:
        retval = {}
        for det_key in calc_xy.keys():
            # ??? calc_xy is always 2-d
            retval[det_key] = []
            for ig in range(ngrains):
                retval[det_key].append(
                    np.vstack([calc_xy[det_key][ig].T, calc_omes[det_key][ig]]).T
                )
    else:
        meas_xy_all = []
        calc_xy_all = []
        meas_omes_all = []
        calc_omes_all = []
        for det_key in xy_unwarped.keys():
            meas_xy_all.append(np.vstack(xy_unwarped[det_key]))
            calc_xy_all.append(np.vstack(calc_xy[det_key]))
            meas_omes_all.append(np.hstack(meas_omes[det_key]))
            calc_omes_all.append(np.hstack(calc_omes[det_key]))
        meas_xy_all = np.vstack(meas_xy_all)
        calc_xy_all = np.vstack(calc_xy_all)
        meas_omes_all = np.hstack(meas_omes_all)
        calc_omes_all = np.hstack(calc_omes_all)

        diff_vecs_xy = calc_xy_all - meas_xy_all
        diff_ome = angularDifference(calc_omes_all, meas_omes_all)
        retval = np.hstack([diff_vecs_xy, diff_ome.reshape(npts_tot, 1)]).flatten()
    return retval
