"""Grain fitting functions"""

from __future__ import annotations

from functools import partial
from typing import Any, Mapping, TypedDict

import numpy as np

from hexrd.core.instrument import HEDMInstrument

from scipy import optimize

from hexrd.core import matrixutil as mutil

from hexrd.core.transforms import xfcapi
from hexrd.core import constants
from hexrd.core import rotations

from hexrd.hedm.xrdutil import (
    apply_correction_to_wavelength,
    extract_detector_transformation,
)

# Raw pull_spots records have nine heterogeneous fields. Only this boundary
# uses Any; the solver works with the two numeric arrays in ReflectionData.
SpotResults = dict[str, list[list[Any]]]


class ReflectionData(TypedDict):
    hkls: np.ndarray
    meas_xyo: np.ndarray


class CalculatedReflectionData(TypedDict):
    calc_xy: np.ndarray | None
    calc_omes: np.ndarray


Reflections = Mapping[str, list[list[Any]] | np.ndarray | ReflectionData]
SimulatedReflections = dict[str, CalculatedReflectionData]
DetectorTransforms = Mapping[str, tuple[np.ndarray, np.ndarray, float, np.ndarray]]


def reflection_data(
    results: list[list[Any]] | np.ndarray | ReflectionData,
) -> ReflectionData:
    """Convert pull_spots records or a spot table to the solver's numeric arrays."""
    if isinstance(results, dict):
        return results
    if isinstance(results, list):
        return {
            'hkls': np.atleast_2d(np.vstack([x[2] for x in results])).T,
            'meas_xyo': np.atleast_2d(
                np.vstack([np.r_[x[7], x[6][-1]] for x in results])
            ),
        }
    return {
        'hkls': np.atleast_2d(results[:, 2:5]).T,
        'meas_xyo': np.atleast_2d(results[:, [15, 16, 12]]),
    }


return_value_flag = None

epsf = np.finfo(float).eps  # ~2.2e-16
sqrt_epsf = np.sqrt(epsf)  # ~1.5e-8

bVec_ref = constants.beam_vec
eta_ref = constants.eta_vec
vInv_ref = np.r_[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


# for grain parameters
gFlag_ref = np.ones(12, dtype=bool)
gScl_ref = np.ones(12, dtype=bool)


def fitGrain(
    gFull: np.ndarray,
    instrument: HEDMInstrument,
    reflections_dict: Reflections,
    bMat: np.ndarray,
    wavelength: float,
    gFlag: np.ndarray = gFlag_ref,
    gScl: np.ndarray = gScl_ref,
    omePeriod: np.ndarray | list[float] | None = None,
    factor: float = 0.1,
    xtol: float = sqrt_epsf,
    ftol: float = sqrt_epsf,
) -> np.ndarray:
    """Fit twelve grain parameters to measured detector centroids using leastsq.

    ``gFlag`` selects refined parameters. ``gFull`` is updated in place.
    ``omePeriod`` is currently supported only by the objective function.
    """
    # FIXME: will currently fail if omePeriod is specifed
    if omePeriod is not None:
        # xyo_det[:, 2] = rotations.mapAngle(xyo_det[:, 2], omePeriod)
        raise RuntimeError

    gFit = gFull[gFlag]

    # objFuncFitGrain can run *significantly* faster if we convert the
    # results to use a dictionary instead of lists or numpy arrays.
    # Do that conversion here, if necessary.
    new_reflections_dict = {
        key: reflection_data(results) if len(results) else results
        for key, results in reflections_dict.items()
    }

    fitArgs = (
        gFull,
        gFlag,
        instrument,
        new_reflections_dict,
        bMat,
        wavelength,
        omePeriod,
    )
    # Detector geometry is fixed throughout this solve. Building its config
    # and affine transforms inside every residual evaluation is costly.
    detector_parameters = instrument.detector_parameters
    transforms = {
        key: extract_detector_transformation(detector_parameters[key])
        for key, results in reflections_dict.items()
        if len(results)
    }
    results = optimize.leastsq(
        partial(objFuncFitGrain, detector_transforms=transforms),
        gFit,
        args=fitArgs,
        diag=1.0 / gScl[gFlag].flatten(),
        factor=0.1,
        xtol=xtol,
        ftol=ftol,
    )

    gFit_opt = results[0]

    retval = gFull
    retval[gFlag] = gFit_opt
    return retval


def objFuncFitGrain(
    gFit: np.ndarray,
    gFull: np.ndarray,
    gFlag: np.ndarray,
    instrument: HEDMInstrument,
    reflections_dict: Reflections,
    bMat: np.ndarray,
    wavelength: float,
    omePeriod: np.ndarray | list[float] | None,
    simOnly: bool = False,
    return_value_flag: int | None = return_value_flag,
    detector_transforms: DetectorTransforms | None = None,
) -> np.ndarray | float | SimulatedReflections:
    """Evaluate centroid residuals or predictions for a twelve-parameter grain.

    Parameters are exponential map [0:3], centroid [3:6], and inverse stretch
    [6:12]. ``simOnly`` returns calculated centroids; otherwise return residuals,
    their absolute sum (flag 1), or the DOF-normalized chi-squared (flag 2).
    """
    bVec = instrument.beam_vector
    eVec = instrument.eta_vector
    tVec_s = instrument.tvec
    energy_correction = instrument.energy_correction

    # fill out parameters
    gFull[gFlag] = gFit

    # map parameters to functional arrays
    rMat_c = xfcapi.make_rmat_of_expmap(gFull[:3])
    tVec_c = gFull[3:6].reshape(3, 1)
    vInv_s = gFull[6:]
    vMat_s = mutil.vecMVToSymm(vInv_s)  # NOTE: Inverse of V from F = V * R

    # Apply an energy correction according to grain position
    corrected_wavelength = apply_correction_to_wavelength(
        wavelength,
        energy_correction,
        tVec_s,
        tVec_c,
    )

    # Preserve instrument panel order when assembling residuals.
    calc_omes_dict: dict[str, np.ndarray] = {
        k: np.empty(0) for k in instrument.detectors
    }
    calc_xy_dict: dict[str, np.ndarray | None] = dict.fromkeys(instrument.detectors)
    meas_xyo_parts: list[np.ndarray] = []
    det_keys_ordered = []
    for det_key, panel in instrument.detectors.items():
        det_keys_ordered.append(det_key)

        results = reflections_dict.get(det_key, [])
        if not isinstance(results, dict) and len(results) == 0:
            continue
        if detector_transforms is None:
            rMat_d, tVec_d, chi, tVec_s = extract_detector_transformation(
                instrument.detector_parameters[det_key]
            )
        else:
            rMat_d, tVec_d, chi, tVec_s = detector_transforms[det_key]

        data = reflection_data(results)
        hkls, meas_xyo = data['hkls'], data['meas_xyo']

        # distortion handling
        if panel.distortion is not None:
            meas_omes = meas_xyo[:, 2]
            xy_unwarped = panel.distortion.apply(meas_xyo[:, :2])
            meas_xyo = np.vstack([xy_unwarped.T, meas_omes]).T

        meas_xyo_parts.append(meas_xyo)

        # G-vectors:
        #   1. calculate full g-vector components in CRYSTAL frame from B
        #   2. rotate into SAMPLE frame and apply stretch
        #   3. rotate back into CRYSTAL frame and normalize to unit magnitude
        gVec_c = np.dot(bMat, hkls)
        gVec_s = np.dot(vMat_s, np.dot(rMat_c, gVec_c))
        gHat_c = mutil.unitVector(np.dot(rMat_c.T, gVec_s))

        match_omes, calc_omes = matchOmegas(
            meas_xyo,
            hkls,
            chi,
            rMat_c,
            bMat,
            corrected_wavelength,
            vInv=vInv_s,
            beamVec=bVec,
            etaVec=eVec,
            omePeriod=omePeriod,
        )

        calc_omes_dict[det_key] = calc_omes

        rMat_s = xfcapi.make_sample_rmat(chi, calc_omes)
        calc_xy = xfcapi.gvec_to_xy(
            gHat_c.T,
            rMat_d,
            rMat_s,
            rMat_c,
            tVec_d,
            tVec_s,
            tVec_c,
            beam_vec=bVec,
        )

        calc_xy_dict[det_key] = calc_xy

    # stack results to concatenated arrays
    calc_omes_all = np.hstack([calc_omes_dict[k] for k in det_keys_ordered])
    calc_xy_all = np.vstack([xy for xy in calc_xy_dict.values() if xy is not None])
    meas_xyo_all = np.vstack(meas_xyo_parts)

    npts = len(meas_xyo_all)
    if np.any(np.isnan(calc_xy)):
        raise RuntimeError(
            "infeasible pFull: may want to scale" + "back finite difference step size"
        )

    # return values
    retval: np.ndarray | float | SimulatedReflections
    if simOnly:
        # return simulated values
        if return_value_flag in [None, 1]:
            retval = np.hstack([calc_xy_all, calc_omes_all.reshape(npts, 1)])
        else:
            rd: SimulatedReflections = {}
            for det_key in det_keys_ordered:
                rd[det_key] = {
                    'calc_xy': calc_xy_dict[det_key],
                    'calc_omes': calc_omes_dict[det_key],
                }
            retval = rd
    else:
        # return residual vector
        diff_vecs_xy = calc_xy_all - meas_xyo_all[:, :2]
        diff_ome = rotations.angularDifference(calc_omes_all, meas_xyo_all[:, 2])
        retval = np.hstack([diff_vecs_xy, diff_ome.reshape(npts, 1)]).flatten()
        if return_value_flag == 1:
            # return scalar sum of squared residuals
            retval = sum(abs(retval))
        elif return_value_flag == 2:
            # return DOF-normalized chisq
            # TODO: check this calculation
            denom = 3 * npts - len(gFit) - 1.0
            if denom != 0:
                nu_fac = 1.0 / denom
            else:
                nu_fac = 1.0
            retval = nu_fac * sum(retval**2)
    return retval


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
    """
    For a given list of (x, y, ome) points, outputs the index into the results
    from oscillAnglesOfHKLs, including the calculated omega values.
    """
    # get omegas for rMat_s calculation
    if omePeriod is not None:
        meas_omes = rotations.mapAngle(xyo_det[:, 2], omePeriod)
    else:
        meas_omes = xyo_det[:, 2]

    oangs0, oangs1 = xfcapi.oscill_angles_of_hkls(
        hkls_idx.T,
        chi,
        rMat_c,
        bMat,
        wavelength,
        v_inv=vInv,
        beam_vec=beamVec,
        eta_vec=etaVec,
    )
    if np.any(np.isnan(oangs0)):
        nanIdx = np.where(np.isnan(oangs0[:, 0]))[0]
        errorString = "Infeasible parameters for hkls:\n"
        for i in range(len(nanIdx)):
            errorString += "%d  %d  %d\n" % tuple(hkls_idx[:, nanIdx[i]])
        errorString += "you may need to deselect this hkl family."
        raise RuntimeError(errorString)
    else:
        # CAPI version gives vstacked angles... must be (2, nhkls)
        calc_omes = np.vstack([oangs0[:, 2], oangs1[:, 2]])
    if omePeriod is not None:
        calc_omes = np.vstack(
            [
                rotations.mapAngle(oangs0[:, 2], omePeriod),
                rotations.mapAngle(oangs1[:, 2], omePeriod),
            ]
        )
    # do angular difference
    diff_omes = rotations.angularDifference(np.tile(meas_omes, (2, 1)), calc_omes)
    match_omes = np.argsort(diff_omes, axis=0) == 0
    calc_omes = calc_omes.T.flatten()[match_omes.T.flatten()]

    return match_omes, calc_omes
