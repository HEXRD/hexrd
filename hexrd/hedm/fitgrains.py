#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 22 19:04:10 2017

@author: bernier2
"""

import os
import logging
import multiprocessing
import numpy as np
from numpy.typing import NDArray
import timeit
import warnings

from collections import defaultdict

from hexrd.core import constants
from hexrd.core import instrument
from hexrd.core import rotations
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument.hedm_instrument import _parse_imgser_dict
from hexrd.core.instrument.beam_energy import (
    load_beam_energy_file,
    omegas_to_frames,
    validate_beam_energy_series,
)
from .fitting import fitGrain, objFuncFitGrain, gFlag_ref

logger = logging.getLogger(__name__)

# These are file names that were hardwired in the code. I am putting them
# here so they will be easier to find if we want to make them user inputs
# at some point later.

OVERLAP_TABLE_FILE = 'overlap_table.npz'
SPOTS_OUT_FILE = "spots_%05d.out"


class _FrameEnergySeries(OmegaImageSeries):
    """Override energy metadata while preserving the source's pixel indexing."""

    def __init__(
        self, series: OmegaImageSeries, energies: NDArray[np.float64]
    ) -> None:
        super().__init__(series)
        self._metadata = dict(series.metadata, beam_energy=energies)

    @property
    def metadata(self) -> dict:
        return self._metadata


def _per_refl_wavelengths(
    culled_results: dict[str, list],
    imgser_dict: dict[str, OmegaImageSeries],
    default_wavelength: float,
) -> float | dict[str, float | NDArray[np.float64]]:
    """Look up each measured spot's energy in its detector's image series."""
    if not any('beam_energy' in ims.metadata for ims in imgser_dict.values()):
        return default_wavelength

    wavelengths = dict.fromkeys(culled_results, default_wavelength)
    for det_key, spots in culled_results.items():
        ims = imgser_dict[det_key]
        if 'beam_energy' not in ims.metadata:
            continue
        energies = validate_beam_energy_series(ims.metadata['beam_energy'], ims)
        omegas = np.degrees([spot[6][-1] for spot in spots])
        frames = omegas_to_frames(omegas, ims)
        if np.any(frames < 0):
            raise ValueError(f'{det_key}: measured omega has no frame energy')
        wavelengths[det_key] = constants.keVToAngstrom(energies[frames])
    return wavelengths


# multiprocessing fit funcs
def fit_grain_FF_init(params):
    """
    Broadcast the fitting parameters as globals for multiprocessing

    Parameters
    ----------
    params : dict
        The dictionary of fitting parameters.

    Returns
    -------
    None.

    Notes
    -----
    See fit_grain_FF_reduced for specification.
    """
    global paramMP
    paramMP = params


def fit_grain_FF_cleanup():
    """
    Tears down the global fitting parameters.
    """
    global paramMP
    del paramMP


def fit_grain_FF_reduced(grain):
    """
    Perform non-linear least-square fit for the specified grain.

    Parameters
    ----------
    grain : ndarray
        A row of the grains table, with the grain ID in its first column.

    Returns
    -------
    grain_id : int
        The grain id.
    completeness : float
        The ratio of predicted to measured (observed) Bragg reflections.
    chisq: float
        Figure of merit describing the sum of squared residuals for each Bragg
        reflection in the form (x, y, omega) normalized by the total number of
        degrees of freedom.
    grain_params : array_like
        The optimized grain parameters
        [<orientation [3]>, <centroid [3]> <inverse stretch [6]>].

    Notes
    -----
    input parameters are
    [plane_data, instrument, imgser_dict,
    tth_tol, eta_tol, ome_tol, npdiv, threshold]
    """
    grain_id = int(grain[0])
    plane_data = paramMP['plane_data']
    instrument = paramMP['instrument']
    imgser_dict = paramMP['imgser_dict']
    tth_tol = paramMP['tth_tol']
    eta_tol = paramMP['eta_tol']
    ome_tol = paramMP['ome_tol']
    npdiv = paramMP['npdiv']
    refit = paramMP['refit']
    threshold = paramMP['threshold']
    eta_ranges = paramMP['eta_ranges']
    ome_period = paramMP['ome_period']
    analysis_dirname = paramMP['analysis_dirname']
    prefix = paramMP['spots_filename']
    spots_filename = None if prefix is None else prefix % grain_id

    return_pull_spots_data: bool = paramMP.get('return_pull_spots_data', False)

    grain_params = grain[3:15]

    for tols in zip(tth_tol, eta_tol, ome_tol):
        complvec, results = instrument.pull_spots(
            plane_data,
            grain_params,
            imgser_dict,
            tth_tol=tols[0],
            eta_tol=tols[1],
            ome_tol=tols[2],
            npdiv=npdiv,
            beam_energy_iterations=paramMP['beam_energy_iterations'],
            threshold=threshold,
            eta_ranges=eta_ranges,
            ome_period=ome_period,
            dirname=analysis_dirname,
            filename=spots_filename,
            return_spot_list=False,
            check_only=False,
            interp='nearest',
        )

        culled_results, num_refl_valid, completeness = determine_valid_reflections(
            results, instrument, analysis_dirname
        )

        # ======= DO LEASTSQ FIT =======

        if num_refl_valid <= 12:  # not enough reflections to fit... exit
            warnings.warn(
                f'Not enough valid reflections ({num_refl_valid}) to fit, ' f'exiting',
                RuntimeWarning,
            )
            result = (grain_id, completeness, np.inf, grain_params)
            if return_pull_spots_data:
                result += ((complvec, results),)
            return result
        else:
            wavelength = _per_refl_wavelengths(
                culled_results, imgser_dict, plane_data.wavelength
            )

            grain_params = fitGrain(
                grain_params,
                instrument,
                culled_results,
                plane_data.latVecOps['B'],
                wavelength,
            )
            # get chisq
            # TODO: do this while evaluating fit???
            chisq = objFuncFitGrain(
                grain_params[gFlag_ref],
                grain_params,
                gFlag_ref,
                instrument,
                culled_results,
                plane_data.latVecOps['B'],
                wavelength,
                ome_period,
                simOnly=False,
                return_value_flag=2,
            )

    if refit is not None:
        # first get calculated x, y, ome from previous solution
        # NOTE: this result is a dict
        xyo_det_fit_dict = objFuncFitGrain(
            grain_params[gFlag_ref],
            grain_params,
            gFlag_ref,
            instrument,
            culled_results,
            plane_data.latVecOps['B'],
            wavelength,
            ome_period,
            simOnly=True,
            return_value_flag=2,
        )

        culled_results_r, num_refl_valid = refine_valid_reflections(
            culled_results, xyo_det_fit_dict, instrument, imgser_dict, refit
        )

        for det_key, spots in culled_results.items():
            total = len(spots)
            excluded = total - len(culled_results_r.get(det_key, ()))
            logger.info(
                "Grain %d, panel %s: excluded %d of %d reflections from refit",
                grain_id, det_key, excluded, total,
            )

        # only execute fit if left with enough reflections
        if num_refl_valid > 12:
            # Recompute per-reflection wavelengths for refined set
            wavelength_r = _per_refl_wavelengths(
                culled_results_r, imgser_dict, plane_data.wavelength
            )

            grain_params = fitGrain(
                grain_params,
                instrument,
                culled_results_r,
                plane_data.latVecOps['B'],
                wavelength_r,
            )
            # get chisq
            # TODO: do this while evaluating fit???
            chisq = objFuncFitGrain(
                grain_params[gFlag_ref],
                grain_params,
                gFlag_ref,
                instrument,
                culled_results_r,
                plane_data.latVecOps['B'],
                wavelength_r,
                ome_period,
                simOnly=False,
                return_value_flag=2,
            )
    result = (grain_id, completeness, chisq, grain_params)
    if return_pull_spots_data:
        result += ((complvec, results),)
    return result


def determine_valid_reflections(results, instrument, analysis_dirname):
    """Process results from `pull_spots()`

    PARAMETERS
    ----------
    results: dict
       output from `pull_spots()`
    instrument:
       the HEDM instrument
    analysis_dirname: str or Path
       the analysis output directory

    RETURNS
    -------
    culled_results: dict
       spot information for valid reflections
    """

    culled_results = dict.fromkeys(results)
    num_refl_tot = 0
    num_refl_valid = 0
    for det_key in culled_results:
        panel = instrument.detectors[det_key]

        '''
        grab panel results:
            peak_id
            hkl_id
            hkl
            sum_int
            max_int,
            pred_angs,
            meas_angs,
            meas_xy
        '''
        presults = results[det_key]
        nrefl = len(presults)

        # make data arrays
        refl_ids = np.empty(nrefl)
        max_int = np.empty(nrefl)
        for i, spot_data in enumerate(presults):
            refl_ids[i] = spot_data[0]
            max_int[i] = spot_data[4]

        valid_refl_ids = refl_ids >= 0

        # find unsaturated spots on this panel
        unsat_spots = np.ones(len(valid_refl_ids), dtype=bool)
        if panel.saturation_level is not None:
            unsat_spots[valid_refl_ids] = (
                max_int[valid_refl_ids] < panel.saturation_level
            )

        idx = np.logical_and(valid_refl_ids, unsat_spots)

        # if an overlap table has been written, load it and use it
        overlaps = np.zeros_like(idx, dtype=bool)
        try:
            ot = np.load(
                os.path.join(
                    analysis_dirname,
                    os.path.join(det_key, OVERLAP_TABLE_FILE),
                )
            )
            for key in ot.keys():
                for this_table in ot[key]:
                    these_overlaps = np.where(this_table[:, 0] == grain_id)[0]
                    if len(these_overlaps) > 0:
                        mark_these = np.array(this_table[these_overlaps, 1], dtype=int)
                        otidx = [np.where(refl_ids == mt)[0] for mt in mark_these]
                        overlaps[otidx] = True
            idx = np.logical_and(idx, ~overlaps)
            # logger.info("found overlap table for '%s'", det_key)
        except (IOError, IndexError):
            # logger.info("no overlap table found for '%s'", det_key)
            pass

        # attach to proper dict entry
        # FIXME: want to avoid looping again here
        culled_results[det_key] = [presults[i] for i in np.where(idx)[0]]
        num_refl_tot += len(valid_refl_ids)
        num_refl_valid += sum(valid_refl_ids)
        # now we have culled data

    # CAVEAT: completeness from pullspots only; incl saturated and overlaps
    # <JVB 2015-12-15>
    try:
        completeness = num_refl_valid / float(num_refl_tot)
    except ZeroDivisionError:
        raise RuntimeError(
            "simulated number of relfections is 0; "
            + "check instrument config or grain parameters"
        )

    return culled_results, num_refl_valid, completeness


def refine_valid_reflections(
    culled_results: dict,
    xyo_det_fit_dict: dict,
    instrument: instrument.HEDMInstrument,
    imgser_dict: dict,
    refit: tuple[float, float],
) -> tuple[dict, int]:
    """Refine valid reflections list using pixel distances

    Parameters
    ----------
    culled_results, xyo_det_fit_dict, instrument, imgser_dict, refit

    Returns
    -------
    culled_results_r, num_refl_valid
    """
    tol_xy, tol_ome = refit

    # make dict to contain new culled results
    culled_results_r = defaultdict(list)
    num_refl_valid = 0
    for det_key, presults in culled_results.items():
        if not presults:
            continue

        panel = instrument.detectors[det_key]
        xyo_det_fit = xyo_det_fit_dict[det_key]

        ims = next(iter(imgser_dict.values()))  # grab first for the omes
        ome_step = sum(np.array([-1, 1]) * ims.metadata['omega'][0, :])

        x = presults[0]
        xyo_det = np.atleast_2d(np.vstack([np.r_[x[7], x[6][-1]] for x in presults]))

        xpix_tol = tol_xy * panel.pixel_size_col
        ypix_tol = tol_xy * panel.pixel_size_row
        fome_tol = tol_ome * ome_step

        # define difference vectors for spot fits
        x_diff = abs(xyo_det[:, 0] - xyo_det_fit['calc_xy'][:, 0])
        y_diff = abs(xyo_det[:, 1] - xyo_det_fit['calc_xy'][:, 1])
        ome_diff = np.degrees(
            rotations.angularDifference(xyo_det[:, 2], xyo_det_fit['calc_omes'])
        )

        # filter out reflections with centroids more than
        # a pixel and delta omega away from predicted value
        idx_new = (x_diff <= xpix_tol) & (y_diff <= ypix_tol) & (ome_diff <= fome_tol)

        # attach to proper dict entry
        culled_results_r[det_key] = [presults[i] for i in np.where(idx_new)[0]]

        num_refl_valid += sum(idx_new)

    return culled_results_r, num_refl_valid


def fit_grains(
    experiment,
    grains_table,
    material=None,
    show_progress=False,
    ids_to_refine=None,
    write_spots_files=True,
    check_if_canceled_func=None,
    return_pull_spots_data: bool = False,
):
    """
    Performs optimization of grain parameters.

    operates on a single HEDM config block

    The `check_if_canceled_func` has the following signature:

        check_if_canceled_func() -> bool

    If it returns `True`, it indicates that fit_grains should be canceled.
    This is done by terminating the multiprocessing processes.

    If `check_if_canceled_func` is set, multiprocessing will be performed,
    even if there is only one grain or one process, so that it will be
    cancelable.
    """
    grains_table = np.atleast_2d(grains_table)
    grain_ids = set(grains_table[:, 0])
    if len(grain_ids) != len(grains_table):
        raise ValueError('Grain IDs in grains_table must be unique')
    if ids_to_refine is not None:
        missing_ids = set(ids_to_refine) - grain_ids
        if missing_ids:
            raise ValueError(f'Requested grain IDs not found: {sorted(missing_ids)}')
        grains_table = grains_table[np.isin(grains_table[:, 0], ids_to_refine)]

    sources = experiment.image_series
    ncpus = experiment.max_workers
    cache = getattr(experiment.fit_grains, 'image_cache', None)
    readers = sources
    if cache is not None and cache.mode != 'eager':
        from ._images import lazy_images

        workers = max(1, min(ncpus, len(grains_table)))
        panel_budget = int(cache.max_size_mb * 1024**2) // len(sources)
        readers = {panel: lazy_images(series, panel_budget // workers, workers=workers)
                   for panel, series in sources.items()}

    imsd = readers
    energy_file = experiment.fit_grains.beam_energy_file
    if energy_file is not None:
        energies = load_beam_energy_file(energy_file, next(iter(imsd.values())))
        # Override metadata for this fit without changing the caller's series.
        imsd = {
            key: _FrameEnergySeries(ims, energies)
            for key, ims in imsd.items()
        }
        logger.info(
            'Loaded frame energies from %s: %g to %g keV',
            energy_file, energies.min(), energies.max(),
        )

    # grab instrument
    instr = experiment.instrument
    if any('beam_energy' in ims.metadata for ims in imsd.values()):
        # Add detector aliases without changing the caller's first omega series.
        imsd = imsd | {
            key: _parse_imgser_dict(imsd, key, roi=panel.roi, group=panel.group)
            for key, panel in instr.detectors.items()
        }
        # Reject ambiguous frame energies before starting any fit workers.
        for key in instr.detectors:
            ims = imsd[key]
            if 'beam_energy' in ims.metadata:
                validate_beam_energy_series(ims.metadata['beam_energy'], ims)

    # grab eta ranges and ome_period
    eta_ranges = experiment.eta_ranges

    # handle omega period
    # !!! we assume all detector ims have the same ome ranges, so any will do!
    oims = next(iter(imsd.values()))
    ome_period = np.radians(oims.omega[0, 0] + np.r_[0.0, 360.0])

    # threshold for fitting
    threshold = experiment.fit_grains.threshold

    if material is None:
        material = experiment.get_active_material()

    spots_filename = SPOTS_OUT_FILE if write_spots_files else None
    params = dict(
        plane_data=material._material.planeData,
        instrument=instr,
        imgser_dict=imsd,
        tth_tol=experiment.fit_grains.tolerance.tth,
        eta_tol=experiment.fit_grains.tolerance.eta,
        ome_tol=experiment.fit_grains.tolerance.omega,
        npdiv=experiment.fit_grains.npdiv,
        beam_energy_iterations=experiment.fit_grains.beam_energy_iterations,
        refit=experiment.fit_grains.refit,
        threshold=threshold,
        eta_ranges=eta_ranges,
        ome_period=ome_period,
        analysis_dirname=experiment.analysis_dir,
        spots_filename=spots_filename,
        return_pull_spots_data=return_pull_spots_data,
    )

    # =====================================================================
    # EXECUTE MP FIT
    # =====================================================================

    # DO FIT!
    if (len(grains_table) == 1 or ncpus == 1) and not check_if_canceled_func:
        logger.info("\tstarting serial fit")
        start = timeit.default_timer()
        fit_grain_FF_init(params)
        try:
            fit_results = list(map(fit_grain_FF_reduced, grains_table))
        finally:
            fit_grain_FF_cleanup()
        elapsed = timeit.default_timer() - start
    else:
        nproc = min(ncpus, len(grains_table))
        chunksize = max(1, len(grains_table) // ncpus)

        if constants.mp_context.get_start_method() == 'fork':
            if (cache is not None and cache.mode == 'auto' and panel_budget
                    and len(grains_table) >= 2 and check_if_canceled_func is None
                    and type(instr) is instrument.HEDMInstrument):
                from ._images import share_fit_frames

                share_fit_frames(dict(params, imgser_dict=readers), grains_table, panel_budget,
                                 allow_foreground=energy_file is None and len(grains_table) >= 2 * nproc)
            # For frame cache, we need to load in all of the data up-front
            # so it can use fork multiprocessing to share with the other
            # processes. Otherwise, every process will load in the data on
            # its own. Accessing one frame in the imageseries is currently
            # all we need to do to trigger frame caches to load in all the data.
            for panel, ims in sources.items():
                if ims is readers[panel]:
                    ims[0]

        logger.info(
            "\tstarting fit on %d processes with chunksize %d", nproc, chunksize
        )
        start = timeit.default_timer()
        pool = constants.mp_context.Pool(nproc, fit_grain_FF_init, (params,))
        try:
            async_result = pool.map_async(
                fit_grain_FF_reduced,
                grains_table,
                chunksize=chunksize,
            )
            while not async_result.ready():
                if check_if_canceled_func and check_if_canceled_func():
                    logger.info('Fit grains canceled.')
                    # Perform an early return if we need to cancel.
                    return None

                async_result.wait(0.25)

            fit_results = async_result.get()
            pool.close()
        finally:
            pool.terminate()
            pool.join()
        elapsed = timeit.default_timer() - start
    logger.info("fitting took %f seconds", elapsed)
    if return_pull_spots_data:
        spots_data = {result[0]: result[4] for result in fit_results}
        fit_results = [result[:4] for result in fit_results]
        return fit_results, spots_data
    return fit_results
