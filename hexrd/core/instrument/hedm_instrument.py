# -*- coding: utf-8 -*-
# =============================================================================
# Copyright (c) 2012, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by Joel Bernier <bernier2@llnl.gov> and others.
# LLNL-CODE-529294.
# All rights reserved.
#
# This file is part of HEXRD. For details on dowloading the source,
# see the file COPYING.
#
# Please also see the file LICENSE.
#
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License (as published by the Free
# Software Foundation) version 2.1 dated February 1999.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the IMPLIED WARRANTY OF MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE. See the terms and conditions of the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program (see file LICENSE); if not, write to
# the Free Software Foundation, Inc., 59 Temple Place, Suite 330,
# Boston, MA 02111-1307 USA or visit <http://www.gnu.org/licenses/>.
# =============================================================================
"""
Created on Fri Dec  9 13:05:27 2016

@author: bernier2
"""
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
import copy
import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Literal, Optional, Union, TypedDict, NotRequired, cast
from tqdm import tqdm

import yaml

import h5py

import numpy as np
from numpy import histogram
from numpy.typing import NDArray

from io import IOBase

from scipy import ndimage
from scipy.linalg import logm
from skimage.measure import regionprops

from hexrd.core import constants
from hexrd.core.imageseries import ImageSeries
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.fitting.utils import fit_ring
from hexrd.core.gridutil import make_tolerance_grid
from hexrd.core import matrixutil as mutil
from hexrd.core.transforms.xfcapi import (
    angles_to_gvec,
    gvec_to_xy,
    make_sample_rmat,
    make_rmat_of_expmap,
    unit_vector,
)

# TODO: Resolve extra-core-dependency
from hexrd.hedm import xrdutil
from hexrd.hed.xrdutil import _project_on_detector_plane
from hexrd.core.material.crystallography import PlaneData
from hexrd.core import constants as ct
from hexrd.core.rotations import mapAngle
from hexrd.core import distortion as distortion_pkg
from hexrd.core.utils.concurrent import distribute_tasks
from hexrd.core.utils.hdf5 import HDF5Value, unwrap_dict_to_h5, unwrap_h5_to_dict
from hexrd.core.utils.panel_buffer import (
    panel_buffer_as_2d_array,
    panel_buffer_from_str,
)
from hexrd.core.utils.yaml import NumpyToNativeDumper
from hexrd.core.valunits import valWUnit
from hexrd.powder.wppf import LeBail

from .cylindrical_detector import CylindricalDetector
from .detector import (
    beam_energy_DFLT,
    Detector,
    max_workers_DFLT,
    _interpolate_bilinear,
)
from .planar_detector import PlanarDetector

from skimage.draw import polygon
from skimage.util import random_noise
from hexrd.powder.wppf import wppfsupport


logger = logging.getLogger()
logger.setLevel('INFO')

# =============================================================================
# PARAMETERS
# =============================================================================

instrument_name_DFLT = 'instrument'

beam_vec_DFLT = ct.beam_vec
source_distance_DFLT = np.inf

eta_vec_DFLT = ct.eta_vec

panel_id_DFLT = 'generic'
nrows_DFLT = 2048
ncols_DFLT = 2048
pixel_size_DFLT = (0.2, 0.2)

tilt_params_DFLT = np.zeros(3)
t_vec_d_DFLT = np.r_[0.0, 0.0, -1000.0]

chi_DFLT = 0.0
t_vec_s_DFLT = np.zeros(3)

multi_ims_key = ct.shared_ims_key
ims_classes = (ImageSeries, ProcessedImageSeries, OmegaImageSeries)

buffer_key = 'buffer'
distortion_key = 'distortion'

# =============================================================================
# UTILITY METHODS
# =============================================================================


def generate_chunks(nrows, ncols, base_nrows, base_ncols, row_gap=0, col_gap=0):
    """
    Generate chunking data for regularly tiled composite detectors.

    Parameters
    ----------
    nrows : int
        DESCRIPTION.
    ncols : int
        DESCRIPTION.
    base_nrows : int
        DESCRIPTION.
    base_ncols : int
        DESCRIPTION.
    row_gap : int, optional
        DESCRIPTION. The default is 0.
    col_gap : int, optional
        DESCRIPTION. The default is 0.

    Returns
    -------
    rects : array_like
        The (nrows*ncols, ) list of ROI specs (see Notes).
    labels : array_like
        The (nrows*ncols, ) list of ROI (i, j) matrix indexing labels 'i_j'.

    Notes
    -----
    ProcessedImageSeries needs a (2, 2) array for the 'rect' kwarg:
        [[row_start, row_stop],
         [col_start, col_stop]]
    """
    row_starts = np.array([i * (base_nrows + row_gap) for i in range(nrows)])
    col_starts = np.array([i * (base_ncols + col_gap) for i in range(ncols)])
    rr = np.vstack([row_starts, row_starts + base_nrows])
    cc = np.vstack([col_starts, col_starts + base_ncols])
    rects = []
    labels = []
    for i in range(nrows):
        for j in range(ncols):
            this_rect = np.array([[rr[0, i], rr[1, i]], [cc[0, j], cc[1, j]]])
            rects.append(this_rect)
            labels.append('%d_%d' % (i, j))
    return rects, labels


def chunk_instrument(instr, rects, labels, use_roi=False):
    """
    Generate chunked config fro regularly tiled composite detectors.

    Parameters
    ----------
    instr : TYPE
        DESCRIPTION.
    rects : TYPE
        DESCRIPTION.
    labels : TYPE
        DESCRIPTION.

    Returns
    -------
    new_icfg_dict : TYPE
        DESCRIPTION.

    """
    icfg_dict = instr.write_config()
    new_icfg_dict = dict(
        beam=icfg_dict['beam'],
        oscillation_stage=icfg_dict['oscillation_stage'],
        detectors={},
    )
    for panel_id, panel in instr.detectors.items():
        pcfg_dict = panel.config_dict(instr.chi, instr.tvec)['detector']

        for pnum, pdata in enumerate(zip(rects, labels)):
            rect, label = pdata
            panel_name = f'{panel_id}_{label}'

            row_col_dim = np.diff(rect)  # (2, 1)
            shape = tuple(row_col_dim.flatten())
            center = rect[:, 0].reshape(2, 1) + 0.5 * row_col_dim

            sp_tvec = np.concatenate(
                [panel.pixelToCart(center.T).flatten(), np.zeros(1)]
            )

            tvec = np.dot(panel.rmat, sp_tvec) + panel.tvec

            # new config dict
            tmp_cfg = copy.deepcopy(pcfg_dict)

            # fix sizes
            tmp_cfg['pixels']['rows'] = shape[0]
            tmp_cfg['pixels']['columns'] = shape[1]
            if use_roi:
                tmp_cfg['pixels']['roi'] = (rect[0][0], rect[1][0])

            # update tvec
            tmp_cfg['transform']['translation'] = tvec.tolist()

            new_icfg_dict['detectors'][panel_name] = copy.deepcopy(tmp_cfg)

            if panel.panel_buffer is not None:
                buffer = panel.panel_buffer
                if isinstance(buffer, str):
                    buffer = panel_buffer_from_str(buffer, panel)

                if buffer.ndim == 2:  # have a mask array!
                    submask = buffer[rect[0, 0] : rect[0, 1], rect[1, 0] : rect[1, 1]]
                    new_icfg_dict['detectors'][panel_name]['buffer'] = submask
    return new_icfg_dict


def _parse_imgser_dict(
    imgser_dict: Mapping[str, OmegaImageSeries | NDArray[np.float64]],
    det_key: str,
    roi: Optional[tuple[tuple[int, int], ...]] = None,
    group: Optional[str] = None,
) -> OmegaImageSeries | ProcessedImageSeries | NDArray[np.float64]:
    """
    Associates a dict of imageseries to the target panel(s).

    Parameters
    ----------
    imgser_dict : dict[str, OmegaImageSeries | NDArray[np.float64]]
        The input dict of imageseries.  Either `det_key` is in imgser_dict, or
        the shared key is.  Entries can be an ImageSeries object or a 2- or 3-d
        ndarray of images.
    det_key : str
        The target detector key.
    roi : tuple or None, optional
        The roi of the target images.  Format is
            ((row_start, row_stop), (col_start, col_stop))
        The stops are used in the normal sense of a slice. The default is None.
    group : str or None, optional
        The detector group name. Used as a fallback key when `det_key` is not
        found in `imgser_dict`. The default is None.

    Raises
    ------
    RuntimeError
        If niether `det_key` nor the shared key is in the input imgser_dict;
        Also, if the shared key is specified but the roi is None.

    Returns
    -------
    ims : hexrd.core.imageseries
        The desired imageseries object.

    """
    # grab imageseries for this detector
    try:
        ims = imgser_dict[det_key]
    except KeyError:
        matched_det_keys = [det_key in k for k in imgser_dict]
        if multi_ims_key in imgser_dict:
            images_in = imgser_dict[multi_ims_key]
        elif np.any(matched_det_keys):
            if sum(matched_det_keys) != 1:
                raise RuntimeError(f"multiple entries found for '{det_key}'")
            # use boolean array to index the proper key
            # !!! these should be in the same order
            img_keys: NDArray[np.str_] = np.asarray(list(imgser_dict.keys()))
            matched_det_key = img_keys[matched_det_keys][0]
            images_in = imgser_dict[matched_det_key]
        elif group is not None and group in imgser_dict:
            # match by detector group name
            images_in = imgser_dict[group]
        else:
            raise RuntimeError(
                f"neither '{det_key}' nor '{multi_ims_key}' found"
                + 'in imageseries input'
            )

        # have images now
        if roi is None:
            raise RuntimeError("roi must be specified to use shared imageseries")

        if isinstance(images_in, ims_classes):
            # input is an imageseries of some kind
            ims = ProcessedImageSeries(
                images_in,
                [
                    ('rectangle', roi),
                ],
            )
            if isinstance(images_in, OmegaImageSeries):
                # if it was an OmegaImageSeries, must re-cast
                assert isinstance(ims, ProcessedImageSeries)
                ims = OmegaImageSeries(ims)
        elif isinstance(images_in, np.ndarray):
            # 2- or 3-d array of images
            ndim = images_in.ndim
            if ndim == 2:
                ims = images_in[roi[0][0] : roi[0][1], roi[1][0] : roi[1][1]]
            elif ndim == 3:
                nrows = roi[0][1] - roi[0][0]
                ncols = roi[1][1] - roi[1][0]
                n_images = len(images_in)
                ims = np.empty((n_images, nrows, ncols), dtype=images_in.dtype)
                for i, image in images_in:  # TODO: Is this meant to be an enumerate?
                    ims[i, :, :] = images_in[
                        roi[0][0] : roi[0][1], roi[1][0] : roi[1][1]
                    ]
            else:
                raise RuntimeError(f"image input dim must be 2 or 3; you gave {ndim}")
    return ims


def calc_beam_vec(azim, pola):
    """
    Calculate unit beam propagation vector from
    spherical coordinate spec in DEGREES.

    ...MAY CHANGE; THIS IS ALSO LOCATED IN XRDUTIL!
    """
    tht = np.radians(azim)
    phi = np.radians(pola)
    bv = np.r_[np.sin(phi) * np.cos(tht), np.cos(phi), np.sin(phi) * np.sin(tht)]
    return -bv


def calc_angles_from_beam_vec(bvec):
    """
    Return the azimuth and polar angle from a beam
    vector
    """
    bvec = np.atleast_1d(bvec).flatten()
    nvec = unit_vector(-bvec)
    azim = float(np.degrees(np.arctan2(nvec[2], nvec[0])))
    pola = float(np.degrees(np.arccos(nvec[1])))
    return azim, pola


def migrate_instrument_config(instrument_config):
    """utility function to generate old instrument config dictionary"""
    cfg_list = []
    for detector_id in instrument_config['detectors']:
        cfg_list.append(
            dict(
                detector=instrument_config['detectors'][detector_id],
                oscillation_stage=instrument_config['oscillation_stage'],
            )
        )
    return cfg_list


def angle_in_range(angle, ranges, ccw=True, units='degrees'):
    """
    Return the index of the first wedge the angle is found in

    WARNING: always clockwise; assumes wedges are not overlapping
    """
    tau = 360.0
    if units.lower() == 'radians':
        tau = 2 * np.pi
    w = np.nan
    for i, wedge in enumerate(ranges):
        amin = wedge[0]
        amax = wedge[1]
        check = amin + np.mod(angle - amin, tau)
        if check < amax:
            w = i
            break
    return w


# ???: move to gridutil?
def centers_of_edge_vec(edges):
    if np.asarray(edges).size < 2:
        raise ValueError("edges must be an array-like with at least 2 elements")
    return np.average(np.vstack([edges[:-1], edges[1:]]), axis=0)


def max_tth(instr):
    """
    Return the maximum Bragg angle (in radians) subtended by the instrument.

    Parameters
    ----------
    instr : hexrd.core.instrument.HEDMInstrument instance
        the instrument class to evalutate.

    Returns
    -------
    tth_max : float
        The maximum observable Bragg angle by the instrument in radians.
    """
    tth_max = 0.0
    for det in instr.detectors.values():
        ptth, _ = det.pixel_angles(origin=instr.tvec)
        valid = np.isfinite(ptth)
        if det.panel_buffer is not None:
            valid &= panel_buffer_as_2d_array(det)
        tth_max = np.max(ptth, where=valid, initial=tth_max)
    return tth_max


def pixel_resolution(instr):
    """
    Return the minimum, median, and maximum angular
    resolution of the instrument.

    Parameters
    ----------
    instr : HEDMInstrument instance
        An instrument.

    Returns
    -------
    tth_stats : float
        min/median/max tth resolution in radians.
    eta_stats : TYPE
        min/median/max eta resolution in radians.

    """
    max_tth = np.inf
    max_eta = np.inf
    min_tth = -np.inf
    min_eta = -np.inf
    ang_ps_full = []
    for panel in instr.detectors.values():
        angps = panel.angularPixelSize(
            np.stack(panel.pixel_coords, axis=0)
            .reshape(2, np.cumprod(panel.shape)[-1])
            .T
        )
        ang_ps_full.append(angps)
        max_tth = min(max_tth, np.min(angps[:, 0]))
        max_eta = min(max_eta, np.min(angps[:, 1]))
        min_tth = max(min_tth, np.max(angps[:, 0]))
        min_eta = max(min_eta, np.max(angps[:, 1]))
    med_tth, med_eta = np.median(np.vstack(ang_ps_full), axis=0).flatten()
    return (min_tth, med_tth, max_tth), (min_eta, med_eta, max_eta)


def max_resolution(instr):
    """
    Return the maximum angular resolution of the instrument.

    Parameters
    ----------
    instr : HEDMInstrument instance
        An instrument.

    Returns
    -------
    max_tth : float
        Maximum tth resolution in radians.
    max_eta : TYPE
        maximum eta resolution in radians.

    """
    max_tth = np.inf
    max_eta = np.inf
    for panel in instr.detectors.values():
        angps = panel.angularPixelSize(
            np.stack(panel.pixel_coords, axis=0)
            .reshape(2, np.cumprod(panel.shape)[-1])
            .T
        )
        mask = ~np.logical_or(np.isclose(angps[:, 0], 0), np.isclose(angps[:, 1], 0))
        max_tth = min(max_tth, np.min(angps[mask, 0]))
        max_eta = min(max_eta, np.min(angps[mask, 1]))
    return max_tth, max_eta


def _gaussian_dist(x, cen, fwhm):
    sigm = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-0.5 * (x - cen) ** 2 / sigm**2)


def _sigma_to_fwhm(sigm):
    return sigm * ct.sigma_to_fwhm


def _fwhm_to_sigma(fwhm):
    return fwhm / ct.sigma_to_fwhm


# =============================================================================
# CLASSES
# =============================================================================


class BeamVectorConfig(TypedDict):
    azimuth: float
    polar_angle: float


class EnergyCorrectionConfig(TypedDict):
    intercept: float
    slope: float
    axis: str


class BeamConfig(TypedDict):
    energy: float
    vector: BeamVectorConfig
    source_distance: NotRequired[float]
    energy_correction: NotRequired[EnergyCorrectionConfig | None]


class TransformConfig(TypedDict):
    tilt: Sequence[float] | NDArray[np.float64]
    translation: Sequence[float] | NDArray[np.float64]


class PixelConfig(TypedDict):
    rows: int
    columns: int
    size: Sequence[float] | NDArray[np.float64]
    roi: NotRequired[Sequence[int] | NDArray[np.int64]]


class DistortionConfig(TypedDict):
    function_name: str
    parameters: Sequence[float] | NDArray[np.float64] | Mapping[str, object]


class DetectorLayerConfig(TypedDict, total=False):
    material: str | None
    density: float | None
    thickness: float | None
    formula: str | None
    readout_length: float | None
    pre_U0: float | None


class DetectorConfig(TypedDict):
    transform: TransformConfig
    pixels: PixelConfig
    detector_type: NotRequired[str]
    group: NotRequired[str]
    distortion: NotRequired[DistortionConfig | None]
    saturation_level: NotRequired[float]
    buffer: NotRequired[Sequence[float] | np.ndarray | float | str | None]
    radius: NotRequired[float]
    filter: NotRequired[DetectorLayerConfig | None]
    coating: NotRequired[DetectorLayerConfig | None]
    phosphor: NotRequired[DetectorLayerConfig | None]


class CalibrationCrystalConfig(TypedDict):
    inv_stretch: Sequence[float] | NDArray[np.float64]
    orientation: Sequence[float] | NDArray[np.float64]
    position: Sequence[float] | NDArray[np.float64]


class OscillationStageConfig(TypedDict):
    translation: Sequence[float] | NDArray[np.float64]
    chi: float


class InstrumentConfig(TypedDict):
    detectors: dict[str, DetectorConfig]
    beam: BeamConfig | dict[str, BeamConfig]
    oscillation_stage: OscillationStageConfig
    id: NotRequired[str]
    physics_package: NotRequired[object]
    calibration_crystal: NotRequired[dict[int | str, CalibrationCrystalConfig]]


class HEDMInstrument(object):
    """
    Abstraction of XRD instrument.

    * Distortion needs to be moved to a class with registry; tuple unworkable
    * where should reference eta be defined? currently set to default config
    """

    def __init__(
        self,
        instrument_config: (
            InstrumentConfig | h5py.File | h5py.Group | str | Path | None
        ) = None,
        image_series: object | None = None,
        eta_vector: Sequence[float] | NDArray[np.float64] | None = None,
        instrument_name: str | None = None,
        tilt_calibration_mapping: object | None = None,
        max_workers: int | None = max_workers_DFLT,
        physics_package: object | None = None,
        active_beam_name: str | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        self._id = instrument_name_DFLT

        self._active_beam_name = active_beam_name
        self._beam_dict = {}

        if eta_vector is None:
            self._eta_vector = eta_vec_DFLT
        else:
            self._eta_vector = eta_vector

        self.max_workers = max_workers

        self.physics_package = physics_package
        self._tvec: NDArray[np.float64] = t_vec_s_DFLT
        self._chi = chi_DFLT
        self._detectors: dict[str, PlanarDetector | CylindricalDetector] = {}

        # Normalize both owned files and caller-owned groups while the file
        # remains open. Only handles opened here belong to the ExitStack.
        with ExitStack() as stack:
            if isinstance(instrument_config, (str, Path)):
                config_path = Path(instrument_config).expanduser().absolute()
                if config_dir is None:
                    config_dir = config_path.parent
                if h5py.is_hdf5(config_path):
                    instrument_config = stack.enter_context(h5py.File(config_path, 'r'))
                else:
                    with config_path.open() as stream:
                        instrument_config = yaml.safe_load(stream)
            if isinstance(instrument_config, h5py.File):
                instrument_config = instrument_config['instrument']
            if isinstance(instrument_config, h5py.Group):
                if config_dir is None:
                    config_dir = Path(instrument_config.file.filename).absolute().parent
                if active_beam_name is None:
                    self._active_beam_name = instrument_config.attrs.get('active_beam')
                tmp: dict[str, object] = {}
                unwrap_h5_to_dict(instrument_config, tmp)
                instrument_config = cast(InstrumentConfig, tmp)
        if instrument_config is not None:
            if not isinstance(instrument_config, dict):
                raise RuntimeError(
                    "instrument_config must be a file path, HDF5 file, "
                    "instrument group, or dictionary. "
                    f"You gave a {type(instrument_config)}"
                )
            assert instrument_config is not None
            if instrument_name is None:
                if 'id' in instrument_config:
                    self._id = instrument_config['id']
            else:
                self._id = instrument_name

            self._num_panels = len(instrument_config['detectors'])

            if instrument_config.get('physics_package', None) is not None:
                self.physics_package = instrument_config['physics_package']

            xrs_config = instrument_config['beam']
            if 'energy' in xrs_config and 'vector' in xrs_config:
                # Assume single beam. Load the same way as multibeam
                xrs_config = cast(BeamConfig, xrs_config)
                if self._active_beam_name is None:
                    self._create_default_beam()
                self._beam_dict[self.active_beam_name] = {
                    'energy': xrs_config['energy'],
                    'vector': calc_beam_vec(
                        xrs_config['vector']['azimuth'],
                        xrs_config['vector']['polar_angle'],
                    ),
                    'distance': xrs_config.get('source_distance', np.inf),
                    'energy_correction': xrs_config.get('energy_correction', None),
                }
            else:
                # Multi beam load
                for beam_name, beam in cast(dict[str, BeamConfig], xrs_config).items():
                    self._beam_dict[beam_name] = {
                        'energy': beam['energy'],
                        'vector': calc_beam_vec(
                            beam['vector']['azimuth'],
                            beam['vector']['polar_angle'],
                        ),
                        'distance': beam.get('source_distance', np.inf),
                        'energy_correction': beam.get('energy_correction', None),
                    }

            # Set the active beam name if not set already
            if self._active_beam_name is None:
                self._active_beam_name = next(iter(self._beam_dict))

            # now build detector dict
            for det_id, det_info in instrument_config['detectors'].items():
                det_group = det_info.get('group')  # optional detector group
                pixel_info = det_info['pixels']
                affine_info = det_info['transform']
                detector_type = det_info.get('detector_type', 'planar')
                filter = det_info.get('filter', None)
                coating = det_info.get('coating', None)
                phosphor = det_info.get('phosphor', None)
                saturation_level = det_info.get('saturation_level', 2**16)
                shape = (pixel_info['rows'], pixel_info['columns'])

                panel_buffer: NDArray[np.float64] | str | None = None
                if buffer_key in det_info:
                    det_buffer = det_info[buffer_key]
                    if det_buffer is not None:
                        if isinstance(det_buffer, np.ndarray):
                            if det_buffer.ndim == 2:
                                if det_buffer.shape != shape:
                                    msg = (
                                        f'Buffer shape for {det_id} '
                                        f'({det_buffer.shape}) does not match '
                                        f'detector shape ({shape})'
                                    )
                                    raise BufferShapeMismatchError(msg)
                            else:
                                if len(det_buffer) != 2:
                                    raise ValueError(
                                        f"Buffer length for {det_id} must be 2"
                                    )
                            panel_buffer = det_buffer
                        elif isinstance(det_buffer, list):
                            panel_buffer = np.asarray(det_buffer)
                        elif isinstance(det_buffer, str):
                            panel_buffer = det_buffer
                        elif np.isscalar(det_buffer):
                            panel_buffer = np.asarray(det_buffer) * np.ones(2)
                        else:
                            raise RuntimeError(
                                "panel buffer spec invalid for %s" % det_id
                            )

                # optional roi
                roi = pixel_info.get('roi')

                # handle distortion
                distortion = None
                if distortion_key in det_info:
                    distortion_cfg = det_info[distortion_key]
                    if distortion_cfg is not None:
                        try:
                            func_name = distortion_cfg['function_name']
                            dparams = distortion_cfg['parameters']
                            if func_name == 'pixel_map_3d' and config_dir is not None:
                                dparams = dict(dparams)
                                resource = dparams.get('map_file')
                                if resource:
                                    dparams['map_file'] = str(
                                        Path(config_dir) / Path(resource).expanduser()
                                    )
                            distortion = distortion_pkg.get_mapping(func_name, dparams)
                        except KeyError:
                            raise RuntimeError("problem with distortion specification")
                if detector_type.lower() not in DETECTOR_TYPES:
                    msg = f'Unknown detector type: {detector_type}'
                    raise NotImplementedError(msg)

                DetectorClass = DETECTOR_TYPES[detector_type.lower()]
                kwargs = dict(
                    name=det_id,
                    rows=pixel_info['rows'],
                    cols=pixel_info['columns'],
                    pixel_size=pixel_info['size'],
                    panel_buffer=panel_buffer,
                    saturation_level=saturation_level,
                    tvec=affine_info['translation'],
                    tilt=affine_info['tilt'],
                    bvec=self.beam_vector,
                    xrs_dist=self.source_distance,
                    evec=self._eta_vector,
                    distortion=distortion,
                    roi=roi,
                    group=det_group,
                    max_workers=self.max_workers,
                    detector_filter=filter,
                    detector_coating=coating,
                    phosphor=phosphor,
                )

                if DetectorClass is CylindricalDetector:
                    # Add cylindrical detector kwargs
                    kwargs['radius'] = det_info.get('radius', 49.51)

                self._detectors[det_id] = DetectorClass(**kwargs)

            assert instrument_config is not None
            oscill_config = instrument_config['oscillation_stage']
            self._tvec = np.array(oscill_config['translation'], dtype=float)
            self._chi = float(oscill_config['chi'])
        else:
            # Default instrument
            if instrument_name is not None:
                self._id = instrument_name
            self._num_panels = 1
            self._create_default_beam()

            # FIXME: must add cylindrical
            self._detectors = dict(
                panel_id_DFLT=PlanarDetector(
                    rows=nrows_DFLT,
                    cols=ncols_DFLT,
                    pixel_size=pixel_size_DFLT,
                    tvec=t_vec_d_DFLT,
                    tilt=tilt_params_DFLT,
                    bvec=self.beam_vector,
                    xrs_dist=self.source_distance,
                    evec=self._eta_vector,
                    distortion=None,
                    roi=None,
                    group=None,
                    max_workers=self.max_workers,
                ),
            )
        self.update_memoization_sizes()

    @property
    def mean_detector_center(self) -> NDArray[np.float64]:
        """Return the mean center for all detectors"""
        centers = np.array([panel.tvec for panel in self.detectors.values()])
        return centers.sum(axis=0) / len(centers)

    def mean_group_center(self, group: str) -> NDArray[np.float64]:
        """Return the mean center for detectors belonging to a group"""
        centers = np.array([x.tvec for x in self.detectors_in_group(group).values()])
        return centers.sum(axis=0) / len(centers)

    @property
    def detector_groups(self) -> list[str]:
        groups = []
        for panel in self.detectors.values():
            group = panel.group
            if group is not None and group not in groups:
                groups.append(group)

        return groups

    def detectors_in_group(self, group: str) -> dict[str, Detector]:
        return {k: v for k, v in self.detectors.items() if v.group == group}

    # properties for physical size of rectangular detector
    @property
    def id(self):
        return self._id

    @property
    def num_panels(self):
        return self._num_panels

    @property
    def detectors(self) -> Mapping[str, Detector]:
        return self._detectors

    @property
    def detector_parameters(self):
        pdict = {}
        for key, panel in self.detectors.items():
            pdict[key] = panel.config_dict(
                self.chi,
                self.tvec,
                beam_energy=self.beam_energy,
                beam_vector=self.beam_vector,
                style='hdf5',
            )
        return pdict

    @property
    def tvec(self):
        return self._tvec

    @tvec.setter
    def tvec(self, x):
        x = np.array(x, dtype=float).flatten()
        assert len(x) == 3, 'input must have length = 3'
        self._tvec = x

    @property
    def chi(self):
        return self._chi

    @chi.setter
    def chi(self, x):
        self._chi = float(x)

    @property
    def beam_energy(self) -> float:
        return self.active_beam['energy']

    @beam_energy.setter
    def beam_energy(self, x: float):
        self.active_beam['energy'] = float(x)
        self.beam_dict_modified()

    @property
    def beam_wavelength(self):
        return ct.keVToAngstrom(self.beam_energy)

    @property
    def has_multi_beam(self) -> bool:
        return len(self.beam_dict) > 1

    @property
    def beam_dict(self) -> dict:
        return self._beam_dict

    def _create_default_beam(self):
        name = 'XRS1'
        self._beam_dict[name] = {
            'energy': beam_energy_DFLT,
            'vector': beam_vec_DFLT.copy(),
            'distance': np.inf,
            'energy_correction': None,
        }

        if self._active_beam_name is None:
            self._active_beam_name = name

    @property
    def beam_names(self) -> list[str]:
        return list(self.beam_dict)

    def xrs_beam_energy(self, beam_name: Optional[str]) -> float:
        if beam_name is None:
            beam_name = self.active_beam_name

        return self.beam_dict[beam_name]['energy']

    @property
    def active_beam_name(self) -> str | None:
        return self._active_beam_name

    @active_beam_name.setter
    def active_beam_name(self, name: str):
        if name not in self.beam_dict:
            raise ValueError(f'"{name}" is not present in "{self.beam_names}"')

        self._active_beam_name = name

        # Update anything beam related where we need to
        self._update_panel_beams()

    def beam_dict_modified(self):
        # A function to call to indicate that the beam dict was modified.
        # Update anything beam related where we need to
        self._update_panel_beams()

    @property
    def active_beam(self) -> dict:
        return self.beam_dict[self.active_beam_name]

    def _update_panel_beams(self):
        # FIXME: maybe we shouldn't store these on the panels?
        # Might be hard to fix, though...
        for panel in self.detectors.values():
            panel.bvec = self.beam_vector
            panel.xrs_dist = self.source_distance

    @property
    def beam_vector(self) -> NDArray[np.float64]:
        return self.active_beam['vector']

    @beam_vector.setter
    def beam_vector(self, x: NDArray[np.float64]):
        """Accepts either a 3-element unit vector, or a 2-element
        (azimuth, polar angle) pair in degrees to set the beam vector."""
        x = np.array(x).flatten()
        if len(x) not in (2, 3):
            raise ValueError("beam_vector must be a 2 or 3-element array-like")

        if len(x) == 3:
            if np.abs(np.linalg.norm(x) - 1) > np.finfo(float).eps:
                raise ValueError("beam_vector must be a unit vector")
            bvec = x
        elif len(x) == 2:
            bvec = calc_beam_vec(*x)

        # Modify the beam vector for the active beam dict
        self.active_beam['vector'] = bvec
        self.beam_dict_modified()

    @property
    def source_distance(self):
        return self.active_beam['distance']

    @source_distance.setter
    def source_distance(self, x):
        assert np.isscalar(x), f"'source_distance' must be a scalar; you input '{x}'"
        self.active_beam['distance'] = x
        self.beam_dict_modified()

    @property
    def energy_correction(self) -> Union[dict, None]:
        """Energy correction dict appears as follows:

        {
            # The beam energy gradient center, along the specified
            # axis, in millimeters.
            'intercept': 0.0,

            # The slope of the beam energy gradient along the
            # specified axis, in eV/mm.
            'slope': 0.0,

            # The specified axis for the beam energy gradient,
            # either 'x' or 'y'.
            'axis': 'y',
        }
        """
        return self.active_beam['energy_correction']

    @energy_correction.setter
    def energy_correction(self, v: Union[dict, None]):
        if v is not None:
            # First validate
            keys = sorted(list(v))
            default_keys = sorted(list(self.create_default_energy_correction()))
            if keys != default_keys:
                raise ValueError(
                    f'energy_correction keys do not match required keys.\nGot: {keys}\nExpected: {default_keys}'
                )

        self.active_beam['energy_correction'] = v

    @staticmethod
    def create_default_energy_correction() -> dict[str, float | str]:
        return {
            'intercept': 0.0,  # in mm
            'slope': 0.0,  # eV/mm
            'axis': 'y',
        }

    @property
    def eta_vector(self):
        return self._eta_vector

    @eta_vector.setter
    def eta_vector(self, x):
        x = np.array(x).flatten()
        if len(x) != 3:
            raise ValueError("eta_vector must be a 3-element array-like")
        elif np.abs(np.linalg.norm(x) - 1) > np.finfo(float).eps:
            raise ValueError("eta_vector must be a unit vector")
        self._eta_vector = x
        # ...maybe change dictionary item behavior for 3.x compatibility?
        for detector_id in self.detectors:
            panel = self.detectors[detector_id]
            panel.evec = self._eta_vector

    # =========================================================================
    # METHODS
    # =========================================================================

    def write_config(
        self,
        file: str | Path | h5py.File | None = None,
        style: str = 'yaml',
        calibration_dict: dict[int | str, CalibrationCrystalConfig] | None = None,
        **dataset_options: Any,
    ) -> InstrumentConfig:
        """Write YAML or HDF5, forwarding dataset options for numeric HDF5 arrays."""
        # initialize output dictionary
        if style.lower() not in ['yaml', 'hdf5']:
            raise ValueError(f"style must be 'yaml' or 'hdf5' but is '{style}'")

        # Multi beam writer
        beam_dict: dict[str, BeamConfig] = {}
        for beam_name, beam in self.beam_dict.items():
            azim, polar = calc_angles_from_beam_vec(beam['vector'])
            beam_dict[beam_name] = {
                'energy': beam['energy'],
                'vector': {
                    'azimuth': azim,
                    'polar_angle': polar,
                },
            }
            if beam.get('distance') != np.inf:
                beam_dict[beam_name]['source_distance'] = beam['distance']

            if beam.get('energy_correction') is not None:
                beam_dict[beam_name]['energy_correction'] = beam['energy_correction']

        det_dict: dict[str, DetectorConfig] = {}
        for det_name, detector in self.detectors.items():
            # grab panel config
            # !!! don't need beam or tvec
            # !!! have vetted style
            pdict = detector.config_dict(
                chi=self.chi,
                tvec=self.tvec,
                beam_energy=self.beam_energy,
                beam_vector=self.beam_vector,
                style=style,
            )
            det_dict[det_name] = pdict['detector']
        par_dict: InstrumentConfig = {
            'id': self.id,
            # Preserve the classical single-beam representation.
            'beam': next(iter(beam_dict.values())) if len(beam_dict) == 1 else beam_dict,
            'oscillation_stage': {'chi': self.chi, 'translation': self.tvec.tolist()},
            'detectors': det_dict,
        }
        if calibration_dict:
            par_dict['calibration_crystal'] = calibration_dict

        # handle output file if requested
        if file is not None:
            filename = file.filename if isinstance(file, h5py.File) else file
            directory = Path(filename).absolute().parent
            for det_name, config in det_dict.items():
                distortion = config.get('distortion')
                if distortion and distortion['function_name'] == 'pixel_map_3d':
                    mapping = self.detectors[det_name].distortion
                    distortion['parameters'] = mapping.export_parameters(directory)
            if style.lower() == 'yaml':
                with open(file, 'w') as f:
                    yaml.dump(par_dict, stream=f, Dumper=NumpyToNativeDumper)
            else:

                def _write_group(file: h5py.File) -> None:
                    instr_grp = file.create_group('instrument')
                    unwrap_dict_to_h5(
                        instr_grp, cast(dict[str, HDF5Value], par_dict),
                        asattr=False, **dataset_options,
                    )
                    if self.active_beam_name is not None:
                        instr_grp.attrs['active_beam'] = self.active_beam_name

                # hdf5
                if isinstance(file, (str, Path)):
                    with h5py.File(file, 'w') as f:
                        _write_group(f)
                elif isinstance(file, h5py.File):
                    _write_group(file)
                else:
                    raise TypeError("Unexpected file type.")

        return par_dict

    def extract_polar_maps(
        self,
        plane_data: PlaneData,
        imgser_dict: dict[str, OmegaImageSeries],
        active_hkls: Optional[NDArray[np.int32] | list[int]] = None,
        threshold: Optional[float] = None,
        tth_tol: Optional[float] = None,
        eta_tol: float = 0.25,
    ) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
        """
        Extract eta-omega maps from an imageseries.

        Quick and dirty way to histogram angular patch data for make
        pole figures suitable for fiber generation

        Pixels excluded by the panel buffer are not histogrammed. Eta bins
        with no unbuffered pixels are returned as NaN.

        Parameters
        ----------

        plane_data : hexrd.crystallography.PlaneData object
        imgser_dict : dict[str, OmegaImageSeries] object
            Dictionary of imageseries, one for each panel.
        active_hkls : list[int], optional
            List of active HKL IDs to extract. If None (default), all non-excluded
            reflections in plane_data are used.
        threshold : float, optional
            Intensity threshold for pixel inclusion. If None (default), no
            thresholding is applied.
        tth_tol : float, optional
            Tolerance for merging reflections in degrees. If None (default),
            falls back to `plane_data.tThWidth`.
        eta_tol : float, optional
            Eta bin width in degrees. If None (default), 0.25 degrees is used.

        Returns
        -------

        ring_maps_panel : dict[str, NDArray[np.float64]]
            Dictionary of eta-omega maps for each detector panel. Each map has
            shape (n_rings, n_omegas, n_eta_bins).
        eta_edges : NDArray[np.float64]
            The edges of the eta bins used in the histograms.

        TODO: streamline projection code
        TODO: normalization
        !!!: images must be non-negative!
        !!!: plane_data is NOT a copy!
        """
        if plane_data.tThWidth is None and tth_tol is None:
            raise RuntimeError(
                "tth_tol was not specified and plane_data.tThWidth is not set"
            )
        if tth_tol is not None:
            plane_data.tThWidth = np.radians(tth_tol)
        else:
            assert plane_data.tThWidth is not None
            tth_tol = np.degrees(plane_data.tThWidth)

        # make rings clipped to panel
        # !!! eta_idx has the same length as plane_data.exclusions
        #     each entry are the integer indices into the bins
        # !!! eta_edges is the list of eta bin EDGES; same for all
        #     detectors, so calculate it once
        # !!! grab first panel
        panel = next(iter(self.detectors.values()))
        _, _, tth_ranges, _, eta_edges = panel.make_powder_rings(
            plane_data,
            merge_hkls=False,
            delta_eta=eta_tol,
            full_output=True,
        )

        if active_hkls is not None:
            if not hasattr(active_hkls, '__len__'):
                raise TypeError("active_hkls must be an iterable with __len__")

            # these are all active reflection unique hklIDs
            # np.asarray: getHKLID may return a list, and `list == int` below is
            # a scalar bool -> np.where(scalar) raises "0d array nonzero".
            active_hklIDs = np.asarray(
                plane_data.getHKLID(plane_data.hkls, master=True)
            )

            # find indices
            idx = np.zeros_like(active_hkls, dtype=int)
            for i, input_hklID in enumerate(active_hkls):
                matches = np.where(active_hklIDs == input_hklID)[0]
                if len(matches) != 1:
                    raise RuntimeError(f"hklID '{input_hklID}' is invalid")
                idx[i] = matches[0]
            tth_ranges = tth_ranges[idx]

        delta_eta = eta_edges[1] - eta_edges[0]
        ncols_eta = len(eta_edges) - 1

        ring_maps_panel: dict[str, NDArray[np.float64]] = {
            k: np.empty((0, 0)) for k in self.detectors
        }
        for det_key in self.detectors:
            logger.info(f"working on detector '{det_key}'...")

            # grab panel
            panel = self.detectors[det_key]

            # pixel angular coords for the detector panel
            ptth, peta = panel.pixel_angles(origin=self.tvec)

            # pixels excluded by the panel buffer do not contribute
            panel_buffer = panel_buffer_as_2d_array(panel)

            # grab imageseries for this detector
            ims = _parse_imgser_dict(
                imgser_dict, det_key, roi=panel.roi, group=panel.group
            )
            assert isinstance(ims, OmegaImageSeries)

            # grab omegas from imageseries and squawk if missing
            try:
                omegas = ims.metadata['omega']
            except KeyError:
                raise RuntimeError(f"imageseries for '{det_key}' has no omega info")

            # initialize maps and assign by row (omega/frame)
            nrows_ome = len(omegas)

            # init map with NaNs
            shape = (len(tth_ranges), nrows_ome, ncols_eta)
            ring_maps = np.full(shape, np.nan)

            # Generate ring parameters once, and re-use them for each image
            ring_params = []
            for tthr in tth_ranges:
                kwargs = {
                    'tthr': tthr,
                    'ptth': ptth,
                    'peta': peta,
                    'eta_edges': eta_edges,
                    'delta_eta': delta_eta,
                    'panel_buffer': panel_buffer,
                }
                ring_params.append(_generate_ring_params(**kwargs))

            # Divide up the images among processes
            tasks = distribute_tasks(len(ims), self.max_workers)
            func = partial(
                _run_histograms,
                ims=ims,
                tth_ranges=tth_ranges,
                ring_maps=ring_maps,
                ring_params=ring_params,
                threshold=threshold,
            )

            max_workers = self.max_workers
            if max_workers == 1 or len(tasks) == 1:
                # Just execute it serially.
                for task in tasks:
                    func(task)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Evaluate the results via `list()`, so that if an
                    # exception is raised in a thread, it will be re-raised
                    # and visible to the user.
                    list(executor.map(func, tasks))

            ring_maps_panel[det_key] = ring_maps

        return ring_maps_panel, eta_edges

    def extract_line_positions(
        self,
        plane_data,
        imgser_dict,
        tth_tol=None,
        eta_tol=1.0,
        npdiv=2,
        eta_centers=None,
        collapse_eta=True,
        collapse_tth=False,
        do_interpolation=True,
        do_fitting=False,
        tth_distortion=None,
        fitting_kwargs=None,
    ):
        """
        Perform annular interpolation on diffraction images.

        Provides data for extracting the line positions from powder diffraction
        images, pole figure patches from imageseries, or Bragg peaks from
        Laue diffraction images.

        Parameters
        ----------
        plane_data : hexrd.crystallography.PlaneData object or array_like
            Object determining the 2theta positions for the integration
            sectors.  If PlaneData, this will be all non-excluded reflections,
            subject to merging within PlaneData.tThWidth.  If array_like,
            interpreted as a list of 2theta angles IN DEGREES.
        imgser_dict : dict
            Dictionary of powder diffraction images, one for each detector.
        tth_tol : scalar, optional
            The radial (i.e. 2theta) width of the integration sectors
            IN DEGREES.  This arg is required if plane_data is array_like.
            The default is None.
        eta_tol : scalar, optional
            The azimuthal (i.e. eta) width of the integration sectors
            IN DEGREES. The default is 1.
        npdiv : int, optional
            The number of oversampling pixel subdivision (see notes).
            The default is 2.
        eta_centers : array_like, optional
            The desired azimuthal sector centers.  The default is None.  If
            None, then bins are distrubted sequentially from (-180, 180).
        collapse_eta : bool, optional
            Flag for summing sectors in eta. The default is True.
        collapse_tth : bool, optional
            Flag for summing sectors in 2theta. The default is False.
        do_interpolation : bool, optional
            If True, perform bilinear interpolation. The default is True.
        do_fitting : bool, optional
            If True, then perform spectrum fitting, and append the results
            to the returned data. collapse_eta must also be True for this
            to have any effect. The default is False.
        tth_distortion : special class, optional
            for special case of pinhole camera distortions.
            See classes in hexrd.xrdutil.phutil
        fitting_kwargs : dict, optional
            kwargs passed to hexrd.core.fitting.utils.fit_ring if do_fitting is True

        Raises
        ------
        RuntimeError
            DESCRIPTION.

        Returns
        -------
        panel_data : dict
            Dictionary over the detctors with the following structure:
                [list over (merged) 2theta ranges]
                  [list over valid eta sectors]
                    [angle data <input dependent>,
                     bin intensities <input dependent>,
                     fitting results <input dependent>]

        Notes
        -----
        TODO: May change the array_like input units to degrees.
        TODO: rename function.

        """

        if fitting_kwargs is None:
            fitting_kwargs = {}

        # =====================================================================
        # LOOP OVER DETECTORS
        # =====================================================================
        logger.info("Interpolating ring data")
        pbar_dets = partial(
            tqdm,
            total=self.num_panels,
            desc="Detector",
            position=self.num_panels,
        )

        # Split up the workers among the detectors
        max_workers_per_detector = max(1, self.max_workers // self.num_panels)

        kwargs = {
            'plane_data': plane_data,
            'tth_tol': tth_tol,
            'eta_tol': eta_tol,
            'eta_centers': eta_centers,
            'npdiv': npdiv,
            'collapse_tth': collapse_tth,
            'collapse_eta': collapse_eta,
            'do_interpolation': do_interpolation,
            'do_fitting': do_fitting,
            'fitting_kwargs': fitting_kwargs,
            'tth_distortion': tth_distortion,
            'max_workers': max_workers_per_detector,
        }
        func = partial(_extract_detector_line_positions, **kwargs)

        def make_instr_cfg(panel):
            return panel.config_dict(
                chi=self.chi,
                tvec=self.tvec,
                beam_energy=self.beam_energy,
                beam_vector=self.beam_vector,
                style='hdf5',
            )

        images = []
        for detector_id, panel in self.detectors.items():
            images.append(_parse_imgser_dict(
                imgser_dict, detector_id, roi=panel.roi, group=panel.group
            ))

        panels = [self.detectors[k] for k in self.detectors]
        instr_cfgs = [make_instr_cfg(x) for x in panels]
        pbp_array = np.arange(self.num_panels)
        iter_args = zip(panels, instr_cfgs, images, pbp_array)
        # Never spawn more processes than max_workers. Instruments with many
        # subpanels would otherwise exhaust memory (notably on Windows).
        with ProcessPoolExecutor(
            mp_context=constants.mp_context,
            max_workers=min(self.num_panels, self.max_workers),
        ) as executor:
            results = list(pbar_dets(executor.map(func, iter_args)))

        panel_data = {}
        for det, res in zip(self.detectors, results):
            panel_data[det] = res

        return panel_data

    def simulate_powder_pattern(
        self, mat_list, params=None, bkgmethod=None, origin=None, noise=None
    ):
        """
        Generate powder diffraction iamges from specified materials.

        Parameters
        ----------
        mat_list : array_like (n, )
            List of Material classes.
        params : dict, optional
            Dictionary of LeBail parameters (see Notes). The default is None.
        bkgmethod : dict, optional
            Background function specification. The default is None.
        origin : array_like (3,), optional
            Vector describing the origin of the diffrction volume.
            The default is None, wiich is equivalent to [0, 0, 0].
        noise : str, optional
            Flag describing type of noise to be applied. The default is None.

        Returns
        -------
        img_dict : dict
            Dictionary of diffraciton images over the detectors.

        Notes
        -----
        TODO: add more controls for noise function.
        TODO: modify hooks to LeBail parameters.
        TODO: add optional volume fraction weights for phases in mat_list
        """
        """
        >> @AUTHOR:     Saransh Singh, Lanwrence Livermore National Lab,
                        saransh1@llnl.gov
        >> @DATE:       01/22/2021 SS 1.0 original
        >> @DETAILS:    adding hook to WPPF class. this changes the input list
                        significantly
        """
        if origin is None:
            origin = self.tvec
        origin = np.asarray(origin).squeeze()
        assert len(origin) == 3, "origin must be a 3-element sequence"

        if bkgmethod is None:
            bkgmethod = {'chebyshev': 3}

        '''
        if params is none, fill in some sane default values
        only the first value is used. the rest of the values are
        the upper, lower bounds and vary flag for refinement which
        are not used but required for interfacing with WPPF

        zero_error : zero shift error
        U, V, W : Cagliotti parameters
        P, X, Y : Lorentzian parameters
        eta1, eta2, eta3 : Mixing parameters
        '''
        if params is None:
            # params = {'zero_error': [0.0, -1., 1., True],
            #           'U': [2e-1, -1., 1., True],
            #           'V': [2e-2, -1., 1., True],
            #           'W': [2e-2, -1., 1., True],
            #           'X': [2e-1, -1., 1., True],
            #           'Y': [2e-1, -1., 1., True]
            #           }
            params = wppfsupport._generate_default_parameters_LeBail(
                mat_list,
                1,
                bkgmethod,
            )
        '''
        use the material list to obtain the dictionary of initial intensities
        we need to make sure that the intensities are properly scaled by the
        lorentz polarization factor. since the calculation is done in the
        LeBail class, all that means is the initial intensity needs that factor
        in there
        '''
        img_dict = dict.fromkeys(self.detectors)

        # find min and max tth over all panels
        tth_mi = np.inf
        tth_ma = 0.0
        ptth_dict = dict.fromkeys(self.detectors)
        for det_key, panel in self.detectors.items():
            ptth, peta = panel.pixel_angles(origin=origin)
            tth_mi = min(tth_mi, ptth.min())
            tth_ma = max(tth_ma, ptth.max())
            ptth_dict[det_key] = ptth

        '''
        now make a list of two theta and dummy ones for the experimental
        spectrum this is never really used so any values should be okay. We
        could also pas the integrated detector image if we would like to
        simulate some realistic background. But thats for another day.
        '''
        # convert angles to degrees because thats what the WPPF expects
        tth_mi = np.degrees(tth_mi)
        tth_ma = np.degrees(tth_ma)

        # get tth angular resolution for instrument
        ang_res = max_resolution(self)

        # !!! calc nsteps by oversampling
        nsteps = int(np.ceil(2 * (tth_ma - tth_mi) / np.degrees(ang_res[0])))

        # evaulation vector for LeBail
        tth = np.linspace(tth_mi, tth_ma, nsteps)

        expt = np.vstack([tth, np.ones_like(tth)]).T

        wavelength = [
            valWUnit('lp', 'length', self.beam_wavelength, 'angstrom'),
            1.0,
        ]

        '''
        now go through the material list and get the intensity dictionary
        '''
        intensity = {}
        for mat in mat_list:

            multiplicity = mat.planeData.getMultiplicity()

            tth = mat.planeData.getTTh()

            LP = (1 + np.cos(tth) ** 2) / np.cos(0.5 * tth) / np.sin(0.5 * tth) ** 2

            intensity[mat.name] = {}
            intensity[mat.name]['synchrotron'] = (
                mat.planeData.structFact * LP * multiplicity
            )

        kwargs = {
            'expt_spectrum': expt,
            'params': params,
            'phases': mat_list,
            'wavelength': {'synchrotron': wavelength},
            'bkgmethod': bkgmethod,
            'intensity_init': intensity,
            'peakshape': 'pvtch',
        }

        self.WPPFclass = LeBail(**kwargs)

        self.simulated_spectrum = self.WPPFclass.spectrum_sim
        self.background = self.WPPFclass.background

        '''
        now that we have the simulated intensities, its time to get the
        two theta for the detector pixels and interpolate what the intensity
        for each pixel should be
        '''

        img_dict = dict.fromkeys(self.detectors)
        for det_key, panel in self.detectors.items():
            ptth = ptth_dict[det_key]

            img = np.interp(
                np.degrees(ptth),
                self.simulated_spectrum.x,
                self.simulated_spectrum.y + self.background.y,
            )

            if noise is None:
                img_dict[det_key] = img

            else:
                # Rescale to be between 0 and 1 so random_noise() will work
                prev_max = img.max()
                img /= prev_max

                if noise.lower() == 'poisson':
                    im_noise = random_noise(img, mode='poisson', clip=True)
                    mi = im_noise.min()
                    ma = im_noise.max()
                    if ma > mi:
                        im_noise = (im_noise - mi) / (ma - mi)

                elif noise.lower() == 'gaussian':
                    im_noise = random_noise(img, mode='gaussian', clip=True)

                elif noise.lower() == 'salt':
                    im_noise = random_noise(img, mode='salt')

                elif noise.lower() == 'pepper':
                    im_noise = random_noise(img, mode='pepper')

                elif noise.lower() == 's&p':
                    im_noise = random_noise(img, mode='s&p')

                elif noise.lower() == 'speckle':
                    im_noise = random_noise(img, mode='speckle', clip=True)

                # Now scale back up
                img_dict[det_key] = im_noise * prev_max

        return img_dict

    def simulate_rotation_series(
        self,
        plane_data: PlaneData,
        grain_param_list: list[Sequence[float]],
        eta_ranges: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
        ome_ranges: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
        ome_period: tuple[float, float] = (-np.pi, np.pi),
        wavelength: float | None = None,
        imgser_dict: dict[str, OmegaImageSeries] | None = None,
        beam_energy_iterations: int = 1,
    ) -> dict[str, tuple[list[np.ndarray], ...]]:
        """
        Simulate a rotation series over the instrument.

        Parameters
        ----------
        plane_data : TYPE
            DESCRIPTION.
        grain_param_list : TYPE
            DESCRIPTION.
        eta_ranges : TYPE, optional
            DESCRIPTION. The default is [(-np.pi, np.pi), ].
        ome_ranges : TYPE, optional
            DESCRIPTION. The default is [(-np.pi, np.pi), ].
        ome_period : TYPE, optional
            DESCRIPTION. The default is (-np.pi, np.pi).
        wavelength : TYPE, optional
            DESCRIPTION. The default is None.
        imgser_dict : dict, optional
            Map of detector IDs to OmegaImageSeries objects.  When the
            image series metadata contains ``beam_energy``, per-frame
            energies correct the nominal prediction within that series' omega coverage.
        beam_energy_iterations : int, optional
            Correction passes after the nominal solve, default 1. Zero disables
            per-frame correction in prediction; higher values repeat the frame lookup.
            With an energy trace, its omega coverage also filters nominal predictions.

        Returns
        -------
        results : TYPE
            DESCRIPTION.

        TODO: revisit output; dict, or concatenated list?
        """
        has_frame_energy = imgser_dict is not None and any(
            'beam_energy' in ims.metadata for ims in imgser_dict.values()
        )
        results = dict.fromkeys(self.detectors)
        for det_key, panel in self.detectors.items():
            ome_ims = None
            if has_frame_energy:
                ome_ims = _parse_imgser_dict(
                    imgser_dict,
                    det_key,
                    roi=panel.roi,
                    group=panel.group,
                )

            results[det_key] = panel.simulate_rotation_series(
                plane_data,
                grain_param_list,
                eta_ranges=eta_ranges,
                ome_ranges=ome_ranges,
                ome_period=ome_period,
                chi=self.chi,
                tVec_s=self.tvec,
                wavelength=wavelength,
                energy_correction=self.energy_correction,
                ome_image_series=ome_ims,
                beam_energy_iterations=beam_energy_iterations,
            )
        return results

    def _pull_spots_check_only(
        self,
        plane_data: PlaneData,
        grain_params: tuple[float, ...] | NDArray[np.float64],
        imgser_dict: Mapping[str, OmegaImageSeries | NDArray[np.float64]],
        tth_tol: float = 0.25,
        eta_tol: float = 1.0,
        ome_tol: float = 1.0,
        threshold: int = 10,
        eta_ranges: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
        ome_period: Optional[tuple[float, float]] = None,
        beam_energy_iterations: int = 1,
    ) -> tuple[list[np.bool_], defaultdict[str, list[list]]]:
        rMat_c = make_rmat_of_expmap(grain_params[:3])
        tVec_c = np.asarray(grain_params[3:6])

        oims0 = next(iter(imgser_dict.values()))
        # Assert because subsequent nested function calls are too broadly typed
        assert isinstance(oims0, OmegaImageSeries)
        omega_ranges = [
            np.radians([i['ostart'], i['ostop']]) for i in oims0.omegawedges.wedges
        ]
        if ome_period is None:
            ims = next(iter(imgser_dict.values()))
            assert isinstance(ims, OmegaImageSeries)
            ome_period = np.radians(ims.omega[0, 0] + np.array([0.0, 360.0]))

        delta_omega = oims0.omega[0, 1] - oims0.omega[0, 0]
        _, ome_grid = make_tolerance_grid(delta_omega, ome_tol, 1, adjust_window=True)

        sim_results = self.simulate_rotation_series(
            plane_data,
            [grain_params],
            eta_ranges=eta_ranges,
            ome_ranges=omega_ranges,
            ome_period=ome_period,
            imgser_dict=imgser_dict,
            beam_energy_iterations=beam_energy_iterations,
        )

        patch_has_signal = []
        output = defaultdict(list)
        for detector_id, panel in self.detectors.items():
            # pull out the OmegaImageSeries for this panel from input dict
            omega_image_series = _parse_imgser_dict(
                imgser_dict, detector_id, roi=panel.roi, group=panel.group
            )
            assert isinstance(omega_image_series, OmegaImageSeries)
            panel_buffer = panel_buffer_as_2d_array(panel)

            hkl_ids, hkls_p, ang_centers, xy_centers, ang_pixel_size = [
                item[0] for item in sim_results[detector_id]
            ]

            det_xy, mask = self._get_panel_mask(
                tth_tol, eta_tol, ang_centers, panel, rMat_c, tVec_c
            )

            patch_xys = det_xy.reshape(-1, 4, 2)[mask]
            hkls_p = hkls_p[mask]
            ang_centers = ang_centers[mask]
            hkl_ids = hkl_ids[mask]
            xy_centers = xy_centers[mask]
            ang_pixel_size = ang_pixel_size[mask]

            for ang_index, angs in enumerate(ang_centers):
                omega_eval = np.degrees(angs[2]) + ome_grid

                frame_indices = [
                    omega_image_series.omega_to_frame(omega)[0] for omega in omega_eval
                ]
                if -1 in frame_indices:
                    logger.warning(
                        f"window for {hkls_p[ang_index, :]} falls outside omega range"
                    )
                    continue

                ijs = panel.cartToPixel(patch_xys[ang_index])
                ii, jj = polygon(ijs[:, 0], ijs[:, 1])

                # Clip pixel indices to valid detector dimensions
                nrows, ncols = panel.shape
                np.clip(ii, 0, nrows - 1, out=ii)
                np.clip(jj, 0, ncols - 1, out=jj)

                patch_data_raw = np.stack(
                    [omega_image_series[i_frame, ii, jj] for i_frame in frame_indices],
                    axis=0,
                )

                # Pixels excluded by the panel buffer cannot count as signal
                patch_has_signal.append(
                    np.any(patch_data_raw[:, panel_buffer[ii, jj]] > threshold)
                )
                output[detector_id].append((ii, jj, frame_indices))

        return patch_has_signal, output

    def pull_spots(
        self,
        plane_data: PlaneData,
        grain_params: tuple | NDArray[np.float64],
        imgser_dict: dict,
        tth_tol: float = 0.25,
        eta_tol: float = 1.0,
        ome_tol: float = 1.0,
        npdiv: int = 2,
        threshold: int = 10,
        eta_ranges: Sequence[tuple] = ((-np.pi, np.pi),),
        ome_period: Optional[tuple] = None,
        dirname: str = 'results',
        filename: Optional[str] = None,
        output_format: Literal['text', 'hdf5'] = 'text',
        return_spot_list: bool = False,
        check_only: bool = False,
        interp: Literal['nearest', 'bilinear'] = 'nearest',
        quiet: Optional[Any] = None,
        beam_energy_iterations: int = 1,
    ) -> tuple[list[np.bool_], defaultdict[str, list[list]]]:
        """Extract reflection info from a rotation series.

        Input must be encoded as an OmegaImageseries object.

        plane_data : PlaneData
            Object containing crystallographic plane data
        grain_params : list or NDArray[np.float64]
            A 6-element array defining the grain's orientation and position.
            The first 3 elements are orientation parameters (exponential map),
            and the last 3 are the translation vector in the sample frame.
        imgser_dict : dict
            Map for detector IDs to OmegaImageSeries objects.
        tth_tol : float, optional
            Tolerance in 2-theta (radial direction) in degrees. Default 0.25.
        eta_tol : float, optional
            Tolerance in eta (azimuthal direction) in degrees. Default 1.0.
        ome_tol : float, optional
            Tolerance in omega (rotation) in degrees. Default 1.0.
        npdiv : int, optional
            Number of sub-pixel divisions for patch interpolation. Default 2.
        threshold : int, optional
            Intensity threshold for peak detection. Default 10.
        eta_ranges : list of tuple, optional
            List of (min, max) tuples defining valid eta ranges in radians.
            Default [(-np.pi, np.pi)].
        ome_period : tuple, optional
            (min, max) tuple defining the periodicity of omega in radians.
            If None, it is inferred from the image series. Default None.
        dirname : str, optional
            Directory path for saving output files. Default 'results'.
        filename : str, optional
            Base filename for output. If None, no files are written. Default None.
        output_format : str, optional
            Format for output files, either 'text' or 'hdf5'. Default 'text'.
        return_spot_list : bool, optional
            If True, the returned dictionary contains full patch data (images, coordinates)
            rather than just summary statistics. Default False.
        check_only : bool, optional
            If True, performs a geometric check to see if spots fall on the detector
            without performing full interpolation or integration. Default False.
        interp : str, optional
            Interpolation method for patch extraction. Options are 'bilinear' or 'nearest'.
            Default 'nearest'.
            With 'bilinear', samples touching a pixel masked by a 2-D or
            named panel buffer are zero-filled and excluded from peak labeling.

        beam_energy_iterations : int, optional
            Per-frame energy correction passes after nominal prediction, default 1.

        Returns
        -------
        patch_has_signal : list[bool]
            A list indicating whether signal was found for each predicted reflection.
        output : dict[str, list]
            A dictionary keyed by detector ID. The values are lists containing extracted
            spot data. If `return_spot_list`, these lists contain full patch
            arrays and coordinates; otherwise, they contain summary data.
        """
        if quiet is not None:
            logger.warning("'quiet' is deprecated and marked for removal.")

        if check_only:
            return self._pull_spots_check_only(
                plane_data,
                grain_params,
                imgser_dict,
                tth_tol=tth_tol,
                eta_tol=eta_tol,
                ome_tol=ome_tol,
                threshold=threshold,
                eta_ranges=eta_ranges,
                ome_period=ome_period,
                beam_energy_iterations=beam_energy_iterations,
            )

        from hexrd.hedm._images import LazyImages

        if filename is not None and not isinstance(filename, str):
            raise TypeError("filename must be a string type")

        if not isinstance(output_format, str):
            raise TypeError("output_format must be a string type")

        write_hdf5 = filename is not None and output_format == 'hdf5'
        write_text = filename is not None and output_format == 'text'

        rMat_c = make_rmat_of_expmap(grain_params[:3])
        tVec_c = np.asarray(grain_params[3:6])

        oims0 = next(iter(imgser_dict.values()))
        omega_ranges = [
            np.radians([i['ostart'], i['ostop']]) for i in oims0.omegawedges.wedges
        ]
        if ome_period is None:
            ims = next(iter(imgser_dict.values()))
            ome_period = np.radians(ims.omega[0, 0] + np.array([0.0, 360.0]))

        # delta omega in DEGREES grabbed from first imageseries in the dict
        delta_omega = oims0.omega[0, 1] - oims0.omega[0, 0]

        # make omega grid for frame expansion around reference frame in DEGREES
        ndiv_ome, ome_grid = make_tolerance_grid(
            delta_omega, ome_tol, 1, adjust_window=True
        )

        # generate structuring element for connected component labeling
        if ndiv_ome == 1:
            label_struct = ndimage.generate_binary_structure(2, 2)
        else:
            label_struct = ndimage.generate_binary_structure(3, 3)

        sim_results = self.simulate_rotation_series(
            plane_data,
            [grain_params],
            eta_ranges=eta_ranges,
            ome_ranges=omega_ranges,
            ome_period=ome_period,
            imgser_dict=imgser_dict,
            beam_energy_iterations=beam_energy_iterations,
        )

        if write_hdf5:
            writer_hdf5 = GrainDataWriter_h5(
                Path(dirname) / str(filename),
                self.write_config(),
                grain_params,
            )

        # =====================================================================
        # LOOP OVER PANELS
        # =====================================================================
        next_invalid_peak_id = -100
        patch_has_signal = []
        output = defaultdict(list)
        for detector_id, panel in self.detectors.items():
            hkl_ids, hkls_p, ang_centers, xy_centers, ang_pixel_size = [
                item[0] for item in sim_results[detector_id]
            ]

            _, mask = self._get_panel_mask(
                tth_tol, eta_tol, ang_centers, panel, rMat_c, tVec_c
            )

            hkls_p = hkls_p[mask]
            ang_centers = ang_centers[mask]
            hkl_ids = hkl_ids[mask]
            xy_centers = xy_centers[mask]

            patches = self._get_panel_patches(
                panel,
                ang_centers,
                ang_pixel_size[mask],
                tth_tol,
                eta_tol,
                rMat_c,
                tVec_c,
                npdiv,
            )
            omega_image_series = _parse_imgser_dict(
                imgser_dict, detector_id, roi=panel.roi, group=panel.group
            )
            assert isinstance(omega_image_series, OmegaImageSeries)

            if write_text:
                output_dir = Path(dirname) / detector_id
                output_dir.mkdir(parents=True, exist_ok=True)
                writer_text = PatchDataWriter(output_dir / str(filename))

            reader = omega_image_series._adapter if type(omega_image_series) is OmegaImageSeries else None
            foreground = reader._foreground if type(reader) is LazyImages else None
            if foreground is not None and (interp != 'nearest' or return_spot_list or write_hdf5
                    or foreground.threshold != threshold or foreground.shape != panel.shape):
                foreground = None
            nrows, ncols = panel.shape
            panel_buffer = panel_buffer_as_2d_array(panel)
            for patch_id, (vtx_angs, _, _, areas, xy_eval, ijs) in enumerate(patches):
                prows, pcols = areas.shape
                hkl_id, hkl = hkl_ids[patch_id], hkls_p[patch_id, :]

                tth_edges = vtx_angs[0][0, :]
                eta_edges = vtx_angs[1][:, 0]
                delta_ttheta = tth_edges[1] - tth_edges[0]
                delta_eta = eta_edges[1] - eta_edges[0]

                omega_eval = np.degrees(ang_centers[patch_id, 2]) + ome_grid

                frame_indices = [
                    omega_image_series.omega_to_frame(omega)[0] for omega in omega_eval
                ]
                if -1 in frame_indices:
                    logger.warning(f"window for {hkl} falls outside omega range")
                    continue

                # Clip pixel indices to valid detector dimensions
                ijs = (
                    np.clip(ijs[0], 0, nrows - 1),
                    np.clip(ijs[1], 0, ncols - 1),
                )

                omega_edges = omega_image_series.omega[frame_indices[0]][0]
                patch_data_raw = foreground.sample(frame_indices, ijs) if foreground is not None else np.stack(
                    [omega_image_series[i, ijs[0], ijs[1]] for i in frame_indices],
                    axis=0,
                )

                # zero out pixels excluded by the panel buffer so they
                # cannot register as signal or contribute to intensities
                valid_pixels = panel_buffer[ijs[0], ijs[1]]
                # Missing intersections become sentinel indices, then get
                # clipped above. They must not sample the detector corner.
                valid_pixels &= np.isfinite(xy_eval).all(axis=0)
                patch_data_raw[:, ~valid_pixels] = 0

                contains_signal = np.any(patch_data_raw[:, valid_pixels] > threshold)
                patch_has_signal.append(contains_signal)

                # initialize spot data parameters
                peak_id = next_invalid_peak_id
                sum_intensities = np.nan
                max_intensities = np.nan
                meas_angs = np.full(3, np.nan)
                meas_xy = np.full(2, np.nan)

                patch_data = patch_data_raw

                # need to reshape eval pts for interpolation
                xy_eval = np.vstack([xy_eval[0].flatten(), xy_eval[1].flatten()]).T

                if contains_signal:
                    # overwrite patch data if using bilinear option
                    if interp == 'bilinear':
                        indices, weights = panel._bilinear_samples(xy_eval)
                        # Zero padding can exceed a negative threshold even
                        # when only a neighbor of the nearest pixel is masked.
                        valid_samples = np.zeros_like(valid_pixels)
                        valid_samples.flat[indices] = True
                        valid_pixels &= valid_samples
                        patch_data = np.zeros((len(frame_indices), prows, pcols))
                        for frame, i_frame in zip(patch_data, frame_indices):
                            frame.flat[indices] = _interpolate_bilinear(
                                omega_image_series[i_frame], **weights
                            )

                    # now we have interpolated patch data...
                    labels, num_peaks = ndimage.label(
                        (patch_data > threshold) & valid_pixels, label_struct
                    )

                    if num_peaks == 0:
                        continue

                    peak_id = patch_id
                    coms = np.vstack(
                        [x.centroid_weighted for x in regionprops(labels, patch_data)]
                    )
                    closest_peak_idx = np.argmin(
                        np.sum(
                            (coms - np.array(patch_data.shape) / 2) ** 2,
                            axis=1,
                        )
                    )

                    mask = labels == (closest_peak_idx + 1)

                    sum_intensities = patch_data[mask].sum()
                    max_intensities = patch_data_raw[mask].max()

                    meas_angs = np.hstack(
                        [
                            tth_edges[0]
                            + (0.5 + coms[closest_peak_idx][2]) * delta_ttheta,
                            eta_edges[0]
                            + (0.5 + coms[closest_peak_idx][1]) * delta_eta,
                            mapAngle(
                                np.radians(
                                    (
                                        omega_edges
                                        + (0.5 + coms[closest_peak_idx][0])
                                        * delta_omega
                                    )
                                ),
                                ome_period,
                            ),
                        ]
                    )

                    meas_xy = self._get_meas_xy(
                        panel,
                        meas_angs,
                        rMat_c,
                        tVec_c,
                    )

                if peak_id < 0:
                    # The peak is invalid. Decrement next invalid peak ID.
                    next_invalid_peak_id -= 1

                if write_text:
                    writer_text.dump_patch(
                        peak_id,
                        hkl_id,
                        hkl,
                        sum_intensities,
                        max_intensities,
                        ang_centers[patch_id],
                        meas_angs,
                        xy_centers[patch_id],
                        meas_xy,
                    )
                elif write_hdf5:
                    writer_hdf5.dump_patch(
                        detector_id,
                        patch_id,
                        peak_id,
                        hkl_id,
                        hkl,
                        tth_edges,
                        eta_edges,
                        np.radians(omega_eval),
                        xy_eval.T.reshape(2, prows, pcols),
                        ijs,
                        frame_indices,
                        patch_data,
                        ang_centers[patch_id],
                        xy_centers[patch_id],
                        meas_angs,
                        meas_xy,
                    )

                if return_spot_list:
                    # Full output
                    output[detector_id].append(
                        [
                            detector_id,
                            patch_id,
                            peak_id,
                            hkl_id,
                            hkl,
                            tth_edges,
                            eta_edges,
                            np.radians(omega_eval),
                            xy_eval.T.reshape(2, prows, pcols),
                            ijs,
                            frame_indices,
                            patch_data,
                            ang_centers[patch_id],
                            xy_centers[patch_id],
                            meas_angs,
                            meas_xy,
                        ]
                    )
                else:
                    # Trimmed output
                    output[detector_id].append(
                        [
                            peak_id,
                            hkl_id,
                            hkl,
                            sum_intensities,
                            max_intensities,
                            ang_centers[patch_id],
                            meas_angs,
                            meas_xy,
                            xy_centers[patch_id],
                        ]
                    )
            if write_text:
                writer_text.close()
        if write_hdf5:
            writer_hdf5.close()
        return patch_has_signal, output

    def _get_panel_mask(
        self,
        tth_tol: float,
        eta_tol: float,
        ang_centers: NDArray[np.float64],
        panel: Any,
        rMat_c: NDArray[np.float64],
        tVec_c: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        offsets = 0.5 * np.radians(
            [
                [-tth_tol, -eta_tol, 0],
                [-tth_tol, eta_tol, 0],
                [tth_tol, eta_tol, 0],
                [tth_tol, -eta_tol, 0],
            ]
        )
        lab_coords = (ang_centers[:, None, :] + offsets).reshape(-1, 3)
        det_xy, _, _ = _project_on_detector_plane(
            lab_coords,
            panel.rmat,
            rMat_c,
            self.chi,
            panel.tvec,
            tVec_c,
            self.tvec,
            panel.distortion,
        )

        _, on_panel = panel.clip_to_panel(det_xy, buffer_edges=True)
        mask = on_panel.reshape(-1, 4).all(axis=1)
        return det_xy, mask

    def _get_panel_patches(
        self,
        panel: Detector,
        ang_centers: NDArray[np.float64],
        ang_pixel_size: NDArray[np.float64],
        tth_tol: float,
        eta_tol: float,
        rMat_c: NDArray[np.float64],
        tvec_c: NDArray[np.float64],
        npdiv: int,
    ):
        instrument_config = panel.config_dict(
            self.chi,
            self.tvec,
            beam_energy=self.beam_energy,
            beam_vector=self.beam_vector,
            style='hdf5',
        )
        patches = xrdutil.make_reflection_patches(
            instrument_config,
            ang_centers[:, :2],
            ang_pixel_size,
            omega=ang_centers[:, 2],
            tth_tol=tth_tol,
            eta_tol=eta_tol,
            rmat_c=rMat_c,
            tvec_c=tvec_c,
            npdiv=npdiv,
            distortion=panel.distortion,
        )
        return patches

    def _get_meas_xy(
        self,
        panel: Detector,
        meas_angles: NDArray[np.float64],
        rMat_c: NDArray[np.float64],
        tVec_c: NDArray[np.float64],
    ):
        gvec_c = angles_to_gvec(
            meas_angles,
            self.beam_vector,
            chi=self.chi,
            rmat_c=rMat_c,
        )
        rMat_s = make_sample_rmat(self.chi, meas_angles[2])
        meas_xy = gvec_to_xy(
            gvec_c,
            panel.rmat,
            rMat_s,
            rMat_c,
            panel.tvec,
            self.tvec,
            tVec_c,
            self.beam_vector,
        )

        if panel.distortion is not None:
            origin = panel.diffraction_origins(rMat_s, self.tvec, tVec_c)
            meas_xy = panel.apply_distortion(
                np.atleast_2d(meas_xy), inverse=True, origin=origin
            ).flatten()
        return meas_xy

    def update_memoization_sizes(self):
        # Resize all known memoization functions to have a cache at least
        # the size of the number of detectors.
        all_panels = list(self.detectors.values())
        PlanarDetector.update_memoization_sizes(all_panels)
        CylindricalDetector.update_memoization_sizes(all_panels)

    def calc_transmission(
        self, rMat_s: Optional[NDArray[np.float64]] = None
    ) -> dict[str, NDArray[np.float64]]:
        """Calculate the transmission from the filter and polymer coating.

        The inverse of this number is the intensity correction that needs to be
        applied. Actual computation is done inside the detector class.
        """
        if rMat_s is None:
            rMat_s = ct.identity_3x3

        energy = self.beam_energy
        transmissions = {}
        for det_name, det in self.detectors.items():
            transmission_filter, transmission_phosphor = (
                det.calc_filter_coating_transmission(energy)
            )

            transmission = transmission_filter * transmission_phosphor

            if self.physics_package is not None:
                transmission_physics_package = det.calc_physics_package_transmission(
                    energy, rMat_s, self.physics_package
                )
                effective_pinhole_area = det.calc_effective_pinhole_area(
                    self.physics_package
                )

                transmission = (
                    transmission * transmission_physics_package * effective_pinhole_area
                )

            transmissions[det_name] = transmission
        return transmissions


# =============================================================================
# UTILITIES
# =============================================================================


class PatchDataWriter(object):
    """Class for dumping Bragg reflection data."""

    def __init__(self, filename):
        self._delim = '  '
        # fmt: off
        header_items = (
            '# ID', 'PID',
            'H', 'K', 'L',
            'sum(int)', 'max(int)',
            'pred tth', 'pred eta', 'pred ome',
            'meas tth', 'meas eta', 'meas ome',
            'pred X', 'pred Y',
            'meas X', 'meas Y'
        )
        self._header = self._delim.join([
            self._delim.join(np.tile('{:<6}', 5)).format(*header_items[:5]),
            self._delim.join(np.tile('{:<12}', 2)).format(*header_items[5:7]),
            self._delim.join(np.tile('{:<23}', 10)).format(*header_items[7:17])
        ])
        # fmt: on
        if isinstance(filename, IOBase):
            self.fid = filename
        else:
            self.fid = open(filename, 'w')
        self.fid.write(self._header + '\n')

    def __del__(self):
        self.close()

    def close(self):
        self.fid.close()

    def dump_patch(
        self, peak_id, hkl_id, hkl, spot_int, max_int, pangs, mangs, pxy, mxy
    ):
        """
        !!! maybe need to check that last four inputs are arrays
        """
        if mangs is None:
            spot_int = np.nan
            max_int = np.nan
            mangs = np.nan * np.ones(3)
            mxy = np.nan * np.ones(2)

        res = (
            [int(peak_id), int(hkl_id)]
            + np.array(hkl, dtype=int).tolist()
            + [spot_int, max_int]
            + pangs.tolist()
            + mangs.tolist()
            + pxy.tolist()
            + mxy.tolist()
        )

        output_str = self._delim.join(
            [
                self._delim.join(np.tile('{:<6d}', 5)).format(*res[:5]),
                self._delim.join(np.tile('{:<12e}', 2)).format(*res[5:7]),
                self._delim.join(np.tile('{:<23.16e}', 10)).format(*res[7:]),
            ]
        )
        self.fid.write(output_str + '\n')
        return output_str


class GrainDataWriter(object):
    """Class for dumping grain data."""

    def __init__(self, filename=None, array=None):
        """Writes to either file or np array

        Array must be initialized with number of rows to be written.
        """
        if filename is None and array is None:
            raise RuntimeError(
                'GrainDataWriter must be specified with filename or array'
            )

        self.array = None
        self.fid = None

        # array supersedes filename
        if array is not None:
            assert (
                array.shape[1] == 21
            ), f'grain data table must have 21 columns not {array.shape[21]}'
            self.array = array
            self._array_row = 0
            return

        self._delim = '  '
        # fmt: off
        header_items = (
            '# grain ID', 'completeness', 'chi^2',
            'exp_map_c[0]', 'exp_map_c[1]', 'exp_map_c[2]',
            't_vec_c[0]', 't_vec_c[1]', 't_vec_c[2]',
            'inv(V_s)[0,0]', 'inv(V_s)[1,1]', 'inv(V_s)[2,2]',
            'inv(V_s)[1,2]*sqrt(2)',
            'inv(V_s)[0,2]*sqrt(2)',
            'inv(V_s)[0,1]*sqrt(2)',
            'ln(V_s)[0,0]', 'ln(V_s)[1,1]', 'ln(V_s)[2,2]',
            'ln(V_s)[1,2]', 'ln(V_s)[0,2]', 'ln(V_s)[0,1]'
        )
        self._header = self._delim.join(
            [self._delim.join(
                np.tile('{:<12}', 3)
                ).format(*header_items[:3]),
             self._delim.join(
                np.tile('{:<23}', len(header_items) - 3)
                ).format(*header_items[3:])]
        )
        # fmt: on
        if isinstance(filename, IOBase):
            self.fid = filename
        else:
            self.fid = open(filename, 'w')
        self.fid.write(self._header + '\n')

    def __del__(self):
        self.close()

    def close(self):
        if self.fid is not None:
            self.fid.close()

    def dump_grain(self, grain_id, completeness, chisq, grain_params):
        assert len(grain_params) == 12, "len(grain_params) must be 12, not %d" % len(
            grain_params
        )

        # extract strain
        emat = logm(np.linalg.inv(mutil.vecMVToSymm(grain_params[6:])))
        evec = mutil.symmToVecMV(emat, scale=False)

        res = (
            [int(grain_id), completeness, chisq] + grain_params.tolist() + evec.tolist()
        )

        if self.array is not None:
            row = self._array_row
            assert row < self.array.shape[0], f'invalid row {row} in array table'
            self.array[row] = res
            self._array_row += 1
            return res

        # (else) format and write to file
        output_str = self._delim.join(
            [
                self._delim.join(['{:<12d}', '{:<12f}', '{:<12e}']).format(*res[:3]),
                self._delim.join(np.tile('{:<23.16e}', len(res) - 3)).format(*res[3:]),
            ]
        )
        self.fid.write(output_str + '\n')
        return output_str


class GrainDataWriter_h5(object):
    """Class for dumping grain results to an HDF5 archive.

    TODO: add material spec
    """

    def __init__(self, filename, instr_cfg, grain_params, use_attr=False):
        if isinstance(filename, h5py.File):
            self.fid = filename
        else:
            self.fid = h5py.File(filename + ".hdf5", "w")
        icfg = dict(instr_cfg)

        # add instrument groups and attributes
        self.instr_grp = self.fid.create_group('instrument')
        unwrap_dict_to_h5(self.instr_grp, icfg, asattr=use_attr)

        # add grain group
        self.grain_grp = self.fid.create_group('grain')
        rmat_c = make_rmat_of_expmap(grain_params[:3])
        tvec_c = np.array(grain_params[3:6]).flatten()
        vinv_s = np.array(grain_params[6:]).flatten()
        vmat_s = np.linalg.inv(mutil.vecMVToSymm(vinv_s))

        if use_attr:  # attribute version
            self.grain_grp.attrs.create('rmat_c', rmat_c)
            self.grain_grp.attrs.create('tvec_c', tvec_c)
            self.grain_grp.attrs.create('inv(V)_s', vinv_s)
            self.grain_grp.attrs.create('vmat_s', vmat_s)
        else:  # dataset version
            self.grain_grp.create_dataset('rmat_c', data=rmat_c)
            self.grain_grp.create_dataset('tvec_c', data=tvec_c)
            self.grain_grp.create_dataset('inv(V)_s', data=vinv_s)
            self.grain_grp.create_dataset('vmat_s', data=vmat_s)

        data_key = 'reflection_data'
        self.data_grp = self.fid.create_group(data_key)

        for det_key in self.instr_grp['detectors'].keys():
            self.data_grp.create_group(det_key)

    # FIXME: throws exception when called after close method
    # def __del__(self):
    #    self.close()

    def close(self):
        self.fid.close()

    def dump_patch(
        self,
        panel_id,
        i_refl,
        peak_id,
        hkl_id,
        hkl,
        tth_edges,
        eta_edges,
        ome_centers,
        xy_centers,
        ijs,
        frame_indices,
        spot_data,
        pangs,
        pxy,
        mangs,
        mxy,
        gzip=1,
    ):
        """
        to be called inside loop over patches

        default GZIP level for data arrays is 1
        """
        fi = np.array(frame_indices, dtype=int)

        panel_grp = self.data_grp[panel_id]
        spot_grp = panel_grp.create_group("spot_%05d" % i_refl)
        spot_grp.attrs.create('peak_id', int(peak_id))
        spot_grp.attrs.create('hkl_id', int(hkl_id))
        spot_grp.attrs.create('hkl', np.array(hkl, dtype=int))
        spot_grp.attrs.create('predicted_angles', pangs)
        spot_grp.attrs.create('predicted_xy', pxy)
        if mangs is None:
            mangs = np.nan * np.ones(3)
        spot_grp.attrs.create('measured_angles', mangs)
        if mxy is None:
            mxy = np.nan * np.ones(3)
        spot_grp.attrs.create('measured_xy', mxy)

        # get centers crds from edge arrays
        # FIXME: export full coordinate arrays, or just center vectors???
        #
        # ome_crd, eta_crd, tth_crd = np.meshgrid(
        #     ome_centers,
        #     centers_of_edge_vec(eta_edges),
        #     centers_of_edge_vec(tth_edges),
        #     indexing='ij')
        #
        # ome_dim, eta_dim, tth_dim = spot_data.shape

        # !!! for now just exporting center vectors for spot_data
        tth_crd = centers_of_edge_vec(tth_edges)
        eta_crd = centers_of_edge_vec(eta_edges)

        shuffle_data = True  # reduces size by 20%
        spot_grp.create_dataset(
            'tth_crd',
            data=tth_crd,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'eta_crd',
            data=eta_crd,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'ome_crd',
            data=ome_centers,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'xy_centers',
            data=xy_centers,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'ij_centers',
            data=ijs,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'frame_indices',
            data=fi,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        spot_grp.create_dataset(
            'intensities',
            data=spot_data,
            compression="gzip",
            compression_opts=gzip,
            shuffle=shuffle_data,
        )
        return


def _generate_ring_params(
    tthr: NDArray[np.float64],
    ptth: NDArray[np.float64],
    peta: NDArray[np.float64],
    eta_edges: NDArray[np.float64],
    delta_eta: float,
    panel_buffer: NDArray[np.bool_],
) -> Optional[
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        tuple[NDArray[np.intp], ...],
        NDArray[np.intp],
    ]
]:
    # mark pixels in the spec'd tth range, excluding pixels masked by the
    # panel buffer (True marks valid pixels), so eta bins falling entirely
    # within buffered regions are treated as off-detector (NaN in the
    # maps) rather than as measured zeros
    pixels_in_tthr = np.logical_and(ptth >= tthr[0], ptth <= tthr[1])
    pixels_in_tthr &= panel_buffer

    # catch case where ring isn't on detector
    if not np.any(pixels_in_tthr):
        return None

    pixel_ids = np.where(pixels_in_tthr)
    pixel_etas = peta[pixel_ids]
    reta_hist = histogram(pixel_etas, bins=eta_edges)[0]
    bins_on_detector = np.where(reta_hist)[0]

    return pixel_etas, eta_edges, pixel_ids, bins_on_detector


def _run_histograms(rows, ims, tth_ranges, ring_maps, ring_params, threshold):
    for i_row in range(*rows):
        image = ims[i_row]
        if threshold is not None:
            image = np.array(image)
            image[image < threshold] = 0.0

        for i_r, _ in enumerate(tth_ranges):
            params = ring_params[i_r]
            if params is None:
                continue

            pixel_etas, eta_edges, pixel_ids, bins_on_detector = params
            result = histogram(
                pixel_etas,
                bins=eta_edges,
                weights=np.asarray(image[pixel_ids], dtype=np.float64),
            )[0]
            ring_maps[i_r, i_row, bins_on_detector] = result[bins_on_detector]


def _extract_detector_line_positions(
    iter_args,
    plane_data,
    tth_tol,
    eta_tol,
    eta_centers,
    npdiv,
    collapse_tth,
    collapse_eta,
    do_interpolation,
    do_fitting,
    fitting_kwargs,
    tth_distortion,
    max_workers,
):
    panel, instr_cfg, images, pbp = iter_args

    if images.ndim == 2:
        images = np.tile(images, (1, 1, 1))
    elif images.ndim != 3:
        raise RuntimeError("images must be 2- or 3-d")

    # make rings
    # !!! adding tth_distortion pass-through; comes in as dict over panels
    tth_distr_cls = None
    if tth_distortion is not None:
        tth_distr_cls = tth_distortion[panel.name]

    pow_angs, pow_xys, tth_ranges = panel.make_powder_rings(
        plane_data,
        merge_hkls=True,
        delta_tth=tth_tol,
        delta_eta=eta_tol,
        eta_list=eta_centers,
        tvec_s=np.asarray(instr_cfg['oscillation_stage']['translation']),
        tth_distortion=tth_distr_cls,
    )

    tth_tols = np.degrees(np.hstack([i[1] - i[0] for i in tth_ranges]))

    # !!! this is only needed if doing fitting
    if isinstance(plane_data, PlaneData):
        tth_idx, tth_ranges = plane_data.getMergedRanges(cullDupl=True)
        tth_ref = plane_data.getTTh()
        tth0 = [np.degrees(tth_ref[i]) for i in tth_idx]
    else:
        tth0 = plane_data

    # =================================================================
    # LOOP OVER RING SETS
    # =================================================================
    pbar_rings = partial(tqdm, total=len(pow_angs), desc="Ringset", position=pbp)

    kwargs = {
        'instr_cfg': instr_cfg,
        'panel': panel,
        'eta_tol': eta_tol,
        'npdiv': npdiv,
        'collapse_tth': collapse_tth,
        'collapse_eta': collapse_eta,
        'images': images,
        'do_interpolation': do_interpolation,
        'do_fitting': do_fitting,
        'fitting_kwargs': fitting_kwargs,
        'tth_distortion': tth_distr_cls,
    }
    func = partial(_extract_ring_line_positions, **kwargs)
    iter_arg = zip(pow_angs, pow_xys, tth_tols, tth0)
    if max_workers == 1:
        # Already in a worker process; a one-process pool only adds overhead
        return list(pbar_rings(map(func, iter_arg)))

    with ProcessPoolExecutor(
        mp_context=constants.mp_context, max_workers=max_workers
    ) as executor:
        return list(pbar_rings(executor.map(func, iter_arg)))


def _extract_ring_line_positions(
    iter_args,
    instr_cfg,
    panel,
    eta_tol,
    npdiv,
    collapse_tth,
    collapse_eta,
    images,
    do_interpolation,
    do_fitting,
    fitting_kwargs,
    tth_distortion,
):
    """
    Extracts data for a single Debye-Scherrer ring <private>.

    Parameters
    ----------
    iter_args : tuple
        (angs [radians],
         xys [mm],
         tth_tol [deg],
         this_tth0 [deg])
    instr_cfg : TYPE
        DESCRIPTION.
    panel : TYPE
        DESCRIPTION.
    eta_tol : TYPE
        DESCRIPTION.
    npdiv : TYPE
        DESCRIPTION.
    collapse_tth : TYPE
        DESCRIPTION.
    collapse_eta : TYPE
        DESCRIPTION.
    images : TYPE
        DESCRIPTION.
    do_interpolation : TYPE
        DESCRIPTION.
    do_fitting : TYPE
        DESCRIPTION.
    fitting_kwargs : TYPE
        DESCRIPTION.
    tth_distortion : TYPE
        DESCRIPTION.

    Yields
    ------
    patch_data : TYPE
        DESCRIPTION.

    """
    # points are already checked to fall on detector
    angs, xys, tth_tol, this_tth0 = iter_args

    # SS 01/31/25 noticed some nans in xys even after clipping
    # going to do another round of masking to get rid of those
    nan_mask = ~np.logical_or(np.isnan(xys), np.isnan(angs))
    nan_mask = np.logical_or.reduce(nan_mask, 1)
    if angs.ndim > 1 and xys.ndim > 1:
        angs = angs[nan_mask, :]
        xys = xys[nan_mask, :]

    n_images = len(images)
    native_area = panel.pixel_area

    # make the tth,eta patches for interpolation
    patches = xrdutil.make_reflection_patches(
        instr_cfg,
        angs,
        panel.angularPixelSize(
            xys, tVec_s=np.asarray(instr_cfg['oscillation_stage']['translation'])
        ),
        tth_tol=tth_tol,
        eta_tol=eta_tol,
        npdiv=npdiv,
        quiet=True,
        distortion=panel.distortion,
    )

    # loop over patches
    # FIXME: fix initialization
    if collapse_tth:
        patch_data = np.zeros((len(angs), n_images))
    else:
        patch_data = []
    for i_p, patch in enumerate(patches):
        # strip relevant objects out of current patch
        vtx_angs, vtx_xys, conn, areas, xys_eval, ijs = patch

        # These areas can be negative if the beam vector is in
        # the opposite direction than it normally is in (positive
        # Z instead of the usual negative Z). Take the absolute
        # value of the areas to ensure they are positive.
        areas = np.abs(areas)

        # need to reshape eval pts for interpolation
        xy_eval = np.vstack([xys_eval[0].flatten(), xys_eval[1].flatten()]).T

        if do_interpolation:
            # Skip incomplete patches before fitting and reuse the weights
            # across frames. A buffered neighbor invalidates the whole sample.
            indices, interp = panel._bilinear_samples(xy_eval)
            if len(indices) != len(xy_eval):
                continue
        elif not panel.clip_to_panel(xy_eval)[1].all():
            continue

        if collapse_tth:
            ang_data = (vtx_angs[0][0, [0, -1]], vtx_angs[1][[0, -1], 0])
        elif collapse_eta:
            # !!! yield the tth bin centers
            tth_centers = np.average(
                np.vstack([vtx_angs[0][0, :-1], vtx_angs[0][0, 1:]]), axis=0
            )
            ang_data = (tth_centers, angs[i_p][-1])
            if do_fitting:
                fit_data = []
        else:
            ang_data = vtx_angs

        prows, pcols = areas.shape
        area_fac = areas / float(native_area)

        # interpolate
        if not collapse_tth:
            ims_data = []
        for j_p in np.arange(len(images)):
            # catch interpolation type
            image = images[j_p]
            if do_interpolation:
                p_img = _interpolate_bilinear(image, **interp).reshape(prows, pcols)
                p_img *= area_fac
            else:
                p_img = image[ijs[0], ijs[1]] * area_fac

            # catch flat spectrum data, which will cause
            # fitting to fail.
            # ???: best here, or make fitting handle it?
            mxval = np.max(p_img)
            mnval = np.min(p_img)
            if mxval == 0 or (1.0 - mnval / mxval) < 0.01:
                continue

            # catch collapsing options
            if collapse_tth:
                patch_data[i_p, j_p] = np.average(p_img)
                # ims_data.append(np.sum(p_img))
            else:
                if collapse_eta:
                    lineout = np.average(p_img, axis=0)
                    ims_data.append(lineout)
                    if do_fitting:
                        if tth_distortion is not None:
                            # must correct tth0
                            tmp = tth_distortion.apply(
                                panel.angles_to_cart(
                                    np.vstack(
                                        [
                                            np.radians(this_tth0),
                                            np.tile(ang_data[-1], len(this_tth0)),
                                        ]
                                    ).T
                                ),
                                return_nominal=True,
                            )
                            pk_centers = np.degrees(tmp[:, 0])
                        else:
                            pk_centers = this_tth0
                        kwargs = {
                            'tth_centers': np.degrees(tth_centers),
                            'lineout': lineout,
                            'tth_pred': pk_centers,
                            **fitting_kwargs,
                        }
                        result = fit_ring(**kwargs)
                        fit_data.append(result)
                else:
                    ims_data.append(p_img)
        if not collapse_tth:
            output = [ang_data, ims_data]
            if do_fitting:
                output.append(fit_data)
            patch_data.append(output)

    return patch_data


DETECTOR_TYPES = {
    'planar': PlanarDetector,
    'cylindrical': CylindricalDetector,
}


class BufferShapeMismatchError(RuntimeError):
    # This is raised when the buffer shape does not match the detector shape
    pass


@contextmanager
def switch_xray_source(instr: HEDMInstrument, xray_source: Optional[str]):
    if xray_source is None:
        # If the x-ray source is None, leave it as the current active one
        yield
        return

    prev_beam_name = instr.active_beam_name
    instr.active_beam_name = xray_source
    try:
        yield
    finally:
        instr.active_beam_name = prev_beam_name
