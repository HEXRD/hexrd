from __future__ import annotations

import copy
import logging
import os
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, overload

import numba
import numpy as np
from numpy.typing import NDArray

from hexrd.core import constants as ct
from hexrd.core import matrixutil as mutil
from hexrd.core.distortion import Registry
from hexrd.core.distortion.distortionabc import DistortionABC
from hexrd.core.instrument.constants import (
    COATING_DEFAULT,
    FILTER_DEFAULTS,
    PHOSPHOR_DEFAULT,
)
from hexrd.core.instrument.physics_package import AbstractPhysicsPackage

from .beam_energy import omegas_to_frames, validate_beam_energy_series

if TYPE_CHECKING:
    from hexrd.core.imageseries.omega import OmegaImageSeries
    from hexrd.hed.xrdutil.phutil import (
        LayerDistortion,
        PinholeDistortion,
    )
# TODO: Resolve extra-core-dependency
from hexrd.core.gridutil import cellIndices
from hexrd.core.instrument import detector_coatings
from hexrd.core.material import crystallography
from hexrd.core.material.crystallography import PlaneData
from hexrd.core.material.utils import (
    calculate_incoherent_scattering,
    calculate_linear_absorption_length,
)
from hexrd.core.rotations import mapAngle
from hexrd.core.transforms.xfcapi import (
    angles_to_dvec,
    make_rmat_of_expmap,
    oscill_angles_of_hkls,
)
from hexrd.core.utils.decorators import memoize
from hexrd.core.utils import panel_buffer as buffer_utils
from hexrd.hed.xrdutil import _project_on_detector_plane
from hexrd.hedm import xrdutil

logger = logging.getLogger(__name__)
distortion_registry = Registry()

max_workers_DFLT = max(1, (os.cpu_count() or 1) - 1)

beam_energy_DFLT = 65.351

# Memoize these, so each detector can avoid re-computing if nothing
# has changed.
_lorentz_factor = memoize(crystallography.lorentz_factor)
_polarization_factor = memoize(crystallography.polarization_factor)


class Detector:
    """
    Base class for 2D detectors with functions and properties
    common to planar and cylindrical detectors. This class
    will be inherited by both those classes.
    """

    __pixelPitchUnit = 'mm'

    # Abstract methods that must be redefined in derived classes
    @property
    @abstractmethod
    def detector_type(self):
        raise NotImplementedError

    @abstractmethod
    def cart_to_angles(
        self,
        xy_data,
        rmat_s=None,
        tvec_s=None,
        tvec_c=None,
        apply_distortion=False,
    ):
        """
        Transform cartesian coordinates to angular.

        Parameters
        ----------
        xy_data : TYPE
            The (n, 2) array of n (x, y) coordinates to be transformed in
            either the raw or ideal cartesian plane (see `apply_distortion`
            kwarg below).
        rmat_s : array_like, optional
            The (3, 3) COB matrix for the sample frame. The default is None.
        tvec_s : array_like, optional
            The (3, ) translation vector for the sample frame.
            The default is None.
        tvec_c : array_like, optional
            The (3, ) translation vector for the crystal frame.
            The default is None.
        apply_distortion : bool, optional
            If True, apply distortion to the inpout cartesian coordinates.
            The default is False.

        Returns
        -------
        tth_eta : TYPE
            DESCRIPTION.
        g_vec : TYPE
            DESCRIPTION.

        """
        raise NotImplementedError

    @abstractmethod
    def angles_to_cart(
        self,
        tth_eta,
        rmat_s=None,
        tvec_s=None,
        rmat_c=None,
        tvec_c=None,
        apply_distortion=False,
    ):
        """
        Transform angular coordinates to cartesian.

        Parameters
        ----------
        tth_eta : array_like
            The (n, 2) array of n (tth, eta) coordinates to be transformed.
        rmat_s : array_like, optional
            The (3, 3) COB matrix for the sample frame. The default is None.
        tvec_s : array_like, optional
            The (3, ) translation vector for the sample frame.
            The default is None.
        rmat_c : array_like, optional
            (3, 3) COB matrix for the crystal frame.
            The default is None.
        tvec_c : array_like, optional
            The (3, ) translation vector for the crystal frame.
            The default is None.
        apply_distortion : bool, optional
            If True, apply distortion to take cartesian coordinates to the
            "warped" configuration. The default is False.

        Returns
        -------
        xy_det : array_like
            The (n, 2) array on the n input coordinates in the .

        """
        raise NotImplementedError

    @abstractmethod
    def cart_to_dvecs(self, xy_data):
        """Convert cartesian coordinates to dvectors"""
        raise NotImplementedError

    @abstractmethod
    def pixel_angles(
        self,
        origin: NDArray[np.float64] = ct.zeros_3,
        bvec: NDArray[np.float64] | None = None,
    ):
        raise NotImplementedError

    @abstractmethod
    def pixel_tth_gradient(self, origin=ct.zeros_3):
        raise NotImplementedError

    @abstractmethod
    def pixel_eta_gradient(self, origin=ct.zeros_3):
        raise NotImplementedError

    @abstractmethod
    def calc_filter_coating_transmission(self, energy):
        raise NotImplementedError

    @property
    @abstractmethod
    def beam_position(self):
        """
        returns the coordinates of the beam in the cartesian detector
        frame {Xd, Yd, Zd}.  NaNs if no intersection.
        """
        raise NotImplementedError

    @property
    def extra_config_kwargs(self):
        return {}

    # End of abstract methods

    def __init__(
        self,
        rows=2048,
        cols=2048,
        pixel_size=(0.2, 0.2),
        tvec=np.r_[0.0, 0.0, -1000.0],
        tilt=ct.zeros_3,
        name='default',
        bvec=ct.beam_vec,
        xrs_dist=None,
        evec=ct.eta_vec,
        saturation_level=None,
        panel_buffer=None,
        tth_distortion=None,
        roi=None,
        group=None,
        distortion=None,
        max_workers=max_workers_DFLT,
        detector_filter: detector_coatings.Filter | None = None,
        detector_coating: detector_coatings.Coating | None = None,
        phosphor: detector_coatings.Phosphor | None = None,
    ):
        """
        Instantiate a PlanarDetector object.

        Parameters
        ----------
        rows : TYPE, optional
            DESCRIPTION. The default is 2048.
        cols : TYPE, optional
            DESCRIPTION. The default is 2048.
        pixel_size : TYPE, optional
            DESCRIPTION. The default is (0.2, 0.2).
        tvec : TYPE, optional
            DESCRIPTION. The default is np.r_[0., 0., -1000.].
        tilt : TYPE, optional
            DESCRIPTION. The default is ct.zeros_3.
        name : TYPE, optional
            DESCRIPTION. The default is 'default'.
        bvec : TYPE, optional
            DESCRIPTION. The default is ct.beam_vec.
        evec : TYPE, optional
            DESCRIPTION. The default is ct.eta_vec.
        saturation_level : TYPE, optional
            DESCRIPTION. The default is None.
        panel_buffer : TYPE, optional
            If a scalar or len(2) array_like, the interpretation is a border
            in mm. If an array with shape (nrows, ncols), interpretation is a
            boolean with True marking valid pixels. If a string, it must
            much one of the known panel buffer names. The default is None.
        roi : TYPE, optional
            DESCRIPTION. The default is None.
        group : TYPE, optional
            DESCRIPTION. The default is None.
        distortion : TYPE, optional
            DESCRIPTION. The default is None.
        detector_filter : detector_coatings.Filter, optional
            filter specifications including material type,
            density and thickness. Used for absorption correction
            calculations.
        detector_coating : detector_coatings.Coating, optional
            coating specifications including material type,
            density and thickness. Used for absorption correction
            calculations.
        phosphor : detector_coatings.Phosphor, optional
            phosphor specifications including material type,
            density and thickness. Used for absorption correction
            calculations.

        Returns
        -------
        None.

        """
        self._name = name

        self._rows = rows
        self._cols = cols

        self._pixel_size_row = pixel_size[0]
        self._pixel_size_col = pixel_size[1]

        self._saturation_level = saturation_level

        self._panel_buffer = panel_buffer

        self._tth_distortion = tth_distortion

        if roi is None:
            self._roi = roi
        else:
            assert len(roi) == 2, "roi is set via (start_row, start_col)"
            self._roi = (
                (roi[0], roi[0] + self._rows),
                (roi[1], roi[1] + self._cols),
            )

        self._tvec = np.array(tvec, dtype=float).flatten()
        self._tilt = np.array(tilt, dtype=float).flatten()

        self._bvec = np.array(bvec, dtype=float).flatten()
        self._xrs_dist = xrs_dist

        self._evec = np.array(evec, dtype=float).flatten()

        self.distortion = distortion

        self.max_workers = max_workers

        self.group = group

        if detector_filter is None:
            detector_filter = detector_coatings.Filter(**FILTER_DEFAULTS.TARDIS)
        self.filter = detector_filter

        if detector_coating is None:
            detector_coating = detector_coatings.Coating(**COATING_DEFAULT)
        self.coating = detector_coating

        if phosphor is None:
            phosphor = detector_coatings.Phosphor(**PHOSPHOR_DEFAULT)
        self.phosphor = phosphor

    # detector ID
    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, s):
        assert isinstance(s, str), "requires string input"
        self._name = s

    @property
    def lmfit_name(self):
        # lmfit requires underscores instead of dashes
        return self.name.replace('-', '_')

    # properties for physical size of rectangular detector
    @property
    def rows(self):
        return self._rows

    @rows.setter
    def rows(self, x):
        assert isinstance(x, int)
        self._rows = x

    @property
    def cols(self):
        return self._cols

    @cols.setter
    def cols(self, x):
        assert isinstance(x, int)
        self._cols = x

    @property
    def pixel_size_row(self):
        return self._pixel_size_row

    @pixel_size_row.setter
    def pixel_size_row(self, x):
        self._pixel_size_row = float(x)

    @property
    def pixel_size_col(self):
        return self._pixel_size_col

    @pixel_size_col.setter
    def pixel_size_col(self, x):
        self._pixel_size_col = float(x)

    @property
    def pixel_area(self):
        return self.pixel_size_row * self.pixel_size_col

    @property
    def saturation_level(self):
        return self._saturation_level

    @saturation_level.setter
    def saturation_level(self, x):
        if x is not None:
            assert np.isreal(x)
        self._saturation_level = x

    @property
    def panel_buffer(self):
        return self._panel_buffer

    @panel_buffer.setter
    def panel_buffer(self, x):
        """if not None, a buffer in mm (x, y)"""
        if x is not None:
            assert isinstance(x, str) or len(x) == 2 or x.ndim == 2
        self._panel_buffer = x

    @property
    def tth_distortion(self):
        return self._tth_distortion

    @tth_distortion.setter
    def tth_distortion(self, x):
        """if not None, a buffer in mm (x, y)"""
        if x is not None:
            if x.ndim != 2 or x.shape != self.shape:
                raise ValueError(
                    'tth_distortion must have shape equal to detector shape'
                )
        self._tth_distortion = x

    @property
    def roi(self):
        return self._roi

    @roi.setter
    def roi(self, vertex_array):
        """
        !!! vertex array must be (r0, c0)
        """
        if vertex_array is not None:
            if len(vertex_array) != 2:
                raise ValueError('roi must be a 2-element array-like')
            self._roi = (
                (vertex_array[0], vertex_array[0] + self.rows),
                (vertex_array[1], vertex_array[1] + self.cols),
            )
        else:
            self._roi = None

    @property
    def row_dim(self):
        return self.rows * self.pixel_size_row

    @property
    def col_dim(self):
        return self.cols * self.pixel_size_col

    @property
    def row_pixel_vec(self):
        return self.pixel_size_row * (0.5 * (self.rows - 1) - np.arange(self.rows))

    @property
    def row_edge_vec(self):
        return _row_edge_vec(self.rows, self.pixel_size_row)

    @property
    def col_pixel_vec(self):
        return self.pixel_size_col * (np.arange(self.cols) - 0.5 * (self.cols - 1))

    @property
    def col_edge_vec(self):
        return _col_edge_vec(self.cols, self.pixel_size_col)

    @property
    def corner_ul(self):
        return np.r_[-0.5 * self.col_dim, 0.5 * self.row_dim]

    @property
    def corner_ll(self):
        return np.r_[-0.5 * self.col_dim, -0.5 * self.row_dim]

    @property
    def corner_lr(self):
        return np.r_[0.5 * self.col_dim, -0.5 * self.row_dim]

    @property
    def corner_ur(self):
        return np.r_[0.5 * self.col_dim, 0.5 * self.row_dim]

    @property
    def shape(self):
        return (self.rows, self.cols)

    @property
    def tvec(self):
        return self._tvec

    @tvec.setter
    def tvec(self, x):
        x = np.array(x, dtype=float).flatten()
        if len(x) != 3:
            raise ValueError('tvec must be a 3-element array-like')
        self._tvec = x

    @property
    def tilt(self):
        return self._tilt

    @tilt.setter
    def tilt(self, x):
        if len(x) != 3:
            raise ValueError('tilt must be a 3-element array-like')
        self._tilt = np.array(x, dtype=float).squeeze()

    @property
    def bvec(self):
        return self._bvec

    @bvec.setter
    def bvec(self, x):
        x = np.array(x, dtype=float).flatten()
        if len(x) != 3 or sum(x * x) < 1 - ct.sqrt_epsf:
            raise ValueError('bvec must be a 3-element array-like with unit magnitude')
        self._bvec = x

    @property
    def xrs_dist(self):
        return self._xrs_dist

    @xrs_dist.setter
    def xrs_dist(self, x):
        if x is not None:
            if not isinstance(x, (float, int)):
                raise ValueError('xrs_dist must be a scalar value')
        self._xrs_dist = x

    @property
    def evec(self):
        return self._evec

    @evec.setter
    def evec(self, x):
        x = np.array(x, dtype=float).flatten()
        if len(x) != 3 or sum(x * x) < 1 - ct.sqrt_epsf:
            raise ValueError('evec must be a 3-element array-like with unit magnitude')
        self._evec = x

    @property
    def distortion(self):
        return self._distortion

    @distortion.setter
    def distortion(self, x: DistortionABC | None) -> None:
        if x is not None:
            registry = distortion_registry.distortion_registry
            check_arg = np.zeros(len(registry), dtype=bool)
            for i, dcls in enumerate(registry.values()):
                check_arg[i] = isinstance(x, dcls)

            if not np.any(check_arg):
                raise TypeError('Input distortion is not in registry')

        if x is not None and hasattr(x, 'bind'):
            x.bind(self)
        self._distortion = x

    def diffraction_origins(
        self, rmat_s: np.ndarray, tvec_s: np.ndarray, tvec_c: np.ndarray
    ) -> np.ndarray:
        """Return one or more diffraction origins in the lab frame."""
        rmat_s = np.asarray(rmat_s, dtype=float)
        tvec_s = np.asarray(tvec_s, dtype=float).reshape(3)
        tvec_c = np.asarray(tvec_c, dtype=float).reshape(3)
        if rmat_s.ndim == 2:
            return tvec_s + rmat_s @ tvec_c
        return tvec_s + np.einsum('nij,j->ni', rmat_s, tvec_c)

    def apply_distortion(
        self,
        xy: np.ndarray,
        *,
        inverse: bool = False,
        origin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply a distortion, supplying detector-local origins when needed."""
        if self.distortion is None:
            return xy
        method = self.distortion.apply_inverse if inverse else self.distortion.apply
        if not self.distortion.requires_origin:
            return method(xy)
        if origin is None:
            raise ValueError(f'{self.distortion.maptype} requires a diffraction origin')
        origin = np.asarray(origin, dtype=float)
        origin_local = (origin - self.tvec) @ self.rmat
        return method(xy, origin=origin_local)

    @property
    def rmat(self):
        return make_rmat_of_expmap(self.tilt)

    @property
    def normal(self):
        return self.rmat[:, 2]

    @property
    @abstractmethod
    def pixel_normal(self) -> NDArray[np.float64]:
        """Unit normal vector per pixel"""
        raise NotImplementedError

    # ...memoize???
    @property
    def pixel_coords(self):
        pix_i, pix_j = np.meshgrid(
            self.row_pixel_vec, self.col_pixel_vec, indexing='ij'
        )
        return pix_i, pix_j

    @property
    def pixel_solid_angles(self) -> NDArray[np.float64]:
        y, x = self.pixel_coords
        xy = np.vstack((x.flatten(), y.flatten())).T
        dvecs = self.cart_to_dvecs(xy)
        mod_r = np.linalg.norm(dvecs, axis=1)
        return (
            (self.pixel_area / mod_r**3)
            * np.abs(
                np.sum(
                    self.pixel_normal * dvecs,
                    axis=1,
                )
            )
        ).reshape(self.shape)

    # =========================================================================
    # METHODS
    # =========================================================================

    def pixel_Q(
        self, energy: float, origin: NDArray[np.float64] = ct.zeros_3
    ) -> NDArray[np.float64]:
        '''get the equivalent momentum transfer
        for the angles.

        Parameters
        ----------
        energy: float
            incident photon energy in keV
        origin: NDArray[np.float64] = ct.zeros_3
            origin of diffraction volume

        Returns
        -------
        NDArray[np.float64]
            pixel wise Q in A^-1

        '''
        lam = ct.keVToAngstrom(energy)
        tth, _ = self.pixel_angles(origin=origin)
        return 4.0 * np.pi * np.sin(tth * 0.5) / lam

    def pixel_compton_energy_loss(
        self,
        energy: np.float64,
        origin: NDArray[np.float64] = ct.zeros_3,
    ) -> NDArray[np.float64]:
        '''inelastic compton scattering leads
        to energy loss of the incident photons.
        compute the final energy of the photons
        for each pixel.

        Parameters
        ----------
        energy: float
            incident photon energy in keV
        origin: NDArray[np.float64]
            origin of diffraction volume

        Returns
        -------
        NDArray[np.float64]
            pixel wise energy of inelastically
            scatterd photons in keV
        '''
        energy = np.asarray(energy)
        tth, _ = self.pixel_angles(origin=origin)
        ang_fact = 1 - np.cos(tth)
        beta = energy / ct.cRestmasskeV
        return energy / (1 + beta * ang_fact)

    def pixel_compton_attenuation_length(
        self,
        energy: np.floating,
        density: np.floating,
        formula: str,
        origin: NDArray[np.float64] = ct.zeros_3,
    ) -> NDArray[np.float64]:
        '''each pixel intercepts inelastically
        scattered photons of different energy.
        the attenuation length and the transmission
        for these photons are different. this function
        calculate attenuatin length for each pixel
        on the detector.

        Parameters
        ----------
        energy: float
            incident photon energy in keV
        density: float
            density of material in g/cc
        formula: str
            formula of the material scattering
        origin: NDArray[np.float64]
            origin of diffraction volume

        Returns
        -------
        NDArray[np.float64]
            pixel wise attentuation length of compton
            scattered photons
        '''
        pixel_energy = self.pixel_compton_energy_loss(energy)

        pixel_attenuation_length = calculate_linear_absorption_length(
            density,
            formula,
            pixel_energy.flatten(),
        )
        return pixel_attenuation_length.reshape(self.shape)

    def compute_compton_scattering_intensity(
        self,
        energy: np.float64,
        rMat_s: NDArray[np.float64],
        physics_package: AbstractPhysicsPackage,
        origin: NDArray[np.float64] = ct.zeros_3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        '''compute the theoretical compton scattering
        signal on the detector. this value is corrected
        for the transmission of compton scattered photons
        and normlaized before getting subtracting from the
        raw intensity

        Parameters
        -----------
        energy: float
            energy of incident photon
        rMat_s: NDArray[np.float64]
            rotation matrix of sample orientation
        physics_package: AbstractPhysicsPackage
            physics package information
        Returns
        -------
        compton_intensity: NDArray[np.float64]
            transmission corrected compton scattering
            intensity
        '''

        q = self.pixel_Q(energy)
        inc_s = calculate_incoherent_scattering(
            physics_package.sample_material, q.flatten()
        ).reshape(self.shape)

        inc_w = calculate_incoherent_scattering(
            physics_package.window_material, q.flatten()
        ).reshape(self.shape)

        t_s = self.calc_compton_physics_package_transmission(
            energy, rMat_s, physics_package
        )

        t_w = self.calc_compton_window_transmission(energy, rMat_s, physics_package)

        return inc_s * t_s + inc_w * t_w, t_s, t_w

    def polarization_factor(
        self,
        f_hor: float,
        f_vert: float,
        unpolarized: bool = False,
        origin: np.ndarray = ct.zeros_3,
    ) -> np.ndarray:
        """
        Calculated the polarization factor for every pixel.

        Parameters
        ----------
        f_hor : float
             the fraction of horizontal polarization. for XFELs
             this is close to 1.
        f_vert : TYPE
            the fraction of vertical polarization, which is ~0 for XFELs.

        origin : np.ndarray
            Diffraction origin in lab-frame millimetres.

        Raises
        ------
        RuntimeError
            DESCRIPTION.

        Returns
        -------
        TYPE
            DESCRIPTION.

        """
        s = f_hor + f_vert
        if np.abs(s - 1) > ct.sqrt_epsf:
            msg = (
                "sum of fraction of "
                "horizontal and vertical polarizations "
                "must be equal to 1."
            )
            raise RuntimeError(msg)

        if f_hor < 0 or f_vert < 0:
            msg = (
                "fraction of polarization in horizontal "
                "or vertical directions can't be negative."
            )
            raise RuntimeError(msg)

        tth, eta = self.pixel_angles(origin=origin)
        kwargs = {
            'tth': tth,
            'eta': eta,
            'f_hor': f_hor,
            'f_vert': f_vert,
            'unpolarized': unpolarized,
        }

        return _polarization_factor(**kwargs)

    def lorentz_factor(self, origin: np.ndarray = ct.zeros_3) -> np.ndarray:
        """
        calculate the lorentz factor for every pixel

        Parameters
        ----------
        origin : np.ndarray
            Diffraction origin in lab-frame millimetres.

        Raises
        ------
        None

        Returns
        -------
        numpy.ndarray
            returns an array the same size as the detector panel
            with each element containg the lorentz factor of the
            corresponding pixel
        """
        tth, eta = self.pixel_angles(origin=origin)
        return _lorentz_factor(tth)

    def config_dict(
        self,
        chi=0,
        tvec=ct.zeros_3,
        beam_energy=beam_energy_DFLT,
        beam_vector=ct.beam_vec,
        sat_level=None,
        panel_buffer=None,
        style='yaml',
    ):
        """
        Return a dictionary of detector parameters.

        Optional instrument level parameters.  This is a convenience function
        to work with the APIs in several functions in xrdutil.

        Parameters
        ----------
        chi : float, optional
            DESCRIPTION. The default is 0.
        tvec : array_like (3,), optional
            DESCRIPTION. The default is ct.zeros_3.
        beam_energy : float, optional
            DESCRIPTION. The default is beam_energy_DFLT.
        beam_vector : aray_like (3,), optional
            DESCRIPTION. The default is ct.beam_vec.
        sat_level : scalar, optional
            DESCRIPTION. The default is None.
        panel_buffer : scalar, array_like (2,), or str, optional
            DESCRIPTION. The default is None.

        Returns
        -------
        config_dict : dict
            DESCRIPTION.

        """
        assert style.lower() in ['yaml', 'hdf5'], (
            "style must be either 'yaml', or 'hdf5'; you gave '%s'" % style
        )

        config_dict = {}

        # =====================================================================
        # DETECTOR PARAMETERS
        # =====================================================================
        # transform and pixels
        #
        # assign local vars; listify if necessary
        tilt = self.tilt
        translation = self.tvec
        roi = (
            None
            if self.roi is None
            else np.array([self.roi[0][0], self.roi[1][0]]).flatten()
        )
        if style.lower() == 'yaml':
            tilt = tilt.tolist()
            translation = translation.tolist()
            tvec = tvec.tolist()
            roi = None if roi is None else roi.tolist()

        det_dict = dict(
            detector_type=self.detector_type,
            transform=dict(
                tilt=tilt,
                translation=translation,
            ),
            pixels=dict(
                rows=int(self.rows),
                columns=int(self.cols),
                size=[float(self.pixel_size_row), float(self.pixel_size_col)],
            ),
        )

        if roi is not None:
            # Only add roi if it is not None
            det_dict['pixels']['roi'] = roi

        if self.group is not None:
            # Only add group if it is not None
            det_dict['group'] = self.group

        # distortion
        if self.distortion is not None:
            dparams = self.distortion.config_parameters()
            if style.lower() == 'yaml':
                if hasattr(dparams, 'tolist'):
                    dparams = dparams.tolist()
            dist_d = dict(function_name=self.distortion.maptype, parameters=dparams)
            det_dict['distortion'] = dist_d

        # saturation level
        if sat_level is None:
            sat_level = self.saturation_level
        det_dict['saturation_level'] = float(sat_level)

        # panel buffer
        if panel_buffer is None:
            # could be none, a 2-element list, a 2-d array (rows, cols),
            # or a str of a known panel buffer name
            panel_buffer = copy.deepcopy(self.panel_buffer)
        # !!! now we have to do some style-dependent munging of panel_buffer
        if isinstance(panel_buffer, np.ndarray):
            if panel_buffer.ndim == 1:
                if len(panel_buffer) != 2:
                    raise ValueError(
                        'panel_buffer must be a 2-element array-like or a 2-d array'
                    )
                # if here is a 2-element array
                if style.lower() == 'yaml':
                    panel_buffer = panel_buffer.tolist()
            elif panel_buffer.ndim == 2:
                if style.lower() == 'yaml':
                    # !!! can't practically write array-like buffers to YAML
                    #     so forced to clobber
                    logger.debug("clobbering panel buffer array in yaml-ready output")
                    panel_buffer = [0.0, 0.0]
            else:
                raise ValueError(
                    'panel_buffer must be a 2-element array-like or a 2-d array'
                )
        elif panel_buffer is None or isinstance(panel_buffer, str):
            pass
        det_dict['buffer'] = panel_buffer

        det_dict.update(self.extra_config_kwargs)

        # =====================================================================
        # SAMPLE STAGE PARAMETERS
        # =====================================================================
        stage_dict = dict(chi=chi, translation=tvec)

        # =====================================================================
        # BEAM PARAMETERS
        # =====================================================================
        # !!! make_reflection_patches is still using the vector
        # azim, pola = calc_angles_from_beam_vec(beam_vector)
        # beam_dict = dict(
        #     energy=beam_energy,
        #     vector=dict(
        #         azimuth=azim,
        #         polar_angle=pola
        #     )
        # )
        beam_dict = dict(energy=beam_energy, vector=beam_vector)

        config_dict['detector'] = det_dict
        config_dict['oscillation_stage'] = stage_dict
        config_dict['beam'] = beam_dict

        return config_dict

    def cartToPixel(
        self,
        xy_det: np.ndarray,
        pixels: bool = False,
        apply_distortion: bool = False,
        origin: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Coverts cartesian coordinates to pixel coordinates

        Parameters
        ----------
        xy_det : array_like
            The (n, 2) vstacked array of (x, y) pairs in the reference
            cartesian frame (possibly subject to distortion).
        pixels : bool, optional
            If True, return discrete pixel indices; otherwise fractional pixel
            coordinates are returned. The default is False.
        apply_distortion : bool, optional
            If True, apply self.distortion to the input (if applicable).
            The default is False.

        Returns
        -------
        ij_det : array_like
            The (n, 2) array of vstacked (i, j) coordinates in the pixel
            reference frame where i is the (slow) row dimension and j is the
            (fast) column dimension.

        """
        xy_det = np.atleast_2d(xy_det)
        if apply_distortion and self.distortion is not None:
            xy_det = self.apply_distortion(xy_det, origin=origin)

        npts = len(xy_det)

        tmp_ji = xy_det - np.tile(self.corner_ul, (npts, 1))
        i_pix = -tmp_ji[:, 1] / self.pixel_size_row - 0.5
        j_pix = tmp_ji[:, 0] / self.pixel_size_col - 0.5

        ij_det = np.vstack([i_pix, j_pix]).T
        if pixels:
            # Hide any runtime warnings in this conversion. Their output values
            # will certainly be off the detector, which is fine.
            with np.errstate(invalid='ignore'):
                ij_det = np.array(np.round(ij_det), dtype=int)

        return ij_det

    def pixelToCart(self, ij_det):
        """
        Convert vstacked array or list of [i,j] pixel indices
        (or UL corner-based points) and convert to (x,y) in the
        cartesian frame {Xd, Yd, Zd}
        """
        ij_det = np.atleast_2d(ij_det)

        x = (ij_det[:, 1] + 0.5) * self.pixel_size_col + self.corner_ll[0]
        y = (self.rows - ij_det[:, 0] - 0.5) * self.pixel_size_row + self.corner_ll[1]
        return np.vstack([x, y]).T

    def angularPixelSize(self, xy, rMat_s=None, tVec_s=None, tVec_c=None):
        """
        Notes
        -----
        !!! assumes xy are in raw (distorted) frame, if applicable
        """
        # munge kwargs
        if rMat_s is None:
            rMat_s = ct.identity_3x3
        if tVec_s is None:
            tVec_s = ct.zeros_3x1
        if tVec_c is None:
            tVec_c = ct.zeros_3x1

        # FIXME: perhaps not necessary, but safe...
        xy = np.atleast_2d(xy)

        '''
        # ---------------------------------------------------------------------
        # TODO: needs testing and memoized gradient arrays!
        # ---------------------------------------------------------------------
        # need origin arg
        origin = np.dot(rMat_s, tVec_c).flatten() + tVec_s.flatten()

        # get pixel indices
        i_crds = cellIndices(self.row_edge_vec, xy[:, 1])
        j_crds = cellIndices(self.col_edge_vec, xy[:, 0])

        ptth_grad = self.pixel_tth_gradient(origin=origin)[i_crds, j_crds]
        peta_grad = self.pixel_eta_gradient(origin=origin)[i_crds, j_crds]

        return np.vstack([ptth_grad, peta_grad]).T
        '''
        # call xrdutil function
        ang_ps = xrdutil.angularPixelSize(
            xy,
            (self.pixel_size_row, self.pixel_size_col),
            self.rmat,
            rMat_s,
            self.tvec,
            tVec_s,
            tVec_c,
            distortion=self.distortion,
            beamVec=self.bvec,
            etaVec=self.evec,
        )
        return ang_ps

    def clip_to_panel(
        self, xy: np.ndarray, buffer_edges: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Clip raw coordinates, optionally applying user and resource buffers."""
        xy = np.atleast_2d(xy)
        xlim, ylim = 0.5 * self.col_dim, 0.5 * self.row_dim
        buffer = self.panel_buffer
        valid = self.distortion.valid_pixels if self.distortion is not None else None
        if buffer_edges and isinstance(buffer, str):
            buffer = buffer_utils.panel_buffer_from_str(buffer, self)
        if buffer_edges and buffer is not None:
            buffer = np.asarray(buffer)
        if buffer_edges and (
            valid is not None or (buffer is not None and buffer.ndim == 2)
        ):
            # Sample each mask at the requested pixels. Building the combined
            # full-frame mask per ring is costly and buffers can change in place.
            finite = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
            all_finite = finite.all()
            points = xy if all_finite else xy[finite]
            i, j = self.cartToPixel(points, pixels=True).T
            nr, nc = self.shape
            if buffer is not None and buffer.ndim == 1:
                bi = max(0, round(buffer[1] / self.pixel_size_row))
                bj = max(0, round(buffer[0] / self.pixel_size_col))
            else:
                bi = bj = 0
            inside = (i >= bi) & (i < nr - bi) & (j >= bj) & (j < nc - bj)
            if valid is not None:
                inside[inside] &= valid[i[inside], j[inside]]
            if buffer is not None and buffer.ndim == 2:
                inside[inside] &= buffer[i[inside], j[inside]].astype(bool)
            if all_finite:
                on_panel = inside
            else:
                on_panel = np.zeros(len(xy), dtype=bool)
                on_panel[finite] = inside
        else:
            if buffer_edges and buffer is not None:
                xlim -= buffer[0]
                ylim -= buffer[1]
            on_panel = (np.abs(xy[:, 0]) <= xlim) & (np.abs(xy[:, 1]) <= ylim)
        return xy[on_panel], on_panel

    def interpolate_nearest(self, xy, img, pad_with_nans=True):
        """
        TODO: revisit normalization in here?

        """
        is_2d = img.ndim == 2
        right_shape = img.shape[0] == self.rows and img.shape[1] == self.cols
        assert is_2d and right_shape, "input image must be 2-d with shape (%d, %d)" % (
            self.rows,
            self.cols,
        )

        # initialize output with nans
        if pad_with_nans:
            int_xy = np.nan * np.ones(len(xy))
        else:
            int_xy = np.zeros(len(xy))

        # clip away points too close to or off the edges of the detector
        xy_clip, on_panel = self.clip_to_panel(xy, buffer_edges=True)

        # get pixel indices of clipped points
        i_src = cellIndices(self.row_pixel_vec, xy_clip[:, 1])
        j_src = cellIndices(self.col_pixel_vec, xy_clip[:, 0])

        # next interpolate across cols
        int_vals = img[i_src, j_src]
        int_xy[on_panel] = int_vals
        return int_xy

    def interpolate_bilinear(
        self,
        xy: NDArray[np.float64],
        img: NDArray[np.float64],
        pad_with_nans: bool = True,
    ):
        """
        Interpolate an image array at the specified cartesian points.

        Samples touching a masked source pixel use the off-panel fill value.
        Border widths in mm are applied to the sample location.

        Parameters
        ----------
        xy : array_like, (n, 2)
            Array of cartesian coordinates in the image plane at which
            to evaluate intensity.
        img : array_like
            2-dimensional image array. The shape must match (rows, cols).
        pad_with_nans : bool, optional
            Toggle for assigning NaN to points that fall off the detector.
            The default is True.

        Returns
        -------
        int_xy : array_like, (n,)
            The array of interpolated intensities at each of the n input
            coordinates.

        Notes
        -----
        TODO: revisit normalization in here?
        """
        fill_value = np.nan if pad_with_nans else 0
        int_xy = np.full(len(xy), fill_value, dtype=float)

        indices, interp = self._bilinear_samples(xy)
        int_xy[indices] = _interpolate_bilinear(img, **interp)
        return int_xy

    def _bilinear_samples(
        self, xy: np.ndarray, *, mask_border_pixels: bool = False
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Keep only samples whose four source pixels are all usable."""
        clipped, on_panel = self.clip_to_panel(xy)
        indices = np.flatnonzero(on_panel)
        interp = self._generate_bilinear_interp_dict(clipped)
        buffer = self.panel_buffer
        if isinstance(buffer, str):
            buffer = buffer_utils.panel_buffer_from_str(buffer, self)
        elif buffer is not None:
            buffer = np.asarray(buffer)
            # Direct sampling uses continuous borders. PolarView and cake
            # use those same borders as an additional discrete pixel mask.
            if buffer.ndim == 1 and not mask_border_pixels:
                buffer = None
        valid = self.distortion.valid_pixels if self.distortion is not None else None
        if buffer is None and valid is None:
            return indices, interp

        i0, i1 = interp['i_floor_img'], interp['i_ceil_img']
        j0, j1 = interp['j_floor_img'], interp['j_ceil_img']
        keep = np.ones(len(indices), dtype=bool)
        if buffer is not None and buffer.ndim == 1:
            # Check borders without allocating a full image for a small patch.
            bi = round(buffer[1] / self.pixel_size_row)
            bj = round(buffer[0] / self.pixel_size_col)
            keep &= (i0 >= bi) & (i1 < self.rows - bi)
            keep &= (j0 >= bj) & (j1 < self.cols - bj)
            buffer = None
        for mask in (buffer, valid):
            if mask is not None:
                for i in (i0, i1):
                    for j in (j0, j1):
                        keep &= mask[i, j].astype(bool, copy=False)
        if keep.all():
            return indices, interp
        return indices[keep], {key: values[keep] for key, values in interp.items()}

    def _generate_bilinear_interp_dict(
        self,
        xy_clip: NDArray[np.float64],
    ) -> dict[str, NDArray[np.float64]]:
        """Compute bilinear interpolation multipliers and indices for the panel

        If you are going to be using the same panel settings and performing
        interpolation on multiple images, it is advised to run this beforehand
        to precompute the interpolation parameters, so you can use them
        repeatedly.
        """
        # grab fractional pixel indices of clipped points
        ij_frac = self.cartToPixel(xy_clip)

        # get floors/ceils from array of pixel _centers_
        # and fix indices running off the pixel centers
        # !!! notice we already clipped points to the panel!
        i_floor = cellIndices(self.row_pixel_vec, xy_clip[:, 1])
        i_floor_img = _fix_indices(i_floor, 0, self.rows - 1)

        j_floor = cellIndices(self.col_pixel_vec, xy_clip[:, 0])
        j_floor_img = _fix_indices(j_floor, 0, self.cols - 1)

        # ceilings from floors
        i_ceil = i_floor + 1
        i_ceil_img = _fix_indices(i_ceil, 0, self.rows - 1)

        j_ceil = j_floor + 1
        j_ceil_img = _fix_indices(j_ceil, 0, self.cols - 1)

        # Compute differences between raw coordinates to use for interpolation
        j_ceil_sub = j_ceil - ij_frac[:, 1]
        j_floor_sub = ij_frac[:, 1] - j_floor
        i_ceil_sub = i_ceil - ij_frac[:, 0]
        i_floor_sub = ij_frac[:, 0] - i_floor

        return {
            # Compute interpolation multipliers for every pixel
            'cc': j_ceil_sub * i_ceil_sub,
            'fc': j_floor_sub * i_ceil_sub,
            'cf': j_ceil_sub * i_floor_sub,
            'ff': j_floor_sub * i_floor_sub,
            # Store needed pixel indices
            'i_floor_img': i_floor_img,
            'j_floor_img': j_floor_img,
            'i_ceil_img': i_ceil_img,
            'j_ceil_img': j_ceil_img,
        }

    @overload
    def make_powder_rings(
        self,
        pd: PlaneData | NDArray[np.float64],
        merge_hkls: bool = False,
        delta_tth: float | None = None,
        delta_eta: float = 10.0,
        eta_period: Sequence[float] | NDArray[np.float64] = (-np.pi, np.pi),
        eta_list: Sequence[float] | NDArray[np.float64] | None = None,
        rmat_s: NDArray[np.float64] = ct.identity_3x3,
        tvec_s: NDArray[np.float64] = ct.zeros_3,
        tvec_c: NDArray[np.float64] = ct.zeros_3,
        full_output: Literal[False] = False,  # TODO: Remove this option completely
        tth_distortion: PinholeDistortion | LayerDistortion | None = None,
    ) -> tuple[
        list[NDArray[np.float64]], list[NDArray[np.float64]], NDArray[np.float64]
    ]: ...

    @overload
    def make_powder_rings(
        self,
        pd: PlaneData | NDArray[np.float64],
        merge_hkls: bool = False,
        delta_tth: float | None = None,
        delta_eta: float = 10.0,
        eta_period: Sequence[float] | NDArray[np.float64] = (-np.pi, np.pi),
        eta_list: Sequence[float] | NDArray[np.float64] | None = None,
        rmat_s: NDArray[np.float64] = ct.identity_3x3,
        tvec_s: NDArray[np.float64] = ct.zeros_3,
        tvec_c: NDArray[np.float64] = ct.zeros_3,
        full_output: Literal[True] = True,  # TODO: Remove this option completely
        tth_distortion: PinholeDistortion | LayerDistortion | None = None,
    ) -> tuple[
        list[NDArray[np.float64]],
        list[NDArray[np.float64]],
        NDArray[np.float64],
        list[NDArray[np.float64]],
        NDArray[np.float64],
    ]: ...

    def make_powder_rings(
        self,
        pd: (
            PlaneData | NDArray[np.float64]
        ),  # TODO: Make a different function for array input
        merge_hkls: bool = False,
        delta_tth: float | None = None,
        delta_eta: float = 10.0,
        eta_period: Sequence[float] | NDArray[np.float64] = (-np.pi, np.pi),
        eta_list: Sequence[float] | NDArray[np.float64] | None = None,
        rmat_s: NDArray[np.float64] = ct.identity_3x3,
        tvec_s: NDArray[np.float64] = ct.zeros_3,
        tvec_c: NDArray[np.float64] = ct.zeros_3,
        full_output: bool = False,  # TODO: Remove this option completely
        tth_distortion: PinholeDistortion | LayerDistortion | None = None,
    ) -> (
        tuple[
            list[NDArray[np.float64]],
            list[NDArray[np.float64]],
            NDArray[np.float64],
            list[NDArray[np.float64]],
            NDArray[np.float64],
        ]
        | tuple[
            list[NDArray[np.float64]], list[NDArray[np.float64]], NDArray[np.float64]
        ]
    ):
        """Generate points on Debye Scherrer rings over the detector.

        Assumes that `rmat_s` is built from (chi, omega), as it the case for HEDM.

        Parameters
        ----------
        `pd` : PlaneData | NDArray[np.float64]
            Either a `PlaneData` object or an array of two-theta values in degrees.
        `merge_hkls` : bool, optional
            Merge hkls when `pd` is a `PlaneData` type. Defaults to `False`.
        `delta_tth` : float, optional
            The two-theta width of each ring in degrees. Required if `pd` is an array
            of two-theta values. Defaults to `None`.

            If supplied, this value overwrites the `tThWidth` attribute of `pd` if it
            is a `PlaneData` type.
        `delta_eta` : float, optional
            The azimuthal width of each ring sector in degrees. Defaults to `10.0`.
        `eta_period` : list[float] | NDArray[np.float64], optional
            The azimuthal period over which to generate rings in radians. Defaults to
            `[-pi, pi]`.
        `eta_list` : list[float] | NDArray[np.float64], optional
            Azimuthal angles in degrees at which to generate rings. If supplied, this
            overrides `delta_eta`. Defaults to `None`.
        `rmat_s` : NDArray[np.float64], optional
            The (3, 3) rotation matrix of the sample orientation. Defaults to the
            identity matrix.
        `tvec_s` : NDArray[np.float64], optional
            The (3,) translation vector from the lab origin to the center of the
            sample. Defaults to `<0, 0, 0>`.
        `tvec_c` : NDArray[np.float64], optional
            The (3,) translation vector from the center of the sample to the center of
            the crystal or grain. Defaults to `<0, 0, 0>`.
        `full_output` : bool, optional
            If `True`, also return the mapping indices of each ring point to the
            detector pixels. Defaults to `False`.
        `tth_distortion` : DistortionABC, optional
            A distortion function to apply to the two-theta angles. If supplied,
            the translation vectors `tvec_s` and `tvec_c` must both be zero.
            Defaults to `None`.

        Raises
        ------
        `ValueError`
            If `tth_distortion` is supplied and either `tvec_s` or `tvec_c` is
            non-zero.

        Returns
        -------
        `valid_ang`: list[NDArray[np.float64]]
            A list of arrays of shape `(neta, 2)` containing the valid ring sector
            angles (two-theta, eta) that fall on the detector for each ring.
        `valid_xy`: list[NDArray[np.float64]]
            A list of arrays of shape `(neta, 2)` containing the valid ring sector
            cartesian coordinates (x, y) on the detector for each ring.
        `tth_ranges`: NDArray[np.float64]
            An array of shape `(n_rings, 2)` containing the two-theta ranges (in
            radians) for each ring.
        `map_indices`: list[NDArray[np.float64]]
            A list of arrays of shape `(neta,)` indicating whether each ring point
            maps to a valid pixel on the panel. Returns if `full_output` is `True`.
        `eta_edges`: NDArray[np.float64]
            An array of shape `(neta + 1,)` containing the azimuthal edges (in
            radians) of the ring sectors. Returns if `full_output` is `True`.

        """
        if tth_distortion is not None:
            tnorms = mutil.rowNorm(np.vstack([tvec_s, tvec_c]))
            if not np.all(tnorms) < ct.sqrt_epsf:
                raise ValueError("If using distortion, translations must be 0")

        # in case you want to give it tth angles directly
        if isinstance(pd, PlaneData):
            pd = PlaneData(None, pd)
            if delta_tth is not None:
                pd.tThWidth = np.radians(delta_tth)
            elif pd.tThWidth is not None:
                delta_tth = np.degrees(pd.tThWidth)
            else:
                raise ValueError("Must supply delta_tth if PlaneData has no tThWidth")

            del_eta = np.radians(delta_eta)

            # do merging if asked
            if merge_hkls:
                _, tth_ranges_raw = pd.getMergedRanges(cullDupl=True)
                tth_ranges = np.array(tth_ranges_raw)
                tth = np.average(tth_ranges, axis=1)
            else:
                tth_ranges = pd.getTThRanges()
                tth = pd.getTTh()
            tth_pm = tth_ranges - np.tile(tth, (2, 1)).T
            sector_vertices = np.vstack(
                [
                    [
                        i[0],
                        -del_eta,
                        i[0],
                        del_eta,
                        i[1],
                        del_eta,
                        i[1],
                        -del_eta,
                        0.0,
                        0.0,
                    ]
                    for i in tth_pm
                ]
            )
        else:
            # Okay, we have a array-like tth specification
            tth = np.array(pd).flatten()
            if delta_tth is None:
                raise RuntimeError(
                    "If supplying a 2theta list as first arg, "
                    + "must supply a delta_tth"
                )
            tth_pm = 0.5 * delta_tth * np.r_[-1.0, 1.0]
            tth_ranges = np.radians([i + tth_pm for i in tth])  # !!! units
            sector_vertices = np.tile(
                0.5
                * np.radians(
                    [
                        -delta_tth,
                        -delta_eta,
                        -delta_tth,
                        delta_eta,
                        delta_tth,
                        delta_eta,
                        delta_tth,
                        -delta_eta,
                        0.0,
                        0.0,
                    ]
                ),
                (len(tth), 1),
            )
            # !! conversions, meh...
            tth = np.radians(tth)
            del_eta = np.radians(delta_eta)

        if eta_list is None:
            neta = int(360.0 / float(delta_eta))
            # this is the vector of ETA EDGES
            eta_edges = mapAngle(
                np.radians(delta_eta * np.linspace(0.0, neta, num=neta + 1))
                + eta_period[0],
                eta_period,
            )

            # get eta bin centers from edges
            """
            # !!! this way is probably overkill, since we have delta eta
            eta_centers = np.average(
                np.vstack([eta[:-1], eta[1:]),
                axis=0)
            """
            # !!! should be safe as eta_edges are monotonic
            eta_centers = eta_edges[:-1] + 0.5 * del_eta
        else:
            eta_centers = np.radians(eta_list).flatten()
            neta = len(eta_centers)
            eta_edges = (
                np.tile(eta_centers, (2, 1))
                + np.tile(0.5 * del_eta * np.r_[-1, 1], (neta, 1)).T
            ).T.flatten()

        # get chi and ome from rmat_s
        # !!! API ambiguity
        # !!! this assumes rmat_s was made from the composition
        # !!! rmat_s = R(Xl, chi) * R(Yl, ome)
        ome = np.arctan2(rmat_s[0, 2], rmat_s[0, 0])

        # make list of angle tuples
        angs = [
            np.vstack([i * np.ones(neta), eta_centers, ome * np.ones(neta)])
            for i in tth
        ]

        # need xy coords and pixel sizes
        valid_ang = []
        valid_xy = []
        map_indices = []
        npp = 5  # [ll, ul, ur, lr, center]
        for i_ring in range(len(angs)):
            # expand angles to patch vertices
            these_angs = angs[i_ring].T

            # push to vertices to see who falls off
            # FIXME: clipping is not checking if masked regions are on the
            #        patch interior
            patch_vertices = (
                np.tile(these_angs[:, :2], (1, npp))
                + np.tile(sector_vertices[i_ring], (neta, 1))
            ).reshape(npp * neta, 2)

            # find vertices that all fall on the panel
            # !!! not API ambiguity regarding rmat_s above
            all_xy = self.angles_to_cart(
                patch_vertices,
                rmat_s=rmat_s,
                tvec_s=tvec_s,
                rmat_c=None,
                tvec_c=tvec_c,
                apply_distortion=True,
            )

            _, on_panel = self.clip_to_panel(all_xy)

            # all vertices must be on...

            patch_is_on = np.all(on_panel.reshape(neta, npp), axis=1)
            patch_xys = all_xy.reshape(neta, 5, 2)[patch_is_on]

            # !!! Have to apply after clipping, distortion can get wonky near
            #     the edeg of the panel, and it is assumed to be <~1 deg
            # !!! The tth_ranges are NOT correct!
            if tth_distortion is not None:
                patch_valid_angs = tth_distortion.apply(
                    self.angles_to_cart(these_angs[patch_is_on, :2]),
                    return_nominal=True,
                )
                patch_valid_xys = self.angles_to_cart(
                    patch_valid_angs, apply_distortion=True
                )
            else:
                patch_valid_angs = these_angs[patch_is_on, :2]
                patch_valid_xys = patch_xys[:, -1, :]

            # form output arrays
            valid_ang.append(patch_valid_angs)
            valid_xy.append(patch_valid_xys)
            map_indices.append(patch_is_on)
        # ??? is this option necessary?
        if full_output:
            return valid_ang, valid_xy, tth_ranges, map_indices, eta_edges
        else:
            return valid_ang, valid_xy, tth_ranges

    def map_to_plane(
        self,
        pts: np.ndarray,
        rmat: np.ndarray,
        tvec: np.ndarray,
        *,
        origin: np.ndarray = ct.zeros_3,
    ) -> np.ndarray:
        """Project nominal detector XY onto another plane from a lab origin."""
        origin = np.asarray(origin).reshape(3, 1)
        pts = np.atleast_2d(pts)
        npts = len(pts)

        # map plane normal & translation vector, LAB FRAME
        nvec_map_lab = rmat[:, 2].reshape(3, 1)
        tvec_map_lab = np.asarray(tvec).reshape(3, 1) - origin
        tvec_d_lab = self.tvec.reshape(3, 1) - origin

        # put pts as 3-d in panel CS and transform to 3-d lab coords
        pts_det = np.hstack([pts, np.zeros((npts, 1))])
        pts_lab = np.dot(self.rmat, pts_det.T) + tvec_d_lab

        # scaling along pts vectors to hit map plane
        u = np.dot(nvec_map_lab.T, tvec_map_lab) / np.dot(nvec_map_lab.T, pts_lab)

        # pts on map plane, in LAB FRAME
        pts_map_lab = np.tile(u, (3, 1)) * pts_lab

        return np.dot(rmat.T, pts_map_lab - tvec_map_lab)[:2, :].T

    def simulate_rotation_series(
        self,
        plane_data: PlaneData,
        grain_param_list: list[Sequence[float]],
        eta_ranges: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
        ome_ranges: Sequence[tuple[float, float]] = ((-np.pi, np.pi),),
        ome_period: tuple[float, float] = (-np.pi, np.pi),
        chi: float = 0.0,
        tVec_s: NDArray[np.float64] = ct.zeros_3,
        wavelength: float | None = None,
        energy_correction: dict[str, float] | None = None,
        ome_image_series: "OmegaImageSeries | None" = None,
        beam_energy_iterations: int = 1,
    ) -> tuple[list[np.ndarray], ...]:
        """
        Simulate a rotation series for a list of grains.

        Parameters
        ----------
        plane_data : PlaneData
            DESCRIPTION.
        grain_param_list : list[Sequence[float]]
            DESCRIPTION.
        eta_ranges : TYPE, optional
            DESCRIPTION. The default is [(-np.pi, np.pi)].
        ome_ranges : TYPE, optional
            DESCRIPTION. The default is [(-np.pi, np.pi)].
        ome_period : TYPE, optional
            DESCRIPTION. The default is (-np.pi, np.pi).
        chi : TYPE, optional
            DESCRIPTION. The default is 0..
        tVec_s : TYPE, optional
            DESCRIPTION. The default is ct.zeros_3.
        wavelength : TYPE, optional
            DESCRIPTION. The default is None.

        ome_image_series : OmegaImageSeries, optional
            If metadata contains beam_energy, use its positive per-frame energies
            in keV. Only reflections in its omega coverage are returned, including
            when beam_energy_iterations is zero.
        beam_energy_iterations : int, optional
            Number of correction passes after the nominal-energy solve, default 1.
            Each pass looks up each omega solution's frame energy and solves again.
            Zero uses nominal energy. The last prediction is returned even if its
            frame assignment has not converged; discontinuous traces can oscillate.
            Corrections require a valid nominal prediction within omega coverage;
            they do not search for additional solutions at other energies.

        Returns
        -------
        valid_ids : TYPE
            DESCRIPTION.
        valid_hkls : TYPE
            DESCRIPTION.
        valid_angs : TYPE
            DESCRIPTION.
        valid_xys : TYPE
            DESCRIPTION.
        ang_pixel_size : TYPE
            DESCRIPTION.

        """
        if (
            isinstance(beam_energy_iterations, (bool, np.bool_))
            or not isinstance(beam_energy_iterations, (int, np.integer))
            or beam_energy_iterations < 0
        ):
            raise ValueError('beam_energy_iterations must be a nonnegative integer')
        frame_wavelengths = None
        if ome_image_series is not None and 'beam_energy' in ome_image_series.metadata:
            energies = validate_beam_energy_series(
                ome_image_series.metadata['beam_energy'], ome_image_series
            )
            frame_wavelengths = ct.keVToAngstrom(energies)

        # grab B-matrix from plane data
        bMat = plane_data.latVecOps['B']

        # reconcile wavelength
        #   * added sanity check on exclusions here; possible to
        #   * make some reflections invalid (NaN)
        check_exclusions = wavelength is None or frame_wavelengths is None
        if wavelength is None:
            wavelength = plane_data.wavelength
        elif frame_wavelengths is None:
            # TODO: This function should not be modifying input arguments
            if plane_data.wavelength != wavelength:
                plane_data.wavelength = ct.keVToAngstrom(wavelength)
        assert not check_exclusions or not np.any(np.isnan(plane_data.getTTh())), (
            "plane data exclusions incompatible with wavelength"
        )

        # vstacked G-vector id, h, k, l
        full_hkls = xrdutil._fetch_hkls_from_planedata(plane_data)

        """ LOOP OVER GRAINS """
        valid_ids = []
        valid_hkls = []
        valid_angs = []
        valid_xys = []
        ang_pixel_size = []
        for gparm in grain_param_list:
            # make useful parameters
            rMat_c = make_rmat_of_expmap(gparm[:3])
            tVec_c = np.array(gparm[3:6])
            vInv_s = np.array(gparm[6:])

            corrected_wavelength = xrdutil.apply_correction_to_wavelength(
                wavelength, energy_correction, tVec_s, tVec_c
            )
            angles = list(
                oscill_angles_of_hkls(
                    full_hkls[:, 1:],
                    chi,
                    rMat_c,
                    bMat,
                    corrected_wavelength,
                    v_inv=vInv_s,
                    beam_vec=self.bvec,
                )
            )
            if frame_wavelengths is not None:
                for _ in range(beam_energy_iterations):
                    for branch in (0, 1):
                        frames = omegas_to_frames(
                            np.degrees(angles[branch][:, 2]), ome_image_series
                        )
                        covered = frames >= 0
                        wavelengths = np.full(len(frames), wavelength, dtype=float)
                        wavelengths[covered] = frame_wavelengths[frames[covered]]
                        wavelengths = xrdutil.apply_correction_to_wavelength(
                            wavelengths, energy_correction, tVec_s, tVec_c
                        )
                        angles[branch] = oscill_angles_of_hkls(
                            full_hkls[:, 1:],
                            chi,
                            rMat_c,
                            bMat,
                            wavelengths,
                            v_inv=vInv_s,
                            beam_vec=self.bvec,
                        )[branch]
            allAngs, allHKLs = xrdutil._filter_hkls_eta_ome(
                full_hkls, np.vstack(angles), eta_ranges, ome_ranges
            )
            if frame_wavelengths is not None:
                covered = (
                    omegas_to_frames(np.degrees(allAngs[:, 2]), ome_image_series) >= 0
                )
                allAngs, allHKLs = allAngs[covered], allHKLs[covered]
            allAngs[:, 2] = mapAngle(allAngs[:, 2], ome_period)

            # find points that fall on the panel
            det_xy, rMat_s, on_plane = _project_on_detector_plane(
                allAngs,
                self.rmat,
                rMat_c,
                chi,
                self.tvec,
                tVec_c,
                tVec_s,
                self.distortion,
                self.bvec,
            )
            xys_p, on_panel = self.clip_to_panel(det_xy)
            valid_xys.append(xys_p)

            # filter angs and hkls that are on the detector plane
            # !!! check this -- seems unnecessary but the results of
            #     _project_on_detector_plane() can have len < the input?
            #     the output of _project_on_detector_plane has been modified to
            #     hand back the index array to remedy this JVB 2020-05-27
            if np.any(~on_plane):
                allAngs = np.atleast_2d(allAngs[on_plane, :])
                allHKLs = np.atleast_2d(allHKLs[on_plane, :])

            # grab hkls and gvec ids for this panel
            valid_hkls.append(allHKLs[on_panel, 1:])
            valid_ids.append(allHKLs[on_panel, 0])

            # reflection angles (voxel centers) and pixel size in (tth, eta)
            valid_angs.append(allAngs[on_panel, :])
            ang_pixel_size.append(self.angularPixelSize(xys_p))
        return valid_ids, valid_hkls, valid_angs, valid_xys, ang_pixel_size

    @staticmethod
    def update_memoization_sizes(all_panels):
        funcs = [
            _polarization_factor,
            _lorentz_factor,
        ]

        min_size = len(all_panels)
        return Detector.increase_memoization_sizes(funcs, min_size)

    @staticmethod
    def increase_memoization_sizes(funcs, min_size):
        for f in funcs:
            cache_info = f.cache_info()
            if cache_info['maxsize'] < min_size:
                f.set_cache_maxsize(min_size)

    def calc_physics_package_transmission(
        self,
        energy: float,
        rMat_s: NDArray[np.float64],
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        """get the transmission from the physics package
        need to consider HED and HEDM samples separately
        """
        bvec = self.bvec
        sample_normal = np.dot(rMat_s, [0.0, 0.0, np.sign(bvec[2])])
        seca = 1.0 / np.dot(bvec, sample_normal)

        tth, eta = self.pixel_angles()
        angs = np.vstack(
            (tth.flatten(), eta.flatten(), np.zeros(tth.flatten().shape))
        ).T

        dvecs = angles_to_dvec(angs, beam_vec=bvec)

        cosb = np.dot(dvecs, sample_normal)
        '''angles for which secb <= 0 or close are diffracted beams
        almost parallel to the sample surface or backscattered, we
        can mask out these values by setting secb to nan
        '''
        mask = np.logical_or(
            cosb < 0,
            np.isclose(
                cosb,
                0.0,
                atol=5e-2,
            ),
        )
        cosb[mask] = np.nan
        secb = 1.0 / cosb.reshape(self.shape)

        T_sample = self.calc_transmission_sample(seca, secb, energy, physics_package)
        T_window = self.calc_transmission_window(secb, energy, physics_package)

        transmission_physics_package = T_sample * T_window
        return transmission_physics_package

    def calc_compton_physics_package_transmission(
        self,
        energy: np.floating,
        rMat_s: NDArray[np.float64],
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        '''calculate the attenuation of inelastically
        scattered photons. since these photons lose energy,
        the attenuation length is angle dependent ergo a separate
        routine than elastically scattered absorption.
        '''
        bvec = self.bvec
        sample_normal = np.dot(rMat_s, [0.0, 0.0, np.sign(bvec[2])])
        seca = 1.0 / np.dot(bvec, sample_normal)

        tth, eta = self.pixel_angles()
        angs = np.vstack(
            (tth.flatten(), eta.flatten(), np.zeros(tth.flatten().shape))
        ).T

        dvecs = angles_to_dvec(angs, beam_vec=bvec)

        cosb = np.dot(dvecs, sample_normal)
        '''angles for which secb <= 0 or close are diffracted beams
        almost parallel to the sample surface or backscattered, we
        can mask out these values by setting secb to nan
        '''
        mask = np.logical_or(
            cosb < 0,
            np.isclose(
                cosb,
                0.0,
                atol=5e-2,
            ),
        )
        cosb[mask] = np.nan
        secb = 1.0 / cosb.reshape(self.shape)

        T_sample = self.calc_compton_transmission(
            seca, secb, energy, physics_package, 'sample'
        )
        T_window = self.calc_compton_transmission_window(secb, energy, physics_package)

        return T_sample * T_window

    def calc_compton_window_transmission(
        self,
        energy: np.float64,
        rMat_s: NDArray[np.float64],
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        '''calculate the attenuation of inelastically
        scattered photons just fropm the window.
        since these photons lose energy, the attenuation length
        is angle dependent ergo a separate routine than
        elastically scattered absorption.
        '''
        bvec = self.bvec
        sample_normal = np.dot(rMat_s, [0.0, 0.0, np.sign(bvec[2])])
        seca = 1.0 / np.dot(bvec, sample_normal)

        tth, eta = self.pixel_angles()
        angs = np.vstack(
            (tth.flatten(), eta.flatten(), np.zeros(tth.flatten().shape))
        ).T

        dvecs = angles_to_dvec(angs, beam_vec=bvec)

        cosb = np.dot(dvecs, sample_normal)
        '''angles for which secb <= 0 or close are diffracted beams
        almost parallel to the sample surface or backscattered, we
        can mask out these values by setting secb to nan
        '''
        mask = np.logical_or(
            cosb < 0,
            np.isclose(
                cosb,
                0.0,
                atol=5e-2,
            ),
        )
        cosb[mask] = np.nan
        secb = 1.0 / cosb.reshape(self.shape)

        T_window = self.calc_compton_transmission(
            seca, secb, energy, physics_package, 'window'
        )
        T_sample = self.calc_compton_transmission_sample(seca, energy, physics_package)

        return T_sample * T_window

    def calc_transmission_sample(
        self,
        seca: NDArray[np.float64],
        secb: NDArray[np.float64],
        energy: float,
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        thickness_s = physics_package.sample_thickness  # in microns
        if np.isclose(thickness_s, 0):
            return np.ones(self.shape)

        # in microns^-1
        mu_s = 1.0 / physics_package.sample_absorption_length(energy)
        x = mu_s * thickness_s
        pre = 1.0 / x / (secb - seca)
        num = np.exp(-x * seca) - np.exp(-x * secb)
        return pre * num

    def calc_transmission_window(
        self,
        secb: NDArray[np.float64],
        energy: float,
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        material_w = physics_package.window_material
        thickness_w = physics_package.window_thickness  # in microns
        if material_w is None or np.isclose(thickness_w, 0):
            return np.ones(self.shape)

        # in microns^-1
        mu_w = 1.0 / physics_package.window_absorption_length(energy)
        return np.exp(-thickness_w * mu_w * secb)

    def calc_compton_transmission(
        self,
        seca: NDArray[np.float64],
        secb: NDArray[np.float64],
        energy: np.floating,
        physics_package: AbstractPhysicsPackage,
        pp_layer: str,
    ) -> NDArray[np.float64]:
        if pp_layer == 'sample':
            formula = physics_package.sample_material
            density = physics_package.sample_density
            thickness = physics_package.sample_thickness
            mu = 1.0 / physics_package.sample_absorption_length(energy)
            mu_prime = 1.0 / self.pixel_compton_attenuation_length(
                energy,
                density,
                formula,
            )
        elif pp_layer == 'window':
            formula = physics_package.window_material
            if formula is None:
                return np.ones(self.shape)

            density = physics_package.window_density
            thickness = physics_package.window_thickness
            mu = 1.0 / physics_package.sample_absorption_length(energy)
            mu_prime = 1.0 / self.pixel_compton_attenuation_length(
                energy, density, formula
            )

        if thickness <= 0:
            return np.ones(self.shape)

        x1 = mu * thickness * seca
        x2 = mu_prime * thickness * secb
        num = np.exp(-x1) - np.exp(-x2)
        return -num / (x1 - x2)

    def calc_compton_transmission_sample(
        self,
        seca: NDArray[np.float64],
        energy: np.floating,
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        thickness_s = physics_package.sample_thickness  # in microns

        mu_s = 1.0 / physics_package.sample_absorption_length(energy)
        return np.exp(-mu_s * thickness_s * seca)

    def calc_compton_transmission_window(
        self,
        secb: NDArray[np.float64],
        energy: np.floating,
        physics_package: AbstractPhysicsPackage,
    ) -> NDArray[np.float64]:
        formula = physics_package.window_material
        if formula is None:
            return np.ones(self.shape)

        density = physics_package.window_density  # in g/cc
        thickness_w = physics_package.window_thickness  # in microns

        mu_w_prime = 1.0 / self.pixel_compton_attenuation_length(
            energy, density, formula
        )
        return np.exp(-mu_w_prime * thickness_w * secb)

    def calc_effective_pinhole_area(
        self, physics_package: AbstractPhysicsPackage
    ) -> NDArray[np.float64]:
        '''get the effective pinhole area correction
        @SS 04/01/25 a modification was made based on the
        CeO2 data recorded on NIF. An extra factor of sec(beta)
        was included as compared to RSI 91, 043902 (2020).
        '''
        if np.isclose(physics_package.pinhole_thickness, 0.0) or np.isclose(
            physics_package.pinhole_diameter, 0.0
        ):
            return np.ones(self.shape)

        hod = physics_package.pinhole_thickness / physics_package.pinhole_diameter

        '''we compute the beta angle using existing
        functions by just changing beam vector
        to be the z-axis with the right sign.
        '''
        bvec = np.array([0.0, 0.0, np.sign(self.bvec[2])])
        beta, eta = self.pixel_angles(bvec=bvec)

        tb = np.tan(beta)
        jb = hod * tb
        jb[jb > 1] = np.nan
        jb2 = jb**2
        mask = np.isclose(jb2, 0.0)

        f1 = np.zeros_like(jb)
        f3 = 1 / jb2[~mask] - 1
        f3[f3 < 0.0] = np.nan
        f1[~mask] = np.arctan(np.sqrt(f3))
        f1[mask] = np.pi / 2

        f3 = 1 - jb2
        f3[f3 < 0.0] = np.nan
        f2 = jb * np.sqrt(f3)

        return 0.5 * (f1 - f2)

    def calc_transmission_generic(
        self,
        secb: NDArray[np.float64],
        thickness: np.floating,
        absorption_length: np.floating,
    ) -> NDArray[np.float64]:
        if np.isclose(thickness, 0):
            return np.ones(self.shape)

        mu = 1.0 / absorption_length  # in microns^-1
        return np.exp(-thickness * mu * secb)

    def calc_transmission_phosphor(
        self,
        secb: NDArray[np.float64],
        thickness: np.floating,
        readout_length: np.floating,
        absorption_length: np.floating,
        energy: np.floating,
        pre_U0: np.floating,
    ) -> NDArray[np.float64]:
        if np.isclose(thickness, 0):
            return np.ones(self.shape)

        f1 = thickness / absorption_length
        f2 = readout_length / absorption_length
        arg = secb + 1 / f2
        return pre_U0 * energy * secb * ((1.0 - np.exp(-f1 * arg)) / arg)


# =============================================================================
# UTILITY METHODS
# =============================================================================


def _fix_indices(idx, lo, hi):
    nidx = np.array(idx)
    off_lo = nidx < lo
    off_hi = nidx > hi
    nidx[off_lo] = lo
    nidx[off_hi] = hi
    return nidx


def _row_edge_vec(rows, pixel_size_row):
    return pixel_size_row * (0.5 * rows - np.arange(rows + 1))


def _col_edge_vec(cols, pixel_size_col):
    return pixel_size_col * (np.arange(cols + 1) - 0.5 * cols)


@numba.njit(nogil=True, cache=True)
def _interpolate_bilinear(
    img: NDArray[np.float64],
    cc: NDArray[np.float64],
    fc: NDArray[np.float64],
    cf: NDArray[np.float64],
    ff: NDArray[np.float64],
    i_floor_img: NDArray[np.float64],
    j_floor_img: NDArray[np.float64],
    i_ceil_img: NDArray[np.float64],
    j_ceil_img: NDArray[np.float64],
) -> NDArray[np.float64]:
    # The math is faster and uses the GIL less (which is more
    # multi-threading friendly) when we run this code in numba.
    result = np.zeros(i_floor_img.shape[0], dtype=np.float64)
    on_panel_idx = np.arange(i_floor_img.shape[0])
    _interpolate_bilinear_in_place(
        img,
        cc,
        fc,
        cf,
        ff,
        i_floor_img,
        j_floor_img,
        i_ceil_img,
        j_ceil_img,
        on_panel_idx,
        result,
    )
    return result


@numba.njit(nogil=True, cache=True)
def _interpolate_bilinear_in_place(
    img: NDArray[np.float64],
    cc: NDArray[np.float64],
    fc: NDArray[np.float64],
    cf: NDArray[np.float64],
    ff: NDArray[np.float64],
    i_floor_img: NDArray[np.float64],
    j_floor_img: NDArray[np.float64],
    i_ceil_img: NDArray[np.float64],
    j_ceil_img: NDArray[np.float64],
    on_panel_idx: NDArray[np.float64],
    output_img: NDArray[np.float64],
):
    # The math is faster and uses the GIL less (which is more
    # multi-threading friendly) when we run this code in numba.
    # Running in-place eliminates some intermediary arrays for
    # even faster performance.
    for i in range(on_panel_idx.shape[0]):
        idx = on_panel_idx[i]
        output_img[idx] += (
            cc[i] * img[i_floor_img[i], j_floor_img[i]]
            + fc[i] * img[i_floor_img[i], j_ceil_img[i]]
            + cf[i] * img[i_ceil_img[i], j_floor_img[i]]
            + ff[i] * img[i_ceil_img[i], j_ceil_img[i]]
        )
