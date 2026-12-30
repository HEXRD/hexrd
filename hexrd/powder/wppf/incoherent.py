import warnings

import numpy as np

from hexrd.core.material import Material
from hexrd.core.material.utils import calculate_incoherent_scattering_factor
from hexrd.powder.wppf.phase import (
    Material_LeBail,
    Material_Rietveld,
    Phases_LeBail,
    Phases_Rietveld,
    calc_composition,
)

# The Compton tables in Anomalous.h5 run from Q = 0 to Q = 4 pi * 7 1/A
# (sin(theta)/lambda = 7). Beyond that S(Q) has reached Z, so the last
# tabulated value is used.
Q_MAX_COMPTON_TABLE = 4.0 * np.pi * 7.0

# Converts a smooth intensity per unit cell (electron units) to the units of
# the Bragg intensities in WPPF, where peak profiles have unit area in degrees
# of 2theta. Follows from the reciprocal space sum rule (Parseval's theorem);
# the 180 is there because 2theta is in degrees. Same factor as in the TDS
# module.
SUM_RULE_FACTOR = 16.0 * np.pi**2 / 180.0

# "computed" uses the tabulated S(Q) and the composition of the material.
# "experimental" uses a measured incoherent intensity on a 2theta grid, read
# from a file and added to the pattern as is.
INCOHERENT_MODEL_TYPES = ['computed', 'experimental']

MaterialType = Material | Material_LeBail | Material_Rietveld


def get_composition(material: MaterialType) -> dict[str, float]:
    """number of atoms of each element in the unit cell (occupancy
    weighted) for any of the material classes.

    Material_Rietveld and Material are read from their current atom
    information, so refined occupancies are picked up. Material_LeBail
    uses the composition stored when it was made from a Material or
    Material_Rietveld; a Le Bail phase read directly from a material file
    has none and returns None.
    """
    if isinstance(material, Material_Rietveld):
        return calc_composition(
            material.atom_type, material.numat, material.atom_pos[:, 3]
        )
    if isinstance(material, Material_LeBail):
        return material.composition
    if isinstance(material, Material):
        uc = material.unitcell
        return calc_composition(uc.atom_type, uc.numat, uc.atom_pos[:, 3])

    msg = (
        'material has to be a Material, Material_LeBail or '
        f'Material_Rietveld instance, not {type(material).__name__}'
    )
    raise ValueError(msg)


def get_volume(material: MaterialType) -> float:
    """unit cell volume in nm^3"""
    if isinstance(material, Material):
        return material.unitcell.vol
    return material.vol


class Incoherent_material:
    '''
    >> @DETAILS:    incoherent (Compton) scattering from one material at one
                    wavelength, as a function of 2theta. This used to be part
                    of the TDS module (include_compton option) and is now
                    separate, so it can be used with any crystal structure
                    and with both Rietveld and Le Bail fits.

                    In the independent atom approximation the incoherent
                    scattering per unit cell is

                        I_inc(Q) = sum_j n_j S_j(Q)

                    with n_j the number of atoms of element j per unit cell
                    (occupancy weighted) and S_j the tabulated incoherent
                    scattering function (electron units, -> Z_j at high Q).
                    It does not depend on the crystal structure, temperature
                    or disorder.

    Units
    -----
    intensity_per_cell : sum_j n_j S_j(Q), electron units per unit cell.

    intensity_per_atom : intensity_per_cell divided by the number of atoms
        in the unit cell. Use this with <f^2> per atom, e.g. for the
        Krogh-Moe/Norman sum rule scale in a Le Bail fit.

    incoherent_lineout : intensity_per_cell * (V/lambda^3) * 16 pi^2/180.
        This is on the same footing as the TDS lineout: multiplying by
        scale * pf/V^2 * (1 + Ph cos^2 2theta), as done for the TDS in
        WPPF, puts it on the scale of the Bragg intensities.

        For the "experimental" model type it is instead the measured
        intensity interpolated onto tth, multiplied by scale. WPPF adds it
        to the pattern as is.

    Attributes
    ----------
    material : Material, Material_LeBail or Material_Rietveld
        source of the composition and unit cell volume

    wavelength : float
        wavelength of x-rays in Angstrom

    tth : numpy.ndarray
        2theta values in degrees

    composition : dict, optional
        element symbol --> atoms per unit cell. Overrides the composition
        from the material. Required for a Material_LeBail read directly
        from a material file, since that has no atom information.

    model_type : str
        "computed" (default) or "experimental".

    model_data : numpy.ndarray, optional
        required for the "experimental" model type. n x 2 array of
        2theta (degrees) and incoherent intensity in observed intensity
        units. It is linearly interpolated onto tth; the intensity is zero
        outside the 2theta range of the data.

    scale : float
        only used for the "experimental" model type. Scale factor applied
        to the whole measured intensity.
    '''

    def __init__(
        self,
        material: MaterialType | None = None,
        wavelength: float | None = None,
        tth: np.ndarray | None = None,
        composition: dict[str, float] | None = None,
        model_type: str = 'computed',
        model_data: np.ndarray | None = None,
        scale: float = 1.0,
    ):
        self.mat = material
        self._wavelength = wavelength
        self._composition = composition
        self.model_type = model_type
        self.model_data = model_data
        self.scale = 1.0 if scale is None else scale
        self.validate()
        self.tth = tth

    def validate(self):
        if self.model_type not in INCOHERENT_MODEL_TYPES:
            msg = (
                f'unknown incoherent model type "{self.model_type}". '
                f'Allowed types are {INCOHERENT_MODEL_TYPES}'
            )
            raise ValueError(msg)

        if self.mat is None:
            msg = 'material has to be specified for incoherent scattering'
            raise ValueError(msg)

        if self._wavelength is None:
            msg = 'wavelength has to be specified for incoherent scattering'
            raise ValueError(msg)

        if self.model_type == 'experimental':
            if self.model_data is None:
                msg = (
                    'model_data (n x 2 array of 2theta and intensity) has to be '
                    'specified for the experimental incoherent model'
                )
                raise ValueError(msg)
            # the measured data does not need the composition
            return

        if self.composition is None:
            msg = (
                f'no composition available for material {self.mat.name}. '
                'A Material_LeBail only knows its atoms when it is made '
                'from a Material or Material_Rietveld; otherwise pass '
                'the composition explicitly.'
            )
            raise ValueError(msg)

    @property
    def wavelength(self) -> float:
        return self._wavelength

    @property
    def tth(self) -> np.ndarray:
        return self._tth

    @tth.setter
    def tth(self, ttharray: np.ndarray | None):
        if ttharray is None:
            msg = 'tth has to be specified for incoherent scattering'
            raise ValueError(msg)
        self._tth = np.asarray(ttharray, dtype=np.float64)
        thr = np.radians(self._tth * 0.5)
        self._q = 4 * np.pi * np.sin(thr) / self.wavelength
        # S(Q) depends only on Q, so it is cached until tth changes
        self._sinc_cache = {}

        if self.model_type == 'experimental':
            tmin, tmax = self.model_data[0, 0], self.model_data[-1, 0]
            if self._tth.min() < tmin or self._tth.max() > tmax:
                msg = (
                    f'2theta range of the pattern for {self.mat.name} '
                    f'({self._tth.min():.3f}-{self._tth.max():.3f} deg) goes '
                    'beyond the experimental incoherent data '
                    f'({tmin:.3f}-{tmax:.3f} deg). The incoherent intensity '
                    'is zero outside the range of the data.'
                )
                warnings.warn(msg)

    @property
    def q(self) -> np.ndarray:
        return self._q

    @property
    def model_data(self) -> np.ndarray | None:
        return self._model_data

    @model_data.setter
    def model_data(self, data: np.ndarray | None):
        if data is None:
            self._model_data = None
            return

        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 2:
            msg = (
                'model_data for the experimental incoherent model has to be '
                f'an n x 2 array of 2theta and intensity, got shape {data.shape}'
            )
            raise ValueError(msg)

        # np.interp needs increasing 2theta
        self._model_data = data[np.argsort(data[:, 0])]

    @property
    def composition(self) -> dict[str, float]:
        if self._composition is not None:
            return self._composition
        return get_composition(self.mat)

    @property
    def num_atoms(self) -> float:
        return sum(self.composition.values())

    def incoherent_scattering_factor(self, element: str) -> np.ndarray:
        """S(Q) of one element on the current Q grid"""
        if element not in self._sinc_cache:
            q = np.clip(self.q, 0.0, Q_MAX_COMPTON_TABLE)
            self._sinc_cache[element] = calculate_incoherent_scattering_factor(
                element, q
            )
        return self._sinc_cache[element]

    @property
    def intensity_per_cell(self) -> np.ndarray:
        """sum_j n_j S_j(Q) in electron units per unit cell"""
        res = np.zeros_like(self.q)
        for elem, nat in self.composition.items():
            res += nat * self.incoherent_scattering_factor(elem)
        return res

    @property
    def intensity_per_atom(self) -> np.ndarray:
        """incoherent scattering per atom in electron units"""
        return self.intensity_per_cell / self.num_atoms

    @property
    def incoherent_lineout(self) -> np.ndarray:
        """incoherent scattering in the units of the TDS lineout.

        the volume is read from the material on every call, so refined
        lattice parameters are picked up. V and lambda are both converted
        to Angstrom units.

        for the experimental model type this is the measured intensity
        interpolated onto the current tth and multiplied by scale.
        """
        if self.model_type == 'experimental':
            return self.scale * np.interp(
                self.tth,
                self.model_data[:, 0],
                self.model_data[:, 1],
                left=0.0,
                right=0.0,
            )

        vol = get_volume(self.mat) * 1e3  # nm^3 --> A^3
        pre = (vol / self.wavelength**3) * SUM_RULE_FACTOR
        return pre * self.intensity_per_cell


class Incoherent:
    '''
    >> @DETAILS:    wrapper around Incoherent_material that builds one model
                    for every phase and wavelength, in the same layout as the
                    TDS class (incoherent_models[phase][wavelength]). Works with both
                    Phases_Rietveld and Phases_LeBail.

    Attributes
    ----------
    phases : Phases_Rietveld or Phases_LeBail

    tth : numpy.ndarray
        2theta values in degrees

    composition : dict, optional
        phase name --> {element symbol: atoms per unit cell}. Overrides the
        composition from the material for the phases listed.

    model_type : dict, optional
        phase name --> "computed" or "experimental". Phases not listed use
        "computed".

    model_data : dict, optional
        phase name --> n x 2 array of 2theta (degrees) and intensity, for
        the phases with the "experimental" model type. The same data is used
        for every wavelength.

    scale : dict, optional
        phase name --> scale factor of the experimental data. Phases not
        listed use 1. In WPPF it is the refinable parameter
        <phase>_incoherent_scale.
    '''

    def __init__(
        self,
        phases: Phases_Rietveld | Phases_LeBail | None = None,
        tth: np.ndarray | None = None,
        composition: dict[str, dict[str, float]] | None = None,
        model_type: dict[str, str] | None = None,
        model_data: dict[str, np.ndarray] | None = None,
        scale: dict[str, float] | None = None,
    ):
        self.tth = tth
        self.composition = {} if composition is None else composition
        self.model_type = {} if model_type is None else model_type
        self.model_data = {} if model_data is None else model_data
        self.scale = {} if scale is None else scale
        self.incoherent_models = {}
        self.phases = phases

    @property
    def phases(self) -> Phases_Rietveld | Phases_LeBail:
        return self._phases

    @phases.setter
    def phases(self, phases: Phases_Rietveld | Phases_LeBail | None):
        if not isinstance(phases, (Phases_Rietveld, Phases_LeBail)):
            msg = 'input phase as Phases_Rietveld or Phases_LeBail class'
            raise ValueError(msg)
        self._phases = phases

        self.incoherent_models = {}
        for pname in self.phases:
            for wavn, lam in self.phases.wavelength.items():
                mat = self.phases._get_phase(pname, wavn)
                self.incoherent_models.setdefault(pname, {})
                self.incoherent_models[pname][wavn] = Incoherent_material(
                    material=mat,
                    wavelength=10 * lam[0].getVal("nm"),
                    tth=self.tth,
                    composition=self.composition.get(pname),
                    model_type=self.model_type.get(pname, 'computed'),
                    model_data=self.model_data.get(pname),
                    scale=self.scale.get(pname, 1.0),
                )
