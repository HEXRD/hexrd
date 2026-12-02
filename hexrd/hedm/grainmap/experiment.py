"""Near-field detector geometry and trial orientations for grain reconstruction."""
from collections.abc import Callable, Sequence
from contextlib import nullcontext
import logging
from pathlib import Path

import h5py
import numpy as np
from pydantic import Field, SkipValidation
from pydantic.dataclasses import dataclass
import yaml

from hexrd.core import constants, instrument, material, rotations, valunits
from hexrd.core.distortion.distortionabc import DistortionABC
from hexrd.core.material.crystallography import PlaneData
from hexrd.hedm.grain_data import _grain_ids

logger = logging.getLogger(__name__)


@dataclass(eq=False, config={'arbitrary_types_allowed': True})
class NearFieldExperiment:
    """Inputs to near-field reconstruction. Detector lengths use mm, angles use radians."""

    n_grains: int
    rMat_c: np.ndarray
    exp_maps: np.ndarray
    source_rows: np.ndarray  # Far-field input row of each trial in exp_maps.
    plane_data: PlaneData
    detector_params: np.ndarray
    pixel_size: tuple[float, float]
    ome_range: list[tuple[float, float]]
    ome_period: tuple[float, float]
    x_col_edges: np.ndarray
    y_row_edges: np.ndarray
    ome_edges: np.ndarray
    ncols: int
    nrows: int
    nframes: int
    rMat_d: np.ndarray
    tVec_d: np.ndarray
    chi: float
    tVec_s: np.ndarray
    distortion: SkipValidation[DistortionABC | tuple[Callable[..., np.ndarray], object] | None]
    panel_dims: list[tuple[float, float]]
    base: np.ndarray
    inv_deltas: np.ndarray
    clip_vals: np.ndarray
    bsp: SkipValidation[Sequence[float] | np.ndarray]
    beam_vector: np.ndarray = Field(default_factory=lambda: constants.beam_vec.copy())
    eta_vector: np.ndarray = Field(default_factory=lambda: constants.eta_vec.copy())


def load_instrument(yml: str | Path) -> instrument.HEDMInstrument:
    with open(yml) as stream:
        return instrument.HEDMInstrument(instrument_config=yaml.load(stream, Loader=yaml.FullLoader))


def load_near_field_experiment(
    grain_out_file: str | Path, det_file: str | Path, mat_file: str | Path | h5py.Group,
    mat_name: str, max_tth: float | None, comp_thresh: float, chi2_thresh: float,
    misorientation_bnd: float, misorientation_spacing: float,
    ome_range_deg: Sequence[Sequence[float]] | np.ndarray, nframes: int,
    beam_stop_parms: Sequence[float] | np.ndarray,
) -> tuple[NearFieldExperiment, np.ndarray]:
    """Load trial orientations, detector geometry, and the selected crystal phase.

    Use experiment.source_rows[i] for the input row of trial i. The second
    return value gives the corresponding grain ID from column zero of grains.out.
    Completeness and chi-squared thresholds are strict. Angular inputs use degrees.
    Trial offsets are whole spacing steps on each exponential-map axis within the bound, including zero.
    """
    logger.info('Loading Grain Data...')
    grains = np.loadtxt(grain_out_file, ndmin=2)
    if grains.shape[1] < 6:
        raise ValueError('Near-field seed tables require at least six columns')
    selected = np.flatnonzero((grains[:, 1] > comp_thresh) & (grains[:, 2] < chi2_thresh))
    if not np.isfinite(grains[selected, 3:6]).all():
        raise ValueError('Selected grain orientations must be finite')
    ids = _grain_ids(grains[selected, 0])
    if not len(ids):
        raise ValueError('No input grains satisfy the near-field selection thresholds')
    if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ValueError('Selected grains must have unique, nonnegative integer IDs')
    if not np.isfinite([misorientation_bnd, misorientation_spacing]).all() or misorientation_bnd < 0 or misorientation_spacing <= 0:
        raise ValueError('Misorientation bound must be nonnegative and spacing must be positive')
    spacing = misorientation_spacing * np.pi / 180.0
    steps = int(np.floor(np.nextafter(misorientation_bnd / misorientation_spacing, np.inf)))
    points = np.arange(-steps, steps + 1) * spacing
    offsets = np.column_stack([axis.ravel() for axis in np.meshgrid(points, points, points)])
    exp_maps = (offsets + grains[selected, 3:6][:, None, :]).reshape(-1, 3)

    logger.info('Loading Instrument Data...')
    instr = load_instrument(det_file)
    if len(instr.detectors) != 1:
        raise ValueError('Near-field reconstruction requires one detector per image stack')
    panel = next(iter(instr.detectors.values()))
    if panel.detector_type != 'planar':
        raise ValueError('Near-field reconstruction requires a planar detector')
    if np.shape(ome_range_deg) != (1, 2) or not np.isfinite(ome_range_deg).all() or nframes < 1:
        raise ValueError('Near-field reconstruction requires one finite omega range and a positive frame count')
    start, stop = ome_range_deg[0]
    if np.shape(beam_stop_parms) != (2,) or not np.isfinite(beam_stop_parms).all() or beam_stop_parms[1] < 0:
        raise ValueError('Beam stop requires a finite center and nonnegative height in mm')
    if not 0 < stop - start <= 360:
        raise ValueError('Near-field omega range must increase by at most one turn')
    ome_range = [(start * np.pi / 180.0, stop * np.pi / 180.0)]
    ome_period = (ome_range[0][0], (start + 360.0) * np.pi / 180.0)
    step = (stop - start) / nframes * np.pi / 180.0
    ome_edges = np.arange(nframes + 1) * step + ome_range[0][0]
    x_edges, y_edges = panel.col_edge_vec, panel.row_edge_vec
    axes = (x_edges, y_edges, ome_edges)

    logger.info('Loading Materials Data...')
    cutoff = instrument.max_tth(instr) if max_tth is None else np.radians(max_tth)
    energy = valunits.valWUnit('beam_energy', 'energy', instr.beam_energy, 'keV')
    wavelength = constants.keVToAngstrom(energy.getVal('keV'))
    dmin = valunits.valWUnit('dmin', 'length', 0.5 * wavelength / np.sin(0.5 * cutoff), 'angstrom')
    with (nullcontext(mat_file) if isinstance(mat_file, h5py.Group) else h5py.File(mat_file)) as phases:
        if mat_name not in phases:
            raise KeyError(mat_name)
        plane_data = material.Material(mat_name, material_file=phases, dmin=dmin, kev=energy).planeData
    plane_data.tThMax = np.amax(cutoff)

    logger.info('Final Assembly...')
    experiment = NearFieldExperiment(
        n_grains=len(exp_maps), exp_maps=exp_maps, source_rows=np.repeat(selected, len(offsets)),
        rMat_c=rotations.rotMatOfExpMap(exp_maps.T),
        plane_data=plane_data, rMat_d=panel.rmat, tVec_d=panel.tvec,
        chi=instr.chi, tVec_s=instr.tvec, distortion=panel.distortion,
        detector_params=np.hstack((rotations.angles_from_rmat_xyz(panel.rmat),
                                   panel.tvec, instr.chi, instr.tvec)),
        pixel_size=(panel.pixel_size_row, panel.pixel_size_col),
        panel_dims=[tuple(panel.corner_ll), tuple(panel.corner_ur)],
        x_col_edges=x_edges, y_row_edges=y_edges, ncols=panel.cols, nrows=panel.rows,
        ome_edges=ome_edges, ome_period=ome_period, ome_range=ome_range, nframes=nframes,
        base=np.array([axis[0] for axis in axes]),
        inv_deltas=1.0 / np.array([axis[1] - axis[0] for axis in axes]),
        clip_vals=np.array([panel.cols, panel.rows]), bsp=beam_stop_parms,
        beam_vector=instr.beam_vector, eta_vector=instr.eta_vector,
    )
    return experiment, np.repeat(ids, len(offsets))
