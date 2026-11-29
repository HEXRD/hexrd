"""Near-field detector geometry and trial orientations for grain reconstruction."""
from collections.abc import Callable, Sequence
from contextlib import nullcontext
import logging
from pathlib import Path

import h5py
import numpy as np
from pydantic import SkipValidation
from pydantic.dataclasses import dataclass
import yaml

from hexrd.core import constants, instrument, material, rotations, valunits
from hexrd.core.distortion.distortionabc import DistortionABC
from hexrd.core.material.crystallography import PlaneData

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

    Use experiment.source_rows[i] to find the input grain for trial i. The
    second return value preserves the historical gen_trial_exp_data ID order
    and length, including at misorientation bounds wider than one step.
    Completeness and chi-squared thresholds are strict. Angular inputs use degrees.
    """
    logger.info('Loading Grain Data...')
    grains = np.loadtxt(grain_out_file, ndmin=2)
    selected = np.flatnonzero((grains[:, 1] > comp_thresh) & (grains[:, 2] < chi2_thresh))
    bound = misorientation_bnd * np.pi / 180.0
    spacing = misorientation_spacing * np.pi / 180.0
    points = np.arange(-bound, bound + spacing * 0.999, spacing)
    offsets = np.column_stack([axis.ravel() for axis in np.meshgrid(points, points, points)])
    exp_maps = (offsets + grains[selected, 3:6][:, None, :]).reshape(-1, 3)

    logger.info('Loading Instrument Data...')
    instr = load_instrument(det_file)
    panel = next(iter(instr.detectors.values()))
    start, stop = ome_range_deg[0][:2]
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
    )
    steps = int(misorientation_bnd / misorientation_spacing)
    return experiment, np.tile(selected, 27 * steps) if steps else selected
