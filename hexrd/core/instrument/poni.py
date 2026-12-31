"""
Read and write pyFAI PONI files for HEXRD instruments.

A PONI file describes one planar detector, so an instrument maps to one
PONI file per panel. The conversion is exact: pixel centres land on the
same 3-D points in both programs, so 2theta and the azimuth (pyFAI chi ==
HEXRD eta) agree to machine precision. pyFAI older than 2026.9 has the same
2theta, but reports chi == -eta for the orientation 2 files HEXRD writes.

Conventions
-----------
HEXRD lab frame: X horizontal, Y up, Z toward the source. The beam travels
along ``bvec`` (default [0, 0, -1]), eta = 0 lies along ``evec`` (default
[1, 0, 0]) and the sample sits at the oscillation-stage translation
``tvec_s``. A panel pixel is at ``tvec + rmat @ [x, y, 0]`` with
``x = (j + 0.5) * px - W/2`` and ``y = H/2 - (i + 0.5) * py`` (row 0 at
+y); the panel normal ``rmat[:, 2]`` points at the sample.

pyFAI lab frame: axis 3 along the beam, axis 2 along the eta = 0
direction, axis 1 = axis 2 x axis 3. A pixel is at
``R(rot1, rot2, rot3) @ [p1 - poni1, p2 - poni2, dist]`` with
``R = R3 @ R2 @ R1`` (pyFAI ``Geometry.rotation_matrix``). PONI lengths
are in metres, HEXRD lengths in millimetres.

The pyFAI detector ``orientation`` (PONI version 2.1) says which way p1/p2
run over the image. Orientation 2 is exactly HEXRD's layout and
orientation 4 is HEXRD's layout rotated by 180 deg, so the same image
works in both programs. Orientations 3 (the default for old PONI files)
and 1 are mirror images of HEXRD's layout: no rotation can describe that,
so the HEXRD geometry is then exact for the image flipped up/down. HEXRD
writes orientation 2.

With B = [a1 a2 a3] (pyFAI axes in HEXRD lab coordinates) and A the fixed
matrix taking (p1, p2, p3) to (x, y, z):

    R_pyfai = B^T @ rmat @ A
    v = R_pyfai^T @ B^T @ (tvec - tvec_s)
    poni1 = H/2 - v[0],  poni2 = W/2 - v[1],  dist = v[2]

PONI files have no beam direction, eta direction, sample position or
panel name. HEXRD writes these to a ``# hexrd: {...}`` comment line, which
``read_poni`` returns as ``hexrd_metadata`` (pyFAI ignores comments).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from hexrd.core.constants import keVToAngstrom

from .hedm_instrument import (
    DetectorConfig,
    HEDMInstrument,
    InstrumentConfig,
    calc_angles_from_beam_vec,
    calc_beam_vec,
)

BVEC_DEFAULT = np.array([0.0, 0.0, -1.0])
EVEC_DEFAULT = np.array([1.0, 0.0, 0.0])
TVEC_S_DEFAULT = np.zeros(3)

METADATA_PREFIX = '# hexrd:'

# orientation -> (s1, s2) with p1 - H/2 = s1 * y and p2 - W/2 = s2 * x
_ORIENTATION_SIGNS = {1: (1, -1), 2: (1, 1), 3: (-1, 1), 4: (-1, -1)}

_GEOMETRY_KEYS = ('Distance', 'Poni1', 'Poni2', 'Rot1', 'Rot2', 'Rot3')


class PoniMetadata(TypedDict, total=False):
    """What HEXRD stores in the ``# hexrd:`` comment line."""

    panel: str
    instrument_id: str
    beam_azimuth: float
    beam_polar: float
    eta_vector: list[float]
    sample_tvec: list[float]
    chi: float


class PoniParameters(TypedDict):
    """Contents of a PONI file, in SI units."""

    Distance: float
    Poni1: float
    Poni2: float
    Rot1: float
    Rot2: float
    Rot3: float
    Wavelength: float | None
    pixel1: float
    pixel2: float
    max_shape: list[int] | None
    orientation: int
    Detector: NotRequired[str]
    hexrd_metadata: NotRequired[PoniMetadata]


class PanelGeometry(TypedDict):
    """HEXRD panel geometry, in mm."""

    tilt: NDArray[np.float64]
    tvec: NDArray[np.float64]
    rows: int
    cols: int
    pixel_size: list[float]
    image_flip: bool


def pyfai_rotation_matrix(rot1: float, rot2: float, rot3: float) -> NDArray[np.float64]:
    """Same matrix as pyFAI ``Geometry.rotation_matrix`` (R3 @ R2 @ R1)."""
    c1, s1 = np.cos(rot1), np.sin(rot1)
    c2, s2 = np.cos(rot2), np.sin(rot2)
    c3, s3 = np.cos(rot3), np.sin(rot3)
    r1 = np.array([[1.0, 0.0, 0.0], [0.0, c1, s1], [0.0, -s1, c1]])
    r2 = np.array([[c2, 0.0, -s2], [0.0, 1.0, 0.0], [s2, 0.0, c2]])
    r3 = np.array([[c3, -s3, 0.0], [s3, c3, 0.0], [0.0, 0.0, 1.0]])
    return r3 @ r2 @ r1


def pyfai_rotations_from_matrix(
    rmat: NDArray[np.float64],
) -> tuple[float, float, float]:
    """
    Inverse of ``pyfai_rotation_matrix``.

    The third row of R3 @ R2 @ R1 is [sin r2, -cos r2 sin r1, cos r1 cos r2]
    and its first column is cos r2 * [cos r3, sin r3, *], so atan2 gives
    every angle with its sign, also for large tilts.
    """
    r = np.asarray(rmat, dtype=float)
    cos_rot2 = np.hypot(r[0, 0], r[1, 0])
    rot2 = np.arctan2(r[2, 0], cos_rot2)
    if cos_rot2 < 1e-8:
        # gimbal lock: only rot1 -/+ rot3 is defined; put it all in rot1
        rot3 = 0.0
        rot1 = np.arctan2(r[0, 1] if r[2, 0] > 0 else -r[0, 1], r[1, 1])
    else:
        rot1 = np.arctan2(-r[2, 1], r[2, 2])
        rot3 = np.arctan2(r[1, 0], r[0, 0])
    return float(rot1), float(rot2), float(rot3)


def lab_to_pyfai_basis(
    bvec: NDArray[np.float64], evec: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Columns are the pyFAI lab axes (1, 2, 3) in HEXRD lab coordinates, so
    ``B.T @ v_hexrd = v_pyfai``. With this choice pyFAI chi == HEXRD eta.
    """
    a3 = np.asarray(bvec, dtype=float)
    a3 = a3 / np.linalg.norm(a3)
    e = np.asarray(evec, dtype=float)
    a2 = e - np.dot(e, a3) * a3
    if np.linalg.norm(a2) < 1e-8:
        raise ValueError('beam vector and eta vector are colinear')
    a2 = a2 / np.linalg.norm(a2)
    return np.column_stack([np.cross(a2, a3), a2, a3])


def _pixel_axes_matrix(orientation: int) -> tuple[NDArray[np.float64], bool]:
    """
    Return (A, needs_flip). A maps pyFAI (p1 - H/2, p2 - W/2, p3) onto HEXRD
    panel (x, y, z). needs_flip is True for the mirror orientations (1, 3);
    A then refers to the image flipped up/down.
    """
    if orientation not in _ORIENTATION_SIGNS:
        raise ValueError(f'unsupported pyFAI detector orientation {orientation}')
    s1, s2 = _ORIENTATION_SIGNS[orientation]
    needs_flip = s1 * s2 < 0
    if needs_flip:
        s1 = -s1
    a = np.array([[0.0, s2, 0.0], [s1, 0.0, 0.0], [0.0, 0.0, -1.0]])
    return a, needs_flip


def panel_to_poni(
    rmat: NDArray[np.float64],
    tvec: NDArray[np.float64],
    rows: int,
    cols: int,
    pixel_size: tuple[float, float],
    wavelength: float,
    bvec: NDArray[np.float64] = BVEC_DEFAULT,
    evec: NDArray[np.float64] = EVEC_DEFAULT,
    tvec_s: NDArray[np.float64] = TVEC_S_DEFAULT,
    orientation: int = 2,
) -> PoniParameters:
    """
    PONI parameters of one planar panel.

    pixel_size is (row, column) in mm as in HEXRD; wavelength is in metres.
    Returns a dict with the PONI keys (SI units) plus pixel1, pixel2,
    max_shape and orientation.
    """
    py, px = float(pixel_size[0]), float(pixel_size[1])
    b = lab_to_pyfai_basis(bvec, evec)
    a, _ = _pixel_axes_matrix(orientation)

    r_pyfai = b.T @ np.asarray(rmat, dtype=float) @ a
    v = r_pyfai.T @ b.T @ (np.asarray(tvec, float) - np.asarray(tvec_s, float))
    if v[2] <= 0:
        raise ValueError('panel normal points away from the sample')
    rot1, rot2, rot3 = pyfai_rotations_from_matrix(r_pyfai)
    return {
        'Distance': float(v[2]) * 1e-3,
        'Poni1': float(0.5 * rows * py - v[0]) * 1e-3,
        'Poni2': float(0.5 * cols * px - v[1]) * 1e-3,
        'Rot1': rot1,
        'Rot2': rot2,
        'Rot3': rot3,
        'Wavelength': float(wavelength),
        'pixel1': py * 1e-3,
        'pixel2': px * 1e-3,
        'max_shape': [int(rows), int(cols)],
        'orientation': int(orientation),
    }


def poni_to_panel(
    poni: PoniParameters,
    rows: int | None = None,
    cols: int | None = None,
    bvec: NDArray[np.float64] = BVEC_DEFAULT,
    evec: NDArray[np.float64] = EVEC_DEFAULT,
    tvec_s: NDArray[np.float64] = TVEC_S_DEFAULT,
) -> PanelGeometry:
    """
    HEXRD panel from a ``read_poni`` dict.

    rows/cols default to the PONI ``max_shape``, which pyFAI does not write
    for its named detectors (e.g. Pilatus1M).
    Returns dict(tilt, tvec [mm], rows, cols, pixel_size [mm], image_flip);
    image_flip is True when the geometry is for the image flipped up/down.
    """
    if rows is None or cols is None:
        if poni['max_shape'] is None:
            raise ValueError('PONI file has no max_shape; pass the rows and columns')
        rows, cols = poni['max_shape']

    py, px = poni['pixel1'] * 1e3, poni['pixel2'] * 1e3
    b = lab_to_pyfai_basis(bvec, evec)
    a, needs_flip = _pixel_axes_matrix(poni['orientation'])
    r_pyfai = pyfai_rotation_matrix(poni['Rot1'], poni['Rot2'], poni['Rot3'])

    rmat = b @ r_pyfai @ a.T
    v = np.array(
        [
            0.5 * rows * py - poni['Poni1'] * 1e3,
            0.5 * cols * px - poni['Poni2'] * 1e3,
            poni['Distance'] * 1e3,
        ]
    )
    return {
        'tilt': Rotation.from_matrix(rmat).as_rotvec(),
        'tvec': np.asarray(tvec_s, float) + b @ r_pyfai @ v,
        'rows': int(rows),
        'cols': int(cols),
        'pixel_size': [py, px],
        'image_flip': needs_flip,
    }


def read_poni(path: str | Path) -> PoniParameters:
    """
    Read a PONI file (versions 1, 2, 2.1 and 3).

    Returns Distance, Poni1, Poni2, Rot1, Rot2, Rot3, Wavelength (or None),
    pixel1, pixel2, max_shape (or None), orientation (3 when absent),
    Detector, and hexrd_metadata (a dict, empty for non-HEXRD files).
    """
    values: dict[str, float] = {}
    detector = 'Detector'
    orientation = 3
    max_shape: list[int] | None = None
    metadata: PoniMetadata = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(METADATA_PREFIX):
                metadata = json.loads(line[len(METADATA_PREFIX) :])
                continue
            if not line or line.startswith('#') or ':' not in line:
                continue
            key, val = (s.strip() for s in line.split(':', 1))
            klow = key.lower()
            if klow == 'detector_config':
                cfg = json.loads(val)
                for k in ('pixel1', 'pixel2'):
                    if cfg.get(k) is not None:
                        values[k] = float(cfg[k])
                # pyFAI treats orientation 0 (unspecified) as 3
                orientation = int(cfg.get('orientation') or 3)
                if cfg.get('max_shape') is not None:
                    max_shape = [int(x) for x in cfg['max_shape']]
            elif klow in ('pixelsize1', 'pixelsize2'):  # PONI version 1
                values['pixel' + klow[-1]] = float(val)
            elif klow == 'detector':
                detector = val
            elif key in (*_GEOMETRY_KEYS, 'Wavelength') and val.lower() != 'none':
                values[key] = float(val)
            elif klow == 'parallax' and val.lower() == 'true':  # PONI version 3
                warnings.warn(f'{Path(path).name}: parallax correction is not used')
    missing = [k for k in (*_GEOMETRY_KEYS, 'pixel1') if k not in values]
    if missing:
        raise ValueError(f'{path}: PONI file for {detector!r} is missing {missing}')
    if detector != 'Detector':
        warnings.warn(
            f"{Path(path).name}: pyFAI detector '{detector}' - only its "
            'pixel size and shape are used'
        )
    return {
        'Distance': values['Distance'],
        'Poni1': values['Poni1'],
        'Poni2': values['Poni2'],
        'Rot1': values['Rot1'],
        'Rot2': values['Rot2'],
        'Rot3': values['Rot3'],
        'Wavelength': values.get('Wavelength'),
        'pixel1': values['pixel1'],
        'pixel2': values.get('pixel2', values['pixel1']),
        'max_shape': max_shape,
        'orientation': orientation,
        'Detector': detector,
        'hexrd_metadata': metadata,
    }


def write_poni(
    path: str | Path,
    poni: PoniParameters,
    metadata: PoniMetadata | None = None,
) -> None:
    """Write a PONI version 2.1 file (pyFAI >= 2024.1)."""
    cfg = {
        'pixel1': poni['pixel1'],
        'pixel2': poni['pixel2'],
        'orientation': int(poni['orientation']),
        'max_shape': poni['max_shape'],
    }
    now = datetime.now().strftime('%a %b %d %H:%M:%S %Y')
    lines = [
        '# Nota: C-Order, 1 refers to the Y axis, 2 to the X axis',
        f'# Written by HEXRD on {now}',
    ]
    if metadata:
        lines.append(f'{METADATA_PREFIX} {json.dumps(metadata)}')
    lines += [
        'poni_version: 2.1',
        'Detector: Detector',
        f'Detector_config: {json.dumps(cfg)}',
        f'Distance: {float(poni["Distance"])!r}',
        f'Poni1: {float(poni["Poni1"])!r}',
        f'Poni2: {float(poni["Poni2"])!r}',
        f'Rot1: {float(poni["Rot1"])!r}',
        f'Rot2: {float(poni["Rot2"])!r}',
        f'Rot3: {float(poni["Rot3"])!r}',
    ]
    if poni['Wavelength'] is not None:
        lines.append(f'Wavelength: {float(poni["Wavelength"])!r}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_instrument_poni(
    instr: HEDMInstrument, path: str | Path, orientation: int = 2
) -> list[Path]:
    """
    Write PONI files for the planar panels of an HEDMInstrument.

    If ``path`` ends in .poni the instrument must have one planar panel and
    that file is written; otherwise ``path`` is a directory and
    ``<panel name>.poni`` is written there for every planar panel.
    Distortion, a finite source distance, an energy correction and non-planar
    panels cannot be stored and give a warning. Returns the written paths.
    """
    path = Path(path)
    panels = {}
    for name, panel in instr.detectors.items():
        if panel.detector_type != 'planar':
            warnings.warn(f'{name}: {panel.detector_type} panel skipped')
            continue
        if panel.distortion is not None:
            warnings.warn(f'{name}: distortion is not stored in the PONI file')
        panels[name] = panel
    if np.isfinite(instr.source_distance or np.inf):
        warnings.warn('the finite source distance is not stored in PONI files')
    if instr.energy_correction is not None:
        warnings.warn('the energy correction is not stored in PONI files')

    if path.suffix.lower() == '.poni':
        if len(panels) != 1:
            raise ValueError(
                'a single .poni file needs an instrument with one planar '
                f'panel; this one has {len(panels)}'
            )
        targets = {name: path for name in panels}
    else:
        path.mkdir(parents=True, exist_ok=True)
        targets = {name: path / f'{name}.poni' for name in panels}

    wavelength = keVToAngstrom(instr.beam_energy) * 1e-10
    azim, polar = calc_angles_from_beam_vec(instr.beam_vector)
    for name, panel in panels.items():
        poni = panel_to_poni(
            panel.rmat,
            panel.tvec,
            panel.rows,
            panel.cols,
            (panel.pixel_size_row, panel.pixel_size_col),
            wavelength,
            bvec=instr.beam_vector,
            evec=instr.eta_vector,
            tvec_s=instr.tvec,
            orientation=orientation,
        )
        metadata: PoniMetadata = {
            'panel': name,
            'instrument_id': instr.id,
            'beam_azimuth': azim,
            'beam_polar': polar,
            'eta_vector': np.asarray(instr.eta_vector, float).tolist(),
            'sample_tvec': np.asarray(instr.tvec, float).tolist(),
            'chi': float(instr.chi),
        }
        write_poni(targets[name], poni, metadata)
    return list(targets.values())


def poni_files_to_config(
    paths: Sequence[str | Path],
    beam_azimuth: float | None = None,
    beam_polar: float | None = None,
    energy: float | None = None,
    shapes: dict[str, tuple[int, int]] | None = None,
    eta_vector: NDArray[np.float64] | None = None,
) -> InstrumentConfig:
    """
    HEXRD instrument config dict from PONI files, one panel per file.

    Panel names are the ``panel`` stored by HEXRD, else the file stem. Beam
    angles (degrees), eta vector and sample position default to the values
    HEXRD stored in the first file, else to HEXRD's defaults. ``energy``
    (keV) is used when no file has a wavelength. ``shapes`` maps file paths
    (str) to (rows, cols) for files without max_shape.

    An instrument config cannot hold the eta vector, so a non-default one
    must also be passed to ``HEDMInstrument``.

    Files with the mirror orientations 1 or 3 (all old PONI files) give a
    warning: their geometry is exact for the image flipped up/down.
    """
    ponis = {str(p): read_poni(p) for p in paths}
    meta = next(iter(ponis.values()))['hexrd_metadata']
    if beam_azimuth is None:
        beam_azimuth = meta.get('beam_azimuth', 90.0)
    if beam_polar is None:
        beam_polar = meta.get('beam_polar', 90.0)
    if eta_vector is None:
        eta_vector = np.asarray(meta.get('eta_vector', EVEC_DEFAULT), float)
    tvec_s = np.asarray(meta.get('sample_tvec', [0.0, 0.0, 0.0]), float)
    bvec = calc_beam_vec(beam_azimuth, beam_polar)
    shapes = shapes or {}

    detectors: dict[str, DetectorConfig] = {}
    wavelengths = []
    for key, poni in ponis.items():
        name = poni['hexrd_metadata'].get('panel', Path(key).stem)
        base, n = name, 1
        while name in detectors:
            name = f'{base}_{n}'
            n += 1
        rows, cols = shapes.get(key, (None, None))
        pan = poni_to_panel(poni, rows, cols, bvec=bvec, evec=eta_vector, tvec_s=tvec_s)
        if pan['image_flip']:
            warnings.warn(
                f"{name}: PONI detector orientation {poni['orientation']} is a "
                "mirror image of HEXRD's pixel layout; the geometry is exact "
                'for the image flipped up/down'
            )
        if poni['Wavelength']:
            wavelengths.append(poni['Wavelength'])
        detectors[name] = {
            'detector_type': 'planar',
            'pixels': {
                'rows': pan['rows'],
                'columns': pan['cols'],
                'size': pan['pixel_size'],
            },
            'transform': {
                'tilt': pan['tilt'].tolist(),
                'translation': pan['tvec'].tolist(),
            },
        }

    if wavelengths:
        if np.ptp(wavelengths) > 1e-6 * np.mean(wavelengths):
            warnings.warn(f'PONI wavelengths differ {wavelengths}; using the mean')
        energy = keVToAngstrom(float(np.mean(wavelengths)) * 1e10)
    elif energy is None:
        raise ValueError('the PONI files have no wavelength; pass energy')

    config: InstrumentConfig = {
        'id': meta.get('instrument_id', 'instrument'),
        'beam': {
            'energy': float(energy),
            'vector': {
                'azimuth': float(beam_azimuth),
                'polar_angle': float(beam_polar),
            },
        },
        'oscillation_stage': {
            'chi': float(meta.get('chi', 0.0)),
            'translation': tvec_s.tolist(),
        },
        'detectors': detectors,
    }
    return config
