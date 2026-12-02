"""Render a known BCC tantalum grain onto two panels using NumPy and SciPy."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy import constants
from scipy.spatial.transform import Rotation
import yaml


HERE = Path(__file__).resolve().parent
# Rotation vector, sample-frame centroid in mm, and inverse stretch in Mandel order.
STATES = {
    'first': np.array([.31, -.22, .41, .11, -.14, .09, 1.002, .9985, 1.0011, .0009, -.0012, .0008]),
    'second': np.array([-.27, .41, -.18, -.085, .16, -.08, .9981, 1.0016, .9992, -.0007, .0006, -.0013]),
}
LATTICE = 3.3013  # Angstrom, tests/data/materials/materials_variants.h5, Ta
DMIN = .86
EDGES = np.linspace(0., 180., 361)


def diffraction(instrument: dict, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2 b·g + wavelength |g|² = 0 for both rotation angles of each HKL."""
    limit = int(LATTICE / DMIN)
    hkls = np.indices((2 * limit + 1,) * 3).reshape(3, -1).T - limit
    norm = np.linalg.norm(hkls, axis=1)
    hkls = hkls[(hkls.sum(axis=1) % 2 == 0) & (norm > 0) & (norm <= LATTICE / DMIN)]
    xx, yy, zz, yz, xz, xy = truth[6:] / [1., 1., 1., np.sqrt(2), np.sqrt(2), np.sqrt(2)]
    vinv = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    g = Rotation.from_rotvec(truth[:3]).apply(hkls / LATTICE) @ vinv.T
    geom = instrument['beam']
    az, polar = np.radians([geom['vector']['azimuth'], geom['vector']['polar_angle']])
    beam = -np.array([np.sin(polar)*np.cos(az), np.cos(polar), np.sin(polar)*np.sin(az)])
    wavelength = constants.h * constants.c / constants.e * 1e7 / geom['energy']
    stage = instrument['oscillation_stage']
    tilt = Rotation.from_euler('x', stage['chi'])
    bx, by, bz = tilt.inv().apply(beam)
    gx, gy, gz = g.T
    a, b = bx*gx + bz*gz, bx*gz - bz*gx
    c = -.5 * wavelength * (g * g).sum(axis=1) - by*gy
    allowed = np.abs(c) < np.hypot(a, b)
    phi = np.arctan2(b[allowed], a[allowed])
    delta = np.arccos(c[allowed] / np.hypot(a, b)[allowed])
    omega = np.concatenate([phi - delta, phi + delta]) % (2*np.pi)
    keep = (omega >= np.radians(EDGES[0])) & (omega < np.radians(EDGES[-1]))
    omega = omega[keep]
    rotations = tilt * Rotation.from_euler('y', omega[:, None])
    rays = beam + wavelength * rotations.apply(np.tile(g[allowed], (2, 1))[keep])
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1., rtol=0, atol=1e-14)
    sources = stage['translation'] + rotations.apply(truth[3:6])
    return np.degrees(omega), rays, sources


def render(panel: dict, omega: np.ndarray, rays: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, int]:
    """Intersect rays with the physical plane and sample finite-width spots at pixel centers."""
    frame = Rotation.from_rotvec(panel['transform']['tilt']).as_matrix()
    center = np.array(panel['transform']['translation'])
    distance = ((center - sources) @ frame[:, 2]) / (rays @ frame[:, 2])
    x, y = ((sources + distance[:, None] * rays - center) @ frame)[:, :2].T
    pixels = panel['pixels']
    rows, cols = pixels['rows'], pixels['columns']
    dy, dx = pixels['size']
    centers = np.column_stack([(omega-EDGES[0])/(EDGES[1]-EDGES[0]) - .5,
                               (rows-1)/2 - y/dy, (cols-1)/2 + x/dx])
    counts = np.zeros((len(EDGES)-1, rows, cols), dtype=np.uint16)
    inside = (distance > 0) & ((centers >= -.5) & (centers < np.array(counts.shape)-.5)).all(axis=1)
    for spot in centers[inside]:
        lo = np.maximum(np.floor(spot).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(spot).astype(int) + 3, counts.shape)
        window = tuple(slice(i, j) for i, j in zip(lo, hi, strict=True))
        indices = np.indices(hi-lo) + (lo-spot)[:, None, None, None]
        squared = np.sum((indices / np.array([.62, .72, .72])[:, None, None, None]) ** 2, axis=0)
        counts[window] += np.rint(2500*np.exp(-.5*squared)).astype(np.uint16)
    return counts, int(inside.sum())


def generate(directory: Path, state: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    instrument = yaml.safe_load((HERE/'far_instrument.yml').read_text())
    truth = STATES[state]
    np.savetxt(directory / 'truth.txt', truth[None], fmt='%.8g',
               header='exp_map[3] centroid_mm[3] inv_stretch_Mandel[11 22 33 23 13 12]')
    omega, rays, sources = diffraction(instrument, truth)
    for name, panel in instrument['detectors'].items():
        image, nspots = render(panel, omega, rays, sources)
        f, row, col = np.nonzero(image)
        cuts = np.searchsorted(f, np.arange(len(image)+1))
        with h5py.File(directory / f'{name}.fch5', 'w') as archive:
            archive.attrs['HEXRD_FRAMECACHE_VERSION'] = 1
            archive['shape'], archive['nframes'], archive['dtype'] = image.shape[1:], len(image), b'uint16'
            archive['metadata/omega'] = np.column_stack([EDGES[:-1], EDGES[1:]])
            archive['frame_ids'] = np.column_stack([cuts[:-1], cuts[1:]]).ravel().astype(np.uint64)
            archive.create_dataset('indices', data=np.column_stack([row, col]).astype(np.uint16), compression='gzip')
            archive.create_dataset('data', data=image[f, row, col].reshape(-1, 1), compression='gzip')
        print(f'{name}: {nspots} illuminated reflections')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--state', choices=STATES, default='first')
    args = parser.parse_args()
    generate(args.directory, args.state)
