"""Reconstruct a MechVDE fixture from its counts, registered field of view and orientation seeds."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np

from hexrd.hedm.grainmap import nfutil


HERE = Path(__file__).resolve().parent


class Reconstruction(TypedDict):
    predicted: np.ndarray
    confidence: np.ndarray
    raw_scores: np.ndarray
    candidate_ids: np.ndarray
    first_center_mm: np.ndarray
    voxel_spacing_mm: np.ndarray


def reconstruct(scan: Path, work: Path, *, reverse_frames: bool = False) -> Reconstruction:
    config = json.loads((HERE / 'provenance.json').read_text())['near_field']
    grid = config['reconstruction']
    with np.load(scan) as data:
        counts, edges, low = data['counts'], data['omega_edges_deg'], data['lower_mm']
        ids, rotations = data['ids'][::-1], data['exp_maps'][::-1]
    trials = np.vstack([grid['absent_candidate_exp_map'], rotations])
    ids = np.r_[grid['absent_candidate_id'], ids]
    seeds = work / 'orientations.out'
    np.savetxt(seeds, np.column_stack([ids, np.ones(len(ids)), np.zeros(len(ids)), trials]))
    np.testing.assert_allclose(np.diff(edges), np.diff(edges)[0], rtol=0, atol=1e-12)
    experiment, labels = nfutil.gen_trial_exp_data(
        seeds, HERE / 'near_instrument.yml', HERE.parent / 'materials/materials_variants.h5',
        config['phase'], None, .5, 1., 0., 1., [(edges[0], edges[-1])], len(counts), np.zeros(2),
    )
    step = grid['voxel_spacing_mm']
    shape = tuple(grid['shape_xyz'])
    offsets = np.indices(shape).reshape(3, -1).T - (grid['padding_voxels'] - .5)
    xyz = low + offsets * step
    images = (counts[::-1] if reverse_frames else counts) > 0
    raw = nfutil.test_orientations(np.packbits(images, axis=2), experiment, xyz, nfutil.ProcessController())
    predicted, peak = nfutil.process_raw_confidence(raw, shape, labels, min_thresh=grid['min_confidence'])
    return dict(predicted=predicted, confidence=peak, raw_scores=raw, candidate_ids=labels,
                first_center_mm=xyz[0], voxel_spacing_mm=np.asarray(step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', type=Path, help='near_nominal.npz, near_holdout.npz, near_refined.npz or near_saturated.npz')
    parser.add_argument('output', type=Path, help='reconstructed labels and confidence (.npz)')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        np.savez_compressed(args.output, **reconstruct(args.scan, Path(directory)))
