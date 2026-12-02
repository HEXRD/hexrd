"""Reconstruct detector counts and compare with the specimen supplied to each forward model."""
from itertools import combinations
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from scipy.linalg import logm
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from hexrd.hedm import find_orientations as indexing, fitgrains, grain_data
from hexrd.hedm.experiment import HedmExperiment
from hexrd.hedm.grainmap import nfutil


DATA = Path(__file__).resolve().parents[1] / 'data/hedm_synthetic'
MATERIALS = DATA.parent / 'materials/materials_variants.h5'


def reconstruct_near(case: str, work: Path, *, reverse_frames: bool = False) -> tuple[np.ndarray, ...]:
    scan = DATA / f'near_{case}.npz'
    reconstruct = run_path(str(DATA / 'reconstruct_near_field.py'))['reconstruct']
    result = reconstruct(scan, work, reverse_frames=reverse_frames)
    predicted, peak = result['predicted'], result['confidence']
    raw, labels = result['raw_scores'], result['candidate_ids']
    reordered, _ = nfutil.process_raw_confidence(raw[::-1], predicted.shape, labels[::-1], min_thresh=.75)
    np.testing.assert_array_equal(predicted, reordered)
    with np.load(scan) as data:
        mesh = data['mesh_ids']
    truth = np.full(predicted.shape, -1)
    truth[2:-2, 2:-2, 2:-2] = mesh.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
    return truth, predicted, peak, raw, labels


def interface_faces(volume: np.ndarray, grain_a: int, grain_b: int) -> np.ndarray:
    """Centers of voxel faces shared by the specified grain pair, in grid units."""
    centers = []
    for axis in range(volume.ndim):
        view = np.moveaxis(volume, axis, 0)
        left, right = view[:-1], view[1:]
        interface = ((left == grain_a) & (right == grain_b)) | ((left == grain_b) & (right == grain_a))
        points = np.argwhere(np.moveaxis(interface, 0, axis)).astype(float)
        points[:, axis] += .5
        centers.append(points)
    return np.vstack(centers)


def boundary_distances(truth: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    for a, b in combinations(np.unique(truth[truth >= 0]), 2):
        expected, actual = interface_faces(truth, a, b), interface_faces(predicted, a, b)
        for output, source, target in zip(distances, (expected, actual), (actual, expected)):
            output.append(cKDTree(target).query(source)[0] if len(target) else np.full(len(source), np.inf))
    return np.concatenate(distances[0]), np.concatenate(distances[1])


@pytest.mark.parametrize('case,min_correct,max_wrong,max_void_labels,min_boundary_faces', [
    ('nominal', 165, 14, 96, 40), ('holdout', 162, 8, 85, 55),
    ('refined', 150, 2, 104, 38), ('saturated', 152, 2, 200, 24),
])
def test_near_field_mesh(case: str, min_correct: int, max_wrong: int, max_void_labels: int,
                         min_boundary_faces: int, tmp_path: Path) -> None:
    truth, predicted, peak, raw, ids = reconstruct_near(case, tmp_path)
    occupied = truth >= 0
    assert set(np.unique(predicted)) == {-1, 7, 19, 42}
    assert np.count_nonzero(occupied & (predicted == truth)) >= min_correct
    assert np.count_nonzero(occupied & (predicted >= 0) & (predicted != truth)) <= max_wrong
    assert np.count_nonzero(~occupied & (predicted >= 0)) <= max_void_labels
    wrong = np.argwhere(occupied & (predicted >= 0) & (predicted != truth))
    interfaces = np.vstack([interface_faces(truth, a, b) for a, b in combinations((7, 19, 42), 2)])
    assert np.all(cKDTree(interfaces).query(wrong)[0] <= .5)  # Half a 12 µm voxel from a true interface.
    distances, _ = boundary_distances(truth, predicted)
    assert np.count_nonzero(distances <= 1.) >= min_boundary_faces
    assert np.all(peak[predicted >= 0] > .75)
    if case == 'saturated':
        legacy, _ = nfutil.process_raw_confidence(raw, truth.shape, ids, .75, allow_ties=True)
        reversed_legacy, _ = nfutil.process_raw_confidence(raw[::-1], truth.shape, ids[::-1], .75, allow_ties=True)
        ambiguous = occupied & (legacy != reversed_legacy)
        assert np.count_nonzero(ambiguous) == 37
        assert np.all(predicted[ambiguous] == -1)


def test_near_field_rejects_incorrect_frame_order(tmp_path: Path) -> None:
    _, predicted, _, _, _ = reconstruct_near('holdout', tmp_path, reverse_frames=True)
    assert np.all(predicted == -1)


def misorientation(truth: Rotation, measured: Rotation) -> float:
    return float(np.degrees(((truth.inv() * measured) * Rotation.create_group('O')).magnitude().min()))


@pytest.mark.parametrize('state', ['first', 'second'])
def test_far_field_from_detector_counts(state: str, tmp_path: Path) -> None:
    source = DATA / f'far_{state}'
    config = yaml.safe_load((DATA / 'far_workflow.yml').read_text())
    config['working_dir'] = str(tmp_path)
    config['material']['definitions'] = str(MATERIALS)
    config['instrument'] = str(DATA / 'far_instrument.yml')
    for stream in config['image_series']['data']:
        stream['file'] = str(source / Path(stream['file']).name)
    path = tmp_path / 'study.yml'
    path.write_text(yaml.safe_dump(config))
    experiment = HedmExperiment(str(path))
    result = indexing.find_orientations(experiment, clean=True)
    assert result.grain_orientations.shape == (4, 1)
    indexing.write_results(result, experiment)
    seeds, _ = grain_data.load_grain_seeds(experiment, clean=True)
    assert seeds is not None
    fit = fitgrains.fit_grains(experiment, seeds, fitgrains.load_fit_material(experiment))
    assert isinstance(fit, list)
    grains = grain_data.write_results(fit, experiment)

    # Open the truth only after both workflows have completed.
    target = np.loadtxt(source / 'truth.txt')
    orientation = Rotation.from_rotvec(target[:3])
    indexed = Rotation.from_quat(result.grain_orientations[:, 0], scalar_first=True)
    assert misorientation(orientation, indexed) < .1  # degrees
    assert misorientation(orientation, Rotation.from_rotvec(grains.expmap[0])) < .02
    assert np.linalg.norm(grains.centroid[0] - target[3:6]) < .005  # mm
    xx, yy, zz, yz, xz, xy = target[6:] / [1., 1., 1., np.sqrt(2), np.sqrt(2), np.sqrt(2)]
    strain = -logm(np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))
    expected = strain[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    np.testing.assert_allclose(grains.ln_Vs[0], expected, rtol=0, atol=2e-4)
    assert grains.completeness[0] > .95 and np.isfinite(grains.chisq[0])
    for panel in ('left', 'right'):
        spots = np.loadtxt(Path(experiment.analysis_dir) / panel / 'spots_00000.out', ndmin=2)
        assert np.count_nonzero(spots[:, 0] >= 0) >= 12
