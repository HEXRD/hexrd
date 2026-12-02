"""Grain table initialization, rotation conventions, selection and file formats."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from hexrd.core.transforms import xfcapi
from hexrd.hedm.cli.fit_grains import GrainData
from hexrd.hedm.grain_data import grains_from_orientations


@pytest.fixture
def grains() -> GrainData:
    return GrainData(
        id=np.arange(3),
        completeness=np.array([0., 0.5, 1.]),
        chisq=np.array([2.1, 1.2, 0.1]),
        expmap=(np.pi / 2) * np.eye(3),
        centroid=np.eye(3),
        inv_Vs=np.tile([1., 1., 1., 0., 0., 0.], (3, 1)),
        ln_Vs=np.zeros((3, 6)),
    )


@pytest.mark.parametrize('count', [0, 1, 3])
def test_orientation_initialization_is_a_complete_grain_table(count: int) -> None:
    quaternions = np.tile([[1.0], [0.0], [0.0], [0.0]], (1, count))
    table = grains_from_orientations(quaternions)
    data = GrainData.from_array(table)
    assert table.shape == (count, 21) and data.num_grains == count
    np.testing.assert_array_equal(data.quaternions, quaternions.T)
    np.testing.assert_array_equal(data.id, np.arange(count))
    np.testing.assert_array_equal(data.inv_Vs, np.tile([1, 1, 1, 0, 0, 0], (count, 1)))


def test_orientation_seed_rejects_nonfinite_values(tmp_path) -> None:
    a, b = np.array([0x7ff8000000000001, 0xfff8000000000033], dtype=np.uint64).view(np.float64)
    quaternions = np.tile([[a, b, a, b], [-np.inf, np.inf, 0.1, -np.inf]], (5, 1))
    output = tmp_path / 'grains.out'
    with pytest.raises(ValueError, match='finite unit'):
        grains_from_orientations(quaternions.T, output)
    assert not output.exists()


@pytest.mark.parametrize('value', [1.5, np.nan, float(2**53)])
def test_float_grain_ids_cannot_be_silently_rounded(value):
    from hexrd.hedm.fitgrains import select_grains
    row = np.zeros((1, 21))
    row[0, 0] = value
    for read in (select_grains, GrainData.from_array):
        with pytest.raises(ValueError, match='integers'):
            read(row)


@pytest.mark.parametrize(('suffix', 'write', 'read'), [
    ('npz', GrainData.save, GrainData.load),
    ('out', GrainData.write_grains_out, GrainData.from_grains_out),
])
def test_grain_table_round_trip(
    tmp_path: Path, grains: GrainData, suffix: str,
    write: Callable[[GrainData, Path], None], read: Callable[[Path], GrainData],
) -> None:
    path = tmp_path / f'grains.{suffix}'
    write(grains, path)
    loaded = read(path)
    check = np.testing.assert_array_equal if suffix == 'npz' else np.testing.assert_allclose
    for name in ('id', 'completeness', 'chisq', 'expmap', 'centroid', 'inv_Vs', 'ln_Vs'):
        check(getattr(loaded, name), getattr(grains, name), err_msg=name)


def test_rotation_matrices(grains: GrainData) -> None:
    rotations = grains.rotation_matrices
    with pytest.raises(AttributeError):
        setattr(grains, 'expmap', np.zeros((3, 3)))
    assert grains.rotation_matrices is rotations
    expected = [
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    ]
    np.testing.assert_allclose(rotations, expected, atol=1e-8)


def test_exact_half_turns_survive_clustering_and_seeding() -> None:
    from hexrd.core import rotations
    matrices = np.stack([2 * np.outer(axis, axis) - np.eye(3) for axis in np.eye(3)])
    q = rotations.quatOfRotMat(matrices)
    symmetry = rotations.quatOfLaueGroup('Ci')
    means = np.column_stack([rotations.quatAverageCluster(np.tile(col[:, None], 2), symmetry).ravel() for col in q.T])
    result = GrainData.from_array(grains_from_orientations(means))
    np.testing.assert_allclose(result.rotation_matrices, matrices, atol=1e-15)


def test_near_identity_antipodes_preserve_small_rotation() -> None:
    q = np.array([1., 1e-10, -2e-10, 3e-10])
    seeds = grains_from_orientations(np.column_stack((q, -q)))
    np.testing.assert_allclose(seeds[:, 3:6], np.tile(2 * q[1:], (2, 1)), atol=1e-24, rtol=0)


def test_quaternions(grains: GrainData) -> None:
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    expected = np.column_stack((np.full(3, c), s * np.eye(3)))
    np.testing.assert_allclose(grains.quaternions, expected, atol=1e-8)


@pytest.mark.parametrize(('filters', 'ids'), [
    ({'min_completeness': 0.75}, [2]),
    ({'max_chisq': 1.5}, [1, 2]),
    ({'min_completeness': 0.75, 'max_chisq': 0.05}, []),
])
def test_select(grains: GrainData, filters: dict[str, float], ids: list[int]) -> None:
    np.testing.assert_array_equal(grains.select(**filters).id, ids)
