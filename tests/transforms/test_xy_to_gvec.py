"""Input shapes for the inverse HEDM detector projection."""

from typing import NamedTuple

import numpy as np
import pytest

from hexrd.core.transforms.xfcapi import xy_to_gvec


class ProjectionInputs(NamedTuple):
    xy_d: np.ndarray
    rmat_d: np.ndarray
    rmat_s: np.ndarray
    tvec_d: np.ndarray
    tvec_s: np.ndarray
    tvec_c: np.ndarray


@pytest.fixture(scope='module')
def geometry() -> ProjectionInputs:
    return ProjectionInputs(
        xy_d=np.array([[0.57735027, 0.57735028], [0.57735027, -0.57735027],
                       [0.57735027, -0.57735028], [0.57735028, 0.57735027]]),
        rmat_d=np.eye(3),
        rmat_s=np.array([[0.73506994, 0., -0.67799129], [-0., 1., -0.],
                         [0.67799129, 0., 0.73506994]]),
        tvec_d=np.array([0., 1.5, -5.]), tvec_s=np.zeros(3), tvec_c=np.full(3, -0.25),
    )


def test_correct_xy_to_gvec(geometry: ProjectionInputs) -> None:
    (tth, eta), vectors = xy_to_gvec(*geometry)
    assert tth.shape == eta.shape == (4,)
    assert vectors.shape == (4, 3)


@pytest.mark.parametrize('key', ['rmat_d', 'rmat_s'])
@pytest.mark.parametrize('invalid', [np.r_[0., 0., 1.], np.zeros((3, 3, 3)), np.eye(4)],
                         ids=['one_axis', 'three_axes', 'wrong_size'])
def test_incorrect_rotation(geometry: ProjectionInputs, key: str, invalid: np.ndarray) -> None:
    with pytest.raises(ValueError):
        xy_to_gvec(*geometry._replace(**{key: invalid}))


@pytest.mark.parametrize('key', ['tvec_d', 'tvec_s', 'tvec_c'])
@pytest.mark.parametrize('invalid', [np.eye(3), np.r_[0., 1.]], ids=['matrix', 'wrong_length'])
def test_incorrect_translation(geometry: ProjectionInputs, key: str, invalid: np.ndarray) -> None:
    with pytest.raises(ValueError):
        xy_to_gvec(*geometry._replace(**{key: invalid}))
