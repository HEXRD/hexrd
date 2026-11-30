"""Recorded geometries for HEDM indexing, rotation scans and detector projection."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hexrd.core.transforms import xfcapi


def recorded_cases(
    directory: Path, transform: Callable[..., Any], fields: tuple[str, ...]
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Replay the positional calls stored alongside each historical result."""
    records = np.load(directory / f'test_correct_{transform.__name__}.npy', allow_pickle=True)
    assert len(records) >= 40
    for record in records:
        yield record, transform(*(record[key] for key in fields))


_ANGLE_ARGS = ('angs', 'beam_vec', 'eta_vec', 'chi', 'rmat_c')


@pytest.mark.parametrize(('transform', 'fields'), [
    (xfcapi.angles_to_dvec, _ANGLE_ARGS),
    (xfcapi.angles_to_gvec, _ANGLE_ARGS),
    (xfcapi.gvec_to_xy, ('gvec_c', 'rmat_d', 'rmat_s', 'rmat_c',
                         'tvec_d', 'tvec_s', 'tvec_c', 'beam_vec')),
    (xfcapi.make_detector_rmat, ('tilt_angles',)),
    (xfcapi.make_rmat_of_expmap, ('expmap',)),
    (xfcapi.make_sample_rmat, ('chi', 'omega')),
    (xfcapi.quat_distance, ('q1', 'q2', 'q_sym')),
])
def test_recorded_transform(
    test_data_dir: Path, transform: Callable[..., Any], fields: tuple[str, ...]
) -> None:
    for i, (case, result) in enumerate(recorded_cases(test_data_dir, transform, fields)):
        # A ray that misses the detector has NaN coordinates.
        np.testing.assert_allclose(
            result, case['result'], rtol=1e-5, atol=1e-8,
            equal_nan=transform is xfcapi.gvec_to_xy, err_msg=f'case {i}',
        )


def test_recorded_beam_basis(test_data_dir: Path) -> None:
    for case, basis in recorded_cases(test_data_dir, xfcapi.make_beam_rmat, ('bvec_l', 'evec_l')):
        assert np.allclose(basis.T @ case['bvec_l'], [0, 0, -1])
        assert np.allclose((basis.T @ case['evec_l'])[1], 0)
        assert np.allclose(basis, case['result'])


def test_recorded_inverse_projection(test_data_dir: Path) -> None:
    fields = ('xy_det', 'rmat_d', 'rmat_s', 'tvec_d', 'tvec_s', 'tvec_c', 'rmat_b')
    for case, (angles, vectors) in recorded_cases(test_data_dir, xfcapi.xy_to_gvec, fields):
        assert np.allclose(angles, case['result'][0])
        assert np.allclose(vectors, case['result'][1])


def test_recorded_angular_ranges(test_data_dir: Path) -> None:
    fields = ('angs_list', 'start_angs', 'stop_angs', 'ccw')
    for case, selected in recorded_cases(test_data_dir, xfcapi.validate_angle_ranges, fields):
        np.testing.assert_array_equal(selected, case['result'])


@pytest.mark.parametrize('ccw', [True, False])
def test_union_of_scan_wedges(ccw: bool) -> None:
    angles = np.array([-np.pi / 2, 0., np.pi / 4, np.pi / 2, np.pi, np.nan])
    lower = np.array([0., np.pi])
    upper = lower + [np.pi / 4, np.pi / 2]
    start, stop = (lower, upper) if ccw else (upper, lower)
    np.testing.assert_array_equal(xfcapi.validate_angle_ranges(angles, start, stop, ccw),
                                  [True, True, True, False, True, False])
    # Coincident endpoints disable angular filtering, including for unmeasured angles.
    selected = xfcapi.validate_angle_ranges(angles, np.r_[start, 0.5], np.r_[stop, 0.5], ccw)
    np.testing.assert_array_equal(selected, np.ones_like(angles, dtype=bool))
