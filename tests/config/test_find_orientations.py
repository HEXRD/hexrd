from pathlib import Path

import numpy as np
import pytest

from hexrd.core.config.root import RootConfig
from .common import test_data
from .hedm import assert_study_values, hedm_studies


@pytest.fixture(scope='module')
def studies(tmp_path_factory: pytest.TempPathFactory) -> list:
    path = tmp_path_factory.mktemp('config') / 'orientations.yml'
    return hedm_studies(path, """
analysis_name: analysis
working_dir: %(tempdir)s
material:
  definitions: %(existing_file)s
  active: actmat
---
find_orientations:
  orientation_maps:
    active_hkls: 1
    bin_frames: 2
    file: %(nonexistent_file)s
    threshold: 100
  use_quaternion_grid: %(nonexistent_file)s
  threshold: 5
  extract_measured_g_vectors: true
  omega:
    period: [0, 360]
    tolerance: 1.0
  eta:
    mask: 10
    tolerance: 2
  clustering:
    algorithm: sph-dbscan
    completeness: 0.35
    radius: 1
---
image_series:
  omega:
    start: 0
    step: -0.25 # needed to check omega.period defaults
find_orientations:
  orientation_maps:
    active_hkls: [1, 2]
    file: %(existing_file)s
  use_quaternion_grid: %(existing_file)s
  seed_search:
    hkl_seeds: 1
    fiber_step: 2.0
  omega:
    tolerance: 3.0
  clustering:
    algorithm: fclusterdata
---
find_orientations:
  seed_search:
    hkl_seeds: [1, 2]
  clustering:
    algorithm: foo
  omega:
    period: [-60, 60]
---
new_file_placement: on
find_orientations:
  orientation_maps:
    file: null
""", 'find_orientations')


workdir = Path(test_data['tempdir'])


@pytest.mark.parametrize('field, expected', [
    ('extract_measured_g_vectors', {0: False, 1: True, 2: True}),
    ('threshold', {0: 1, 1: 5, 2: 5}),
    ('use_quaternion_grid', {0: None, 1: IOError, 2: test_data['existing_file']}),
    ('clustering.algorithm', {0: 'dbscan', 1: 'sph-dbscan', 2: 'fclusterdata', 3: RuntimeError}),
    ('clustering.completeness', {0: RuntimeError, 1: 0.35}),
    ('clustering.radius', {0: RuntimeError, 1: 1.0}),
    ('omega.period', {0: [-180, 180], 1: [0, 360], 3: RuntimeError}),
    ('omega.tolerance', {0: 0.5, 1: 1.0, 2: 3.0}),
    ('eta.tolerance', {0: 0.5, 1: 2.0}),
    ('eta.mask', {0: 5, 1: 10, 2: 10}),
    ('eta.range', {0: [[-85, 85], [95, 265]], 1: [[-80, 80], [100, 260]]}),
    ('seed_search.hkl_seeds', {0: RuntimeError, 2: [1], 3: [1, 2]}),
    ('seed_search.fiber_step', {0: 0.5, 1: 1.0, 2: 2.0}),
    ('orientation_maps.active_hkls', {0: None, 1: [1], 2: [1, 2]}),
    ('orientation_maps.bin_frames', {0: 1, 1: 2}),
    ('orientation_maps.threshold', {0: RuntimeError, 1: 100}),
    ('orientation_maps.file', {0: workdir / 'analysis_actmat_eta-ome_maps.npz',
                               1: workdir / test_data['nonexistent_file'], 2: Path(test_data['existing_file'])}),
    ('accepted_orientations_file', {0: workdir / 'accepted_orientations_analysis_actmat.dat',
                                    4: workdir / 'analysis' / 'accepted-orientations-actmat.dat'}),
])
def test_settings(studies: list, field: str, expected: dict) -> None:
    assert_study_values(studies, field, expected)


# Include roundoff from converting an HEDM calibration period back to degrees.
period = np.degrees(np.radians([-0.125, 359.875]))


@pytest.mark.parametrize('value, valid', [
    (period, True), (period[::-1], True), ([0, -360], True),
    ([-0.125, np.nextafter(359.875, -np.inf)], True),
    *(([0., end], False) for end in (359.999, 360.001, np.nan, np.inf)),
])
def test_omega_period(value: list | np.ndarray, valid: bool) -> None:
    cfg = RootConfig({'find_orientations': {'omega': {'period': value}}})  # type: ignore[arg-type]
    if valid:
        np.testing.assert_array_equal(cfg.find_orientations.omega.period, value)
    else:
        with pytest.raises(RuntimeError):
            _ = cfg.find_orientations.omega.period
