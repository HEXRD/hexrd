from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hexrd.core.config.root import RootConfig
from hexrd.hedm.config.findorientations import FindOrientationsConfig

from .common import TestConfig, test_data


reference_data = (
    """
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
"""
    % test_data
)


class TestFindOrientationsConfig(TestConfig):

    @classmethod
    def get_reference_data(cls) -> str:
        return reference_data

    def setUp(self) -> None:
        super().setUp()
        self.search: list[FindOrientationsConfig] = [cfg.find_orientations for cfg in self.cfgs]

    def test_gvecs(self) -> None:
        self.assertFalse(self.search[0].extract_measured_g_vectors)
        self.assertTrue(self.search[1].extract_measured_g_vectors)
        self.assertTrue(self.search[2].extract_measured_g_vectors)

    def test_threshold(self) -> None:
        self.assertEqual(self.search[0].threshold, 1)
        self.assertEqual(self.search[1].threshold, 5)
        self.assertEqual(self.search[2].threshold, 5)

    def test_use_quaternion_grid(self) -> None:
        self.assertIsNone(self.search[0].use_quaternion_grid)
        with self.assertRaises(IOError):
            _ = self.search[1].use_quaternion_grid
        self.assertEqual(self.search[2].use_quaternion_grid, test_data['existing_file'])

    def test_clustering_algorithm(self) -> None:
        self.assertEqual(self.search[0].clustering.algorithm, 'dbscan')
        self.assertEqual(self.search[1].clustering.algorithm, 'sph-dbscan')
        self.assertEqual(self.search[2].clustering.algorithm, 'fclusterdata')
        with self.assertRaises(RuntimeError):
            _ = self.search[3].clustering.algorithm

    def test_clustering_completeness(self) -> None:
        with self.assertRaises(RuntimeError):
            _ = self.search[0].clustering.completeness
        self.assertEqual(self.search[1].clustering.completeness, 0.35)

    def test_clustering_radius(self) -> None:
        with self.assertRaises(RuntimeError):
            _ = self.search[0].clustering.radius
        self.assertEqual(self.search[1].clustering.radius, 1.0)

    def test_omega_period(self) -> None:
        self.assertEqual(self.search[0].omega.period, [-180, 180])
        self.assertEqual(self.search[1].omega.period, [0, 360])
        with self.assertRaises(RuntimeError):
            _ = self.search[3].omega.period

    @staticmethod
    def _read_period(value: Sequence[float] | np.ndarray) -> list[float] | np.ndarray:
        # RootConfig takes a parsed YAML mapping despite Config's constructor annotation.
        cfg = RootConfig({'find_orientations': {'omega': {'period': value}}})  # type: ignore[arg-type]
        return cfg.find_orientations.omega.period

    def test_omega_period_roundoff(self) -> None:
        # HEDM calibration converts the overlay period back to degrees.
        period = np.degrees(np.radians([-0.125, 359.875]))
        for value in (period, period[::-1], [0, -360], [-0.125, np.nextafter(359.875, -np.inf)]):
            with self.subTest(period=repr(value)):
                np.testing.assert_array_equal(self._read_period(value), value)

    def test_omega_period_invalid(self) -> None:
        for end in (359.999, 360.001, np.nan, np.inf):
            with self.subTest(end=end):
                with self.assertRaises(RuntimeError):
                    self._read_period([0., end])

    def test_omega_tolerance(self) -> None:
        self.assertEqual(self.search[0].omega.tolerance, 0.5)
        self.assertEqual(self.search[1].omega.tolerance, 1.0)
        self.assertEqual(self.search[2].omega.tolerance, 3.0)

    def test_eta_tolerance(self) -> None:
        self.assertEqual(self.search[0].eta.tolerance, 0.5)
        self.assertEqual(self.search[1].eta.tolerance, 2.0)

    def test_eta_mask(self) -> None:
        self.assertEqual(self.search[0].eta.mask, 5)
        self.assertEqual(self.search[1].eta.mask, 10)
        self.assertEqual(self.search[2].eta.mask, 10)

    def test_eta_range(self) -> None:
        np.testing.assert_array_equal(self.search[0].eta.range, [[-85, 85], [95, 265]])
        np.testing.assert_array_equal(self.search[1].eta.range, [[-80, 80], [100, 260]])

    def test_hkl_seeds(self) -> None:
        with self.assertRaises(RuntimeError):
            _ = self.search[0].seed_search.hkl_seeds
        self.assertEqual(self.search[2].seed_search.hkl_seeds, [1])
        self.assertEqual(self.search[3].seed_search.hkl_seeds, [1, 2])

    def test_fiber_step(self) -> None:
        self.assertEqual(self.search[0].seed_search.fiber_step, 0.5)
        self.assertEqual(self.search[1].seed_search.fiber_step, 1.0)
        self.assertEqual(self.search[2].seed_search.fiber_step, 2.0)

    def test_active_hkls(self) -> None:
        self.assertIsNone(self.search[0].orientation_maps.active_hkls)
        self.assertEqual(self.search[1].orientation_maps.active_hkls, [1])
        self.assertEqual(self.search[2].orientation_maps.active_hkls, [1, 2])

    def test_bin_frames(self) -> None:
        self.assertEqual(self.search[0].orientation_maps.bin_frames, 1)
        self.assertEqual(self.search[1].orientation_maps.bin_frames, 2)

    def test_maps_file(self) -> None:
        working_dir = Path(test_data['tempdir'])
        self.assertEqual(self.search[0].orientation_maps.file,
                         working_dir / 'analysis_actmat_eta-ome_maps.npz')
        self.assertEqual(self.search[1].orientation_maps.file,
                         working_dir / test_data['nonexistent_file'])
        self.assertEqual(str(self.search[2].orientation_maps.file), test_data['existing_file'])

    def test_output_placement(self) -> None:
        working_dir = Path(test_data['tempdir'])
        self.assertEqual(self.search[0].accepted_orientations_file,
                         working_dir / 'accepted_orientations_analysis_actmat.dat')
        self.assertEqual(self.search[4].accepted_orientations_file,
                         working_dir / 'analysis' / 'accepted-orientations-actmat.dat')

    def test_maps_threshold(self) -> None:
        with self.assertRaises(RuntimeError):
            _ = self.search[0].orientation_maps.threshold
        self.assertEqual(self.search[1].orientation_maps.threshold, 100)
