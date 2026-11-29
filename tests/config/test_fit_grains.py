from hexrd.hedm.config.fitgrains import FitGrainsConfig

from .common import TestConfig, test_data


reference_data = (
    """
analysis_name: analysis
---
fit_grains:
  do_fit: false
  estimate: %(nonexistent_file)s
  npdiv: 1
  panel_buffer: 10
  threshold: 1850
  tolerance:
    eta: 1
    omega: 2
    tth: 3
  tth_max: false
---
fit_grains:
  estimate: %(existing_file)s
  panel_buffer: [20, 30]
  tolerance:
    eta: [1, 2]
    omega: [3, 4]
    tth: [5, 6]
  tth_max: 15
---
fit_grains:
  tth_max: -1
---
# cfg #4
fit_grains:
  reset_exclusions: false
---
# cfg #5
fit_grains:
  dmin: 0.1
  tthmin: 0.2
  sfacmin: 0.3
  pintmin: 0.4
---
# cfg #6
fit_grains:
  dmax: 1.1
  tthmax: 1.2
  sfacmax: 1.3
  pintmax: 1.4
"""
    % test_data
)


class TestFitGrainsConfig(TestConfig):

    @classmethod
    def get_reference_data(cls) -> str:
        return reference_data

    def setUp(self) -> None:
        super().setUp()
        self.fit: list[FitGrainsConfig] = [cfg.fit_grains for cfg in self.cfgs]

    def test_do_fit(self) -> None:
        self.assertTrue(self.fit[0].do_fit)
        self.assertFalse(self.fit[1].do_fit)

    def test_estimate(self) -> None:
        self.assertIsNone(self.fit[0].estimate)
        self.assertIsNone(self.fit[1].estimate)  # The configured file does not exist.
        self.assertEqual(self.fit[2].estimate, test_data['existing_file'])

    def test_npdiv(self) -> None:
        self.assertEqual(self.fit[0].npdiv, 2)
        self.assertEqual(self.fit[1].npdiv, 1)

    def test_threshold(self) -> None:
        with self.assertRaises(RuntimeError):
            _ = self.fit[0].threshold
        self.assertEqual(self.fit[1].threshold, 1850)

    def test_tth_max(self) -> None:
        self.assertTrue(self.fit[0].tth_max)
        self.assertFalse(self.fit[1].tth_max)
        self.assertEqual(self.fit[2].tth_max, 15)
        with self.assertRaises(RuntimeError):
            _ = self.fit[3].tth_max

    def test_missing_tolerances(self) -> None:
        missing = self.fit[0].tolerance
        with self.assertRaises(RuntimeError):
            _ = missing.eta
        with self.assertRaises(RuntimeError):
            _ = missing.omega
        with self.assertRaises(RuntimeError):
            _ = missing.tth

    def test_scalar_tolerances(self) -> None:
        scalar = self.fit[1].tolerance
        self.assertEqual(scalar.eta, [1, 1])
        self.assertEqual(scalar.omega, [2, 2])
        self.assertEqual(scalar.tth, [3, 3])

    def test_list_tolerances(self) -> None:
        explicit = self.fit[2].tolerance
        self.assertEqual(explicit.eta, [1, 2])
        self.assertEqual(explicit.omega, [3, 4])
        self.assertEqual(explicit.tth, [5, 6])

    def test_reset_exclusions(self) -> None:
        for index in range(4):
            self.assertTrue(self.fit[index].reset_exclusions)
        for index in range(4, 7):
            self.assertFalse(self.fit[index].reset_exclusions)

    def test_exclusion_parameters(self) -> None:
        lower_only = self.fit[5].exclusion_parameters
        both = self.fit[6].exclusion_parameters
        for label, limits in [('lower bounds', lower_only), ('both bounds', both)]:
            with self.subTest(overlay=label):
                self.assertEqual(limits.dmin, 0.1)
                self.assertEqual(limits.tthmin, 0.2)
                self.assertEqual(limits.sfacmin, 0.3)
                self.assertEqual(limits.pintmin, 0.4)
        self.assertIsNone(lower_only.dmax)
        self.assertIsNone(lower_only.tthmax)
        self.assertIsNone(lower_only.sfacmax)
        self.assertIsNone(lower_only.pintmax)
        self.assertEqual(both.dmax, 1.1)
        self.assertEqual(both.tthmax, 1.2)
        self.assertEqual(both.sfacmax, 1.3)
        self.assertEqual(both.pintmax, 1.4)
