import pytest

from .common import test_data
from .hedm import assert_study_values, hedm_studies


@pytest.fixture(scope='module')
def studies(tmp_path_factory: pytest.TempPathFactory) -> list:
    path = tmp_path_factory.mktemp('config') / 'fit.yml'
    return hedm_studies(path, """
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
fit_grains:
  reset_exclusions: false
---
fit_grains:
  dmin: 0.1
  tthmin: 0.2
  sfacmin: 0.3
  pintmin: 0.4
---
fit_grains:
  dmax: 1.1
  tthmax: 1.2
  sfacmax: 1.3
  pintmax: 1.4
""", 'fit_grains')


@pytest.mark.parametrize('field, expected', [
    ('do_fit', {0: True, 1: False}),
    ('estimate', {0: None, 1: None, 2: test_data['existing_file']}),
    ('npdiv', {0: 2, 1: 1}),
    ('threshold', {0: RuntimeError, 1: 1850}),
    ('tth_max', {0: True, 1: False, 2: 15, 3: RuntimeError}),
    ('tolerance.eta', {0: RuntimeError, 1: [1, 1], 2: [1, 2]}),
    ('tolerance.omega', {0: RuntimeError, 1: [2, 2], 2: [3, 4]}),
    ('tolerance.tth', {0: RuntimeError, 1: [3, 3], 2: [5, 6]}),
    ('reset_exclusions', {i: i < 4 for i in range(7)}),
])
def test_settings(studies: list, field: str, expected: dict) -> None:
    assert_study_values(studies, field, expected)


@pytest.mark.parametrize('name, lower, upper', [
    ('d', 0.1, 1.1), ('tth', 0.2, 1.2), ('sfac', 0.3, 1.3), ('pint', 0.4, 1.4),
])
def test_exclusion_parameters(studies: list, name: str, lower: float, upper: float) -> None:
    assert_study_values(studies, f'exclusion_parameters.{name}min', {5: lower, 6: lower})
    assert_study_values(studies, f'exclusion_parameters.{name}max', {5: None, 6: upper})
