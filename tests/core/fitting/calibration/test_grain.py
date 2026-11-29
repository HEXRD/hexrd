import pytest
from unittest.mock import MagicMock, patch
from collections.abc import Callable
import numpy as np

from hexrd.hedm.fitting.calibration.grain import (
    GrainCalibrator,
    sxcal_obj_func,
)

@pytest.fixture
def mock_instr():
    instr = MagicMock()
    instr.beam_wavelength = 0.5
    instr.beam_vector = np.array([0, 0, 1])
    instr.chi = 15.0
    instr.tvec = np.zeros(3)
    instr.energy_correction = 0.0

    det1 = MagicMock()
    det1.rmat = np.eye(3)
    det1.tvec = np.zeros(3)
    det1.distortion = None
    instr.detectors = {'det1': det1}
    return instr


@pytest.fixture
def mock_material():
    mat = MagicMock()
    mat.name = "CeO2"
    mat.planeData.latVecOps = {'B': np.eye(3)}
    return mat


@pytest.fixture
def grain_params():
    return np.array(
        [0.1, 0.2, 0.3, 10.0, 20.0, 30.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    )


@pytest.fixture
def calibrator(mock_instr, mock_material, grain_params):
    return GrainCalibrator(
        instr=mock_instr,
        material=mock_material,
        grain_params=grain_params,
        ome_period=[0, 360],
        index=1,
        calibration_picks=None,
    )


def test_initialization(calibrator, mock_material):
    assert calibrator.ome_period == [0, 360]
    assert calibrator.index == 1
    assert calibrator.type == 'grain'
    assert calibrator.name == f"{mock_material.name}_1"


def test_autopick_points_not_implemented(calibrator):
    with pytest.raises(NotImplementedError):
        calibrator.autopick_points()


def test_evaluate(calibrator):
    calibrator.data_dict = {
        'pick_xys': {'det1': [[10, 10, 0.1], [np.nan, np.nan, np.nan]]},
        'hkls': {'det1': [[1, 1, 1], [3, 1, 1]]},
    }

    hkls_dict, xys_dict = calibrator._evaluate()

    assert len(hkls_dict['det1'][0]) == 1
    assert len(xys_dict['det1'][0]) == 1
    np.testing.assert_array_equal(xys_dict['det1'][0][0], [10, 10, 0.1])


@pytest.mark.parametrize(('method', 'simulate'), [('residual', False), ('model', True)])
@patch('hexrd.hedm.fitting.calibration.grain.sxcal_obj_func')
def test_calibrator_calls_objective(mock_obj, calibrator, method, simulate):
    calibrator.data_dict = {
        'pick_xys': {'det1': [[10, 10, 0]]},
        'hkls': {'det1': [[1, 1, 1]]},
    }
    getattr(calibrator, method)()
    mock_obj.assert_called_once()
    assert mock_obj.call_args.kwargs.get('sim_only', False) is simulate


@pytest.fixture
def objective(monkeypatch, mock_instr, grain_params) -> Callable:
    from hexrd.hedm.fitting.calibration import grain

    xyo = {'det1': [np.array([[10, 10, 0.1], [20, 20, 0.2]])]}
    hkls = {'det1': [np.array([[1, 1, 1], [2, 0, 0]])]}
    omega = np.array([0.15, 0.25])
    monkeypatch.setattr(grain.grainutil, 'matchOmegas', lambda *a, **kw: (None, omega))

    def evaluate(xy: np.ndarray, simulate: bool = False):
        monkeypatch.setattr(grain.xfcapi, 'gvec_to_xy', lambda *a, **kw: xy)
        return sxcal_obj_func([grain_params], mock_instr, xyo, hkls, np.eye(3), None, simulate)

    return evaluate


def test_objective_residual(objective):
    result = objective(np.array([[11, 11], [21, 21]]))
    np.testing.assert_allclose(result, [1, 1, 0.05, 1, 1, 0.05])


def test_objective_model(objective):
    model = objective(np.array([[100, 100], [21, 21]]), simulate=True)
    np.testing.assert_array_equal(model['det1'][0], [[100, 100, 0.15], [21, 21, 0.25]])


def test_objective_infeasible_warning(objective, caplog):
    objective(np.full((2, 2), np.nan), simulate=True)
    assert 'infeasible parameters' in caplog.text


def test_objective_distortion(objective, mock_instr):
    distortion = MagicMock()
    distortion.apply.side_effect = lambda xy: xy + 1.0
    mock_instr.detectors['det1'].distortion = distortion
    result = objective(np.array([[11, 11], [21, 21]]))
    np.testing.assert_array_equal(distortion.apply.call_args.args[0], [[10, 10], [20, 20]])
    np.testing.assert_allclose(result, [0, 0, 0.05, 0, 0, 0.05])
