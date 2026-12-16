import pytest
from unittest.mock import MagicMock, patch
import numpy as np
from hexrd.core.distortion import get_mapping
from hexrd.core.instrument import PlanarDetector
from hexrd.hedm.fitting.grains import fitGrain, objFuncFitGrain, matchOmegas

# --- Fixtures ---


@pytest.fixture
def env():
    """Consolidated environment fixture."""
    instr = MagicMock()
    instr.beam_vector, instr.eta_vector = np.array([0, 0, 1]), np.array(
        [1, 0, 0]
    )
    det1 = MagicMock(distortion=None)
    instr.detectors = {'det1': det1}
    instr.detector_parameters = {'det1': MagicMock()}
    # Real arrays (not bare MagicMocks) for values that flow into numpy ops
    # such as apply_correction_to_wavelength (np.ravel(instr.tvec)).
    instr.tvec = np.zeros(3)

    return {
        'inst': instr,
        'g': np.zeros(12),
        'B': np.eye(3),
        'wl': 0.5,
        'hkl': np.array([[1], [1], [1]]),
        'refl_list': {
            'det1': [
                MagicMock(
                    __getitem__=lambda s, i: (
                        np.array([1, 1, 1])
                        if i == 2
                        else (
                            np.array([10.0, 10.0])
                            if i == 7
                            else np.array([0, 0, 0])
                        )
                    )
                )
            ]
        },
        'refl_arr': {'det1': np.zeros((1, 20))},
    }


# --- fitGrain Tests ---


@patch('hexrd.hedm.fitting.grains.optimize.leastsq')
def test_fitGrain(mock_lsq, env):
    mock_lsq.return_value = (np.ones(12), None)
    res = fitGrain(env['g'], env['inst'], {}, env['B'], env['wl'])
    np.testing.assert_array_equal(res, np.ones(12))

    with pytest.raises(RuntimeError):
        fitGrain(
            env['g'], env['inst'], {}, env['B'], env['wl'], omePeriod=[0, 360]
        )


# --- matchOmegas Tests ---


@pytest.mark.parametrize("case", ["success", "period", "error"])
@patch('hexrd.hedm.fitting.grains.xfcapi.oscill_angles_of_hkls')
@patch(
    'hexrd.hedm.fitting.grains.rotations.mapAngle', return_value=np.array([0])
)
def test_matchOmegas(mock_map, mock_os, case, env):
    xyo = np.array([[0, 0, 0]])

    if case == "error":
        mock_os.return_value = (
            np.array([[np.nan] * 3]),
            np.array([[np.nan] * 3]),
        )
        with pytest.raises(RuntimeError, match="Infeasible"):
            matchOmegas(xyo, env['hkl'], 0.0, np.eye(3), env['B'], 0.5)
        return

    mock_os.return_value = (np.array([[0, 0, 0.1]]), np.array([[0, 0, 1.0]]))
    ome_p = [0, 360] if case == "period" else None

    _, res = matchOmegas(
        xyo, env['hkl'], 0.0, np.eye(3), env['B'], 0.5, omePeriod=ome_p
    )

    if case == "period":
        assert mock_map.call_count >= 3
    else:
        assert np.isclose(res[0], 0.1)


# --- objFuncFitGrain Tests ---


@pytest.mark.parametrize(
    "mode",
    [
        "list_resid",
        "arr_resid",
        "sim_arr",
        "sim_dict",
        "scalar_sum",
        "scalar_chi",
        "distortion",
    ],
)
@patch(
    'hexrd.hedm.fitting.grains.matchOmegas',
    return_value=(None, np.array([0.0])),
)
@patch('hexrd.hedm.fitting.grains.extract_detector_transformation')
@patch(
    'hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy',
    return_value=np.array([[1.0, 1.0]]),
)
def test_objFunc_evaluation(mock_g2xy, mock_ext, mock_match, mode, env):
    mock_ext.return_value = (np.eye(3), np.zeros(3), 0.0, np.zeros(3))
    data = env['refl_arr'] if mode == "arr_resid" else env['refl_list']

    if mode == "distortion":
        panel = PlanarDetector(
            rows=2,
            cols=2,
            distortion=get_mapping('Dexela_2923_quad', [0, 1, 0, 0, 0, 1]),
        )
        panel.distortion.apply = MagicMock(return_value=np.array([[5.0, 5.0]]))
        env['inst'].detectors['det1'] = panel

    kwargs = {'simOnly': mode.startswith("sim")}
    if mode == "sim_dict" or mode == "scalar_chi":
        kwargs['return_value_flag'] = 2
    elif mode == "scalar_sum":
        kwargs['return_value_flag'] = 1

    res = objFuncFitGrain(
        env['g'],
        env['g'],
        np.ones(12, dtype=bool),
        env['inst'],
        data,
        env['B'],
        env['wl'],
        None,
        **kwargs
    )

    if mode.startswith("sim"):
        assert isinstance(res, dict if mode == "sim_dict" else np.ndarray)
    elif "scalar" in mode:
        assert isinstance(res, float)
    elif mode == "distortion":
        env['inst'].detectors['det1'].distortion.apply.assert_called()
    else:
        assert isinstance(res, np.ndarray)


@patch('hexrd.hedm.fitting.grains.matchOmegas')
@patch('hexrd.hedm.fitting.grains.extract_detector_transformation')
@patch('hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy')
def test_objFunc_empty_data(mock_g2xy, mock_ext, mock_match, env):
    det2 = MagicMock()
    det2.distortion = None
    env['inst'].detectors['det2'] = det2
    env['inst'].detector_parameters['det2'] = MagicMock()

    data = {'det1': [], 'det2': env['refl_arr']['det1']}

    mock_ext.return_value = (np.eye(3), np.zeros(3), 0.0, np.zeros(3))
    mock_match.return_value = (None, np.array([0]))
    mock_g2xy.return_value = np.array([[0.0, 0.0]])

    res = objFuncFitGrain(
        env['g'],
        env['g'],
        np.ones(12, dtype=bool),
        env['inst'],
        data,
        env['B'],
        env['wl'],
        None,
    )

    assert len(res) > 0


@patch('hexrd.hedm.fitting.grains.matchOmegas')
@patch('hexrd.hedm.fitting.grains.extract_detector_transformation')
@patch('hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy')
def test_objFunc_mixed_empty(mock_g2xy, mock_ext, mock_mat, env):
    mock_ext.return_value = (np.eye(3), np.zeros(3), 0.0, np.zeros(3))
    mock_g2xy.return_value = np.array([[0.0, 0.0]])
    mock_mat.return_value = (None, np.array([0.0]))

    env['inst'].detectors['det2'] = MagicMock(distortion=None)
    env['inst'].detector_parameters['det2'] = MagicMock()

    data = {'det1': [], 'det2': env['refl_arr']['det1']}

    res = objFuncFitGrain(
        env['g'],
        env['g'],
        np.ones(12, dtype=bool),
        env['inst'],
        data,
        env['B'],
        env['wl'],
        None,
    )
    assert res.size == 3


@patch(
    'hexrd.hedm.fitting.grains.matchOmegas', return_value=(None, np.array([0]))
)
@patch('hexrd.hedm.fitting.grains.extract_detector_transformation')
@patch(
    'hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy',
    return_value=np.array([[np.nan, np.nan]]),
)
def test_objFunc_infeasible(mock_g2xy, mock_ext, mock_mat, env):
    mock_ext.return_value = (np.eye(3), np.zeros(3), 0.0, np.zeros(3))
    with pytest.raises(RuntimeError, match="infeasible"):
        objFuncFitGrain(
            env['g'],
            env['g'],
            np.ones(12, dtype=bool),
            env['inst'],
            env['refl_arr'],
            env['B'],
            env['wl'],
            None,
        )
