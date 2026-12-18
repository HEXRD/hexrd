import pytest
from unittest.mock import MagicMock, patch
import numpy as np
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
    instr.chi = 0.1
    det1 = MagicMock(distortion=None, rmat=np.eye(3), tvec=np.zeros(3))
    instr.detectors = {'det1': det1}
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
@patch(
    'hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy',
    return_value=np.array([[1.0, 1.0]]),
)
def test_objFunc_evaluation(mock_g2xy, mock_match, mode, env):
    data = env['refl_arr'] if mode == "arr_resid" else env['refl_list']

    if mode == "distortion":
        env['inst'].detectors['det1'].distortion = MagicMock()
        env['inst'].detectors['det1'].distortion.apply.return_value = np.array(
            [[5.0, 5.0]]
        )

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
@patch('hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy')
def test_objFunc_empty_data(mock_g2xy, mock_match, env):
    det2 = PlanarDetector(tilt=[0.1, -0.2, 0.3], tvec=[3, 2, -500])
    env['inst'].detectors['det2'] = det2

    data = {'det1': [], 'det2': env['refl_arr']['det1']}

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
    assert mock_match.call_args.args[2] == env['inst'].chi
    np.testing.assert_array_equal(mock_g2xy.call_args.args[1], det2.rmat)
    np.testing.assert_array_equal(mock_g2xy.call_args.args[4], det2.tvec)


@patch('hexrd.hedm.fitting.grains.matchOmegas')
@patch('hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy')
def test_objFunc_mixed_empty(mock_g2xy, mock_mat, env):
    mock_g2xy.return_value = np.array([[0.0, 0.0]])
    mock_mat.return_value = (None, np.array([0.0]))

    env['inst'].detectors['det2'] = MagicMock(distortion=None)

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
@patch(
    'hexrd.hedm.fitting.grains.xfcapi.gvec_to_xy',
    return_value=np.array([[np.nan, np.nan]]),
)
def test_objFunc_infeasible(mock_g2xy, mock_mat, env):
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
