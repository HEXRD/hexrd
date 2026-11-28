"""Scientific data boundaries, prepared geometry and least-squares behavior."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import MagicMock, patch

import numpy as np
from pydantic import ValidationError
import pytest

from hexrd.core import rotations
from hexrd.core.instrument import HEDMInstrument
from hexrd.hedm.fitting import grains
from hexrd.hedm.fitting.grains import GrainFitProblem, ReflectionData, matchOmegas


@pytest.fixture
def env() -> dict:
    instrument = MagicMock(spec=HEDMInstrument)
    instrument.beam_vector = np.array([0.0, 0.0, 1.0])
    instrument.eta_vector = np.array([1.0, 0.0, 0.0])
    instrument.tvec = np.zeros(3)
    instrument.energy_correction = None
    instrument.detectors = {'panel': MagicMock(distortion=None)}
    instrument.chi = 0.0
    instrument.detectors['panel'].rmat = np.eye(3)
    instrument.detectors['panel'].tvec = np.zeros(3)
    return dict(
        instrument=instrument,
        parameters=np.r_[np.zeros(6), np.ones(3), np.zeros(3)],
        bmat=np.eye(3),
        wavelength=0.5,
        data=ReflectionData(
            np.ones((3, 2)), np.array([[0.2, -0.3, 0.05], [0.1, 0.4, -0.02]])
        ),
    )


@pytest.fixture
def problem(env: dict, monkeypatch: pytest.MonkeyPatch) -> GrainFitProblem:
    monkeypatch.setattr(
        grains, 'matchOmegas', lambda *a, **k: (None, np.array([0.1, -0.03]))
    )
    monkeypatch.setattr(
        grains.xfcapi, 'gvec_to_xy', lambda *a, **k: np.array([[0.4, -0.2], [0.2, 0.3]])
    )
    return GrainFitProblem(
        env['instrument'], {'panel': env['data']}, env['bmat'], env['wavelength']
    )


@pytest.mark.parametrize('source', ['spots', 'table'])
def test_reflection_input_boundaries(source: str) -> None:
    hkls = np.array([[1, 2, 3], [-1, 2, -3]])
    measured = np.array([[0.2, 0.3, -0.4], [0.5, -0.6, 0.7]])
    table = np.zeros((2, 17))
    table[:, 2:5], table[:, [15, 16, 12]] = hkls, measured
    predicted = np.zeros(3)
    angles = np.column_stack((np.zeros((2, 2)), measured[:, 2]))
    spots = [
        [i, 0, hkl, 10.0, 20.0, predicted, ang, xyo[:2], predicted[:2]]
        for i, (hkl, xyo, ang) in enumerate(zip(hkls, measured, angles))
    ]
    data = (
        ReflectionData.from_spots(spots)
        if source == 'spots'
        else ReflectionData.from_spot_table(table)
    )
    np.testing.assert_array_equal(data.hkls, hkls.T)
    np.testing.assert_array_equal(data.xyo, measured)
    for keep in (np.array([True, False]), np.zeros(2, dtype=bool)):
        selected = data.select(keep)
        np.testing.assert_array_equal(selected.hkls, hkls[keep].T)
        np.testing.assert_array_equal(selected.xyo, measured[keep])
    if source == 'table':
        assert ReflectionData.from_spot_table(table[0]).xyo.shape == (1, 3)
    else:
        empty = ReflectionData.from_spots([])
        assert empty.hkls.shape == (3, 0) and empty.xyo.shape == (0, 3)
    with pytest.raises(FrozenInstanceError):
        data.xyo = np.zeros((1, 3))


@pytest.mark.parametrize(
    'hkl_shape,xyo_shape',
    [((2, 3), (2, 3)), ((3, 2), (1, 3)), ((3, 2), (2, 2)), ((3, 2), (6,))],
)
def test_reflection_shape_validation(hkl_shape: tuple, xyo_shape: tuple) -> None:
    with pytest.raises(ValidationError):
        ReflectionData(np.zeros(hkl_shape), np.zeros(xyo_shape))


def test_solve_preserves_fixed_parameters_and_settings(
    env: dict, problem: GrainFitProblem
) -> None:
    parameters = env['parameters'].copy()
    original = parameters.copy()
    vary = np.array([True] * 6 + [False] * 6)
    scale = np.arange(1.0, 13.0)
    with patch.object(
        grains.optimize, 'leastsq', return_value=(np.ones(6), None)
    ) as solve:
        result = problem.fit(parameters, vary, scale)
    assert result is parameters
    np.testing.assert_array_equal(result[vary], np.ones(6))
    np.testing.assert_array_equal(result[~vary], original[~vary])
    np.testing.assert_array_equal(solve.call_args.kwargs['diag'], 1.0 / scale[vary])
    assert solve.call_args.kwargs['factor'] == 0.1
    assert (
        solve.call_args.kwargs['xtol']
        == solve.call_args.kwargs['ftol']
        == np.sqrt(np.finfo(float).eps)
    )


def test_preparation_is_reused_without_mutating_measurements(
    env: dict, problem: GrainFitProblem, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument, data = env['instrument'], env['data']
    original = data.xyo.copy()
    distortion = MagicMock()
    distortion.apply.side_effect = lambda xy: xy**3 + 0.25
    instrument.detectors['panel'].distortion = distortion
    problem = replace(problem, reflections={'panel': data})
    assert distortion.apply.call_count == 1
    expected = np.hstack(
        (
            np.array([[0.4, -0.2], [0.2, 0.3]]) - (original[:, :2] ** 3 + 0.25),
            rotations.angularDifference(np.array([0.1, -0.03]), original[:, 2]).reshape(
                -1, 1
            ),
        )
    ).flatten()
    for _ in range(3):
        actual = problem.residual(env['parameters'])
        assert actual.tobytes() == expected.tobytes()
        assert problem.chisq(env['parameters']) == (1.0 / (6 - 12 - 1.0)) * sum(
            expected**2
        )
        assert problem.chisq(env['parameters'], parameter_count=2) == (1.0 / 3) * sum(
            expected**2
        )
        assert problem.chisq(env['parameters'], parameter_count=5) == sum(expected**2)
        np.testing.assert_array_equal(
            problem.predict(env['parameters'])['panel'],
            [[0.4, -0.2, 0.1], [0.2, 0.3, -0.03]],
        )
    assert distortion.apply.call_count == 1
    np.testing.assert_array_equal(data.xyo, original)

    def solve(objective, values: np.ndarray, **kwargs) -> tuple:
        for _ in range(3):
            assert objective(values).tobytes() == expected.tobytes()
        assert distortion.apply.call_count == 1
        return values, None

    monkeypatch.setattr(grains.optimize, 'leastsq', solve)
    problem.fit(env['parameters'].copy())


def test_detector_order_and_empty_panels(env: dict, problem: GrainFitProblem) -> None:
    instrument = env['instrument']
    instrument.detectors['empty'] = MagicMock(distortion=None)
    instrument.detectors['second'] = MagicMock(distortion=None)
    instrument.detectors['second'].rmat = np.eye(3)
    instrument.detectors['second'].tvec = np.zeros(3)
    second = ReflectionData(env['data'].hkls, env['data'].xyo + 0.1)
    problem = replace(
        problem,
        reflections={
            'second': second,
            'empty': ReflectionData.from_spots([]),
            'panel': env['data'],
        },
    )
    assert list(problem.predict(env['parameters'])) == ['panel', 'second']
    residual = problem.residual(env['parameters']).reshape(-1, 3)
    expected = np.vstack((env['data'].xyo, second.xyo))
    np.testing.assert_array_equal(
        residual[:, :2], np.tile([[0.4, -0.2], [0.2, 0.3]], (2, 1)) - expected[:, :2]
    )


@pytest.mark.parametrize('bad_panel', [0, 1])
def test_infeasible_projection_on_any_panel(
    env: dict, problem: GrainFitProblem, monkeypatch: pytest.MonkeyPatch, bad_panel: int
) -> None:
    instrument = env['instrument']
    instrument.detectors['second'] = MagicMock(distortion=None)
    instrument.detectors['second'].rmat = np.eye(3)
    instrument.detectors['second'].tvec = np.zeros(3)
    problem = replace(
        problem, reflections={'panel': env['data'], 'second': env['data']}
    )
    with patch.object(
        grains.xfcapi,
        'gvec_to_xy',
        side_effect=[
            np.full((2, 2), np.nan if i == bad_panel else 0.0) for i in range(2)
        ],
    ):
        with pytest.raises(RuntimeError, match='infeasible'):
            problem.predict(env['parameters'])


@pytest.mark.parametrize("case", ["success", "period", "error"])
@patch('hexrd.hedm.fitting.grains.xfcapi.oscill_angles_of_hkls')
@patch('hexrd.hedm.fitting.grains.rotations.mapAngle', return_value=np.array([0]))
def test_matchOmegas(mock_map, mock_os, case, env):
    xyo = np.array([[0, 0, 0]])

    if case == "error":
        mock_os.return_value = (
            np.array([[np.nan] * 3]),
            np.array([[np.nan] * 3]),
        )
        with pytest.raises(RuntimeError, match="Infeasible"):
            matchOmegas(xyo, np.ones((3, 1)), 0.0, np.eye(3), env['bmat'], 0.5)
        return

    mock_os.return_value = (np.array([[0, 0, 0.1]]), np.array([[0, 0, 1.0]]))
    ome_p = [0, 360] if case == "period" else None

    _, res = matchOmegas(
        xyo, np.ones((3, 1)), 0.0, np.eye(3), env['bmat'], 0.5, omePeriod=ome_p
    )

    if case == "period":
        assert mock_map.call_count >= 3
    else:
        assert np.isclose(res[0], 0.1)


@pytest.mark.parametrize('case', ['unknown_panel', 'empty'])
def test_invalid_problem_inputs(env: dict, problem: GrainFitProblem, case: str) -> None:
    data = {'unknown': env['data']} if case == 'unknown_panel' else {}
    with pytest.raises(
        ValidationError,
        match=(
            'Unknown reflection detectors'
            if case == 'unknown_panel'
            else 'measured reflection'
        ),
    ):
        replace(problem, reflections=data)
