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
    monkeypatch.setattr(grains.native, '_GrainResidual', lambda *args: None)
    monkeypatch.setattr(
        grains, 'matchOmegas', lambda *a, **k: (None, np.array([0.1, -0.03]))
    )
    monkeypatch.setattr(
        grains.native, '_projectGrain',
        lambda _, omega, *a: np.column_stack(([[0.4, -0.2], [0.2, 0.3]], omega))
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
        grains.optimize, 'leastsq', return_value=(np.ones(6), 1)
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
        return values, 1

    monkeypatch.setattr(grains.optimize, 'leastsq', solve)
    problem.fit(env['parameters'].copy(), vary=np.arange(3))


def test_underdetermined_and_unsuccessful_fits_preserve_parameters(problem, env, monkeypatch):
    parameters = env['parameters'].copy()
    with pytest.raises(grains.GrainFitError, match='span three dimensions'):
        problem.fit(parameters)

    def exhausted(objective, values, **options):
        objective(values + .25)
        return values + .25, 5

    monkeypatch.setattr(grains.optimize, 'leastsq', exhausted)
    with pytest.raises(grains.GrainFitError, match='status 5'):
        problem.fit(parameters, vary=np.arange(3))
    np.testing.assert_array_equal(parameters, env['parameters'])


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
def test_infeasible_projection_on_any_panel(env: dict, monkeypatch: pytest.MonkeyPatch, bad_panel: int) -> None:
    instrument = env['instrument']
    instrument.detectors['second'] = MagicMock(distortion=None)
    instrument.detectors['second'].rmat = np.eye(3)
    for i, panel in enumerate(instrument.detectors.values()):
        panel.tvec = np.array([0., 0., -1. if i == bad_panel else 1.])
    monkeypatch.setattr(grains, 'matchOmegas', lambda *a, **k: (None, np.array([0.1, -0.03])))
    problem = GrainFitProblem(instrument, {k: env['data'] for k in instrument.detectors},
                              env['bmat'], env['wavelength'])
    with pytest.raises(RuntimeError, match='infeasible'):
        problem.predict(env['parameters'])


@pytest.mark.parametrize("case", ["success", "period", "error"])
@patch('hexrd.hedm.fitting.grains.native._grainOmegaSolutions')
def test_matchOmegas(mock_os, case, env):
    xyo = np.array([[0, 0, 0]])

    if case == "error":
        mock_os.return_value = (
            np.array([[np.nan] * 3]),
            np.array([[np.nan] * 3]),
        )
        with pytest.raises(RuntimeError, match="Infeasible"):
            matchOmegas(xyo, np.ones((3, 1)), 0.0, np.eye(3), env['bmat'], 0.5)
        return

    mock_os.return_value = (np.array([[0, 0, -0.1]]), np.array([[0, 0, 1.0]]))
    ome_p = [0, 2 * np.pi] if case == "period" else None

    selected, res = matchOmegas(
        xyo, np.ones((3, 1)), 0.0, np.eye(3), env['bmat'], 0.5, omePeriod=ome_p
    )

    np.testing.assert_array_equal(selected, [[True], [False]])
    np.testing.assert_array_equal(res, [2 * np.pi - 0.1 if ome_p else -0.1])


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


@pytest.mark.parametrize('origin', [None, -7.3, 12.4])
@pytest.mark.parametrize('singleton', [False, True])
def test_omega_matches_full_diffraction_solution(origin: float | None, singleton: bool) -> None:
    # A triclinic reciprocal basis, tilted beam and nonzero chi exercise the
    # general geometry; a shifted full turn can change ties at a branch cut.
    bmat = np.array([[0.3, -0.1, 0.14], [0.0, 0.25, 0.05], [0.0, 0.0, 0.4]])
    hkls = np.array([[2., 1, -1, 2], [-1, 0, 1, -1], [2, -1, 0, 2]])
    beam, eta = np.array([0.12, -0.04, -0.99]), np.array([1., 0., 0.])
    rotation = grains.xfcapi.make_rmat_of_expmap([1., 0.3, -0.1])
    period = None if origin is None else [origin, origin + 2*np.pi]
    observed = np.array([[0., 0., 0.1], [0., 0., -1.7], [0., 0., 2.], [0., 0., 3.1]])
    if singleton:
        observed = observed[:1]
    angles = grains.xfcapi.oscill_angles_of_hkls(
        hkls.T, 0.3, rotation, bmat, 0.35, v_inv=None, beam_vec=beam, eta_vec=eta)
    candidates = np.stack([a[:, 2] for a in angles])
    measured = observed[:, 2]
    if period is not None:
        candidates = rotations.mapAngle(candidates, period)
        measured = rotations.mapAngle(measured, period)
    winners = np.argmin(rotations.angularDifference(measured, candidates), axis=0)
    selected, omega = matchOmegas(observed, hkls, 0.3, rotation, bmat, 0.35,
                                  vInv=None, beamVec=beam, etaVec=eta, omePeriod=period)
    np.testing.assert_array_equal(selected, [winners == 0, winners == 1])
    np.testing.assert_array_equal(omega, np.choose(winners, candidates))


def test_native_grain_projection_matches_normalized_vectors() -> None:
    rotation = grains.xfcapi.make_rmat_of_expmap([0.1, -0.2, 0.03])
    omega = np.array([0., 0.01, -0.02, 0.1, -0.07, 0.49])
    crystal = np.array([[0.2, 0.06, -0.03]]).T * [0., 1e-200, 1e-16, 2., 1e140, 1e200]
    rd = np.eye(3)
    td, ts, tc = np.array([1., 2., -800.]), np.zeros(3), np.array([0.01, 0.02, 0.03])
    beam = np.array([0.01, 0., -1.])
    with np.errstate(over='ignore'):
        xy = grains.xfcapi.gvec_to_xy(
            grains.mutil.unitVector(crystal).T, rd, grains.xfcapi.make_sample_rmat(.1, omega),
            rotation, td, ts, tc, beam_vec=beam)
        actual = grains.native._projectGrain(crystal, omega, .1, rd, rotation, td, ts, tc, beam)
    np.testing.assert_array_equal(actual, np.column_stack((xy, omega)))


@pytest.mark.parametrize('dtype', [np.float64, np.longdouble])
def test_unmapped_residual_matches_panel_predictions(env: dict, dtype: type) -> None:
    instrument = env['instrument']
    instrument.beam_vector = np.array([0.12, -0.04, -0.99])
    instrument.chi = 0.3
    instrument.energy_correction = {'axis': 'y', 'slope': 1., 'intercept': 0.}
    instrument.tvec = np.array([[0.2], [0.3], [0.4]])
    instrument.detectors = {k: MagicMock(distortion=None, rmat=np.eye(3), tvec=np.array([x, 2., -800.]))
                            for x, k in enumerate(('panel', 'second'))}
    hkls = np.array([[2, 1, -1, 2], [-1, 0, 1, -1], [2, -1, 0, 2]])
    measured = np.arange(12.).reshape(4, 3) / 7
    measured[-1, 2] = measured[0, 2] + np.pi
    data = {'panel': ReflectionData(hkls, measured), 'second': ReflectionData(hkls, measured.astype(dtype))}
    basis = np.array([[0.3, -0.1, 0.14], [0., 0.25, 0.05], [0., 0., 0.4]])
    problem = GrainFitProblem(instrument, data, basis, 0.35)
    parameters = np.array([1., 0.3, -0.1, 0.2, -0.1, 0.5, 1., 1.01, 0.97, 0.05, -0.02, 0.01])
    reference = np.vstack([d.xyo for d in data.values()])
    for perturbation in (0, 1):
        # Measure both branches of one HKL, then edit the caller-owned observations.
        hkls[0, -1] += perturbation
        expected = np.vstack(list(problem.predict(parameters).values()))
        assert expected[0, 2] != expected[3, 2]
        expected[:, :2] -= reference[:, :2]
        expected[:, 2] = rotations.angularDifference(expected[:, 2], reference[:, 2])
        np.testing.assert_array_equal(problem.residual(parameters), expected.ravel())
