import numpy as np
import pytest

from hexrd.core.fitting.calibration import InstrumentCalibrator
from hexrd.core.instrument import HEDMInstrument
from hexrd.core.material import Material
from hexrd.hedm.fitting.calibration import GrainCalibrator


@pytest.fixture
def ic() -> InstrumentCalibrator:
    # Unpicked, infeasible (0, 1, 0), and feasible spots on one detector.
    instr = HEDMInstrument()
    instr.detectors['det'] = instr.detectors.pop('panel_id_DFLT')
    cal = GrainCalibrator(
        instr,
        Material(),
        np.r_[np.zeros(6), np.ones(3), np.zeros(3)],
        np.array([-np.pi, np.pi]),
        euler_convention=None,
    )
    cal.data_dict = {
        'hkls': {'det': np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])},
        'pick_xys': {'det': np.array([[np.nan] * 3, [10.0, 0, 0], [20.0, 0, 0]])},
    }
    cal.data_dict['pick_xys']['det'][2] = cal.model()['det'][0][2] + [1.0, 0, 0]
    ic = InstrumentCalibrator(cal, euler_convention=None)
    for param in ic.params.values():
        param.vary = False
    ic.params['det_tvec_x'].set(vary=True, min=-2.0, max=2.0)
    return ic


def test_infeasible_spots_skipped(
    ic: InstrumentCalibrator, caplog: pytest.LogCaptureFixture
) -> None:
    cal = ic.calibrators[0]
    original = cal.data_dict
    # Stale grain state must not win over the parameters being fit.
    cal.grain_params[2] = np.pi / 2
    ic.run_calibration({'verbose': 0})
    assert 'Skipping 1 spot(s)' in caplog.text
    assert cal.data_dict is original
    assert ic.params['det_tvec_x'].value == pytest.approx(-1.0)
    values = cal.model()['det'][0]
    assert values.shape == (3, 3)
    assert np.isnan(values[:2]).all() and np.isfinite(values[2]).all()
    assert np.isfinite(original['pick_xys']['det'][1:]).all()


def test_failed_fit_restores_inputs(
    ic: InstrumentCalibrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal = ic.calibrators[0]
    original = cal.data_dict
    original_params = ic.params

    def fail(**kwargs: object) -> None:
        ic.instr.chi = 0.1
        cal.grain_params[2] = 0.2
        raise RuntimeError('fit failed')

    monkeypatch.setattr(ic, 'minimize', fail)
    with pytest.raises(RuntimeError, match='fit failed'):
        ic.run_calibration({'verbose': 0})
    assert cal.data_dict is original
    assert ic.params is original_params
    assert ic.instr.chi == 0.0 and cal.grain_params[2] == 0.0


def test_no_usable_spots(ic: InstrumentCalibrator) -> None:
    ic.calibrators[0].data_dict['pick_xys']['det'][2, 0] = np.nan
    with pytest.raises(RuntimeError, match='No usable calibration spots'):
        ic.run_calibration({'verbose': 0})
