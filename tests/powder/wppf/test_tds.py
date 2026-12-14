from pathlib import Path
import sys

import numpy as np
import pytest

from hexrd.material import Material
from hexrd.powder.wppf.phase import Material_Rietveld
from hexrd.wppf.tds import TDS, TDS_material, cagliotti_uvw_to_smoothing
from hexrd.valunits import _nm, _kev, _angstrom
from hexrd.constants import keVToAngstrom, sigma_to_fwhm
from hexrd.wppf import Rietveld
from hexrd.wppf.amorphous import Amorphous


@pytest.fixture
def tds_examples_path(example_repo_path: Path) -> Path:
    return Path(example_repo_path) / 'tests/wppf/tds'


@pytest.fixture
def tds_material_file(tds_examples_path: Path) -> Path:
    return tds_examples_path / 'Ti.xtal'


@pytest.fixture
def tds_expt_spectrum(tds_examples_path: Path) -> np.ndarray:
    return np.loadtxt(tds_examples_path / 'expt_spec_Ti.xy')


def test_wppf_tds(tds_material_file: Path, tds_expt_spectrum: np.ndarray):
    material_file = tds_material_file
    expt_spec = tds_expt_spectrum

    tth = np.linspace(15, 60, 4500)

    m = Material(
        name="Ti_beta", material_file=material_file, kev=_kev(10.2505), dmin=_nm(0.05)
    )
    exclusions = np.zeros_like(m.planeData.exclusions).astype(bool)
    m.planeData.exclusions = exclusions

    m_r = Material_Rietveld(material_obj=m)

    wavelength = m_r.wavelength * 10  # convert to A

    tds = TDS_material(material=m_r, tth=tth, wavelength=wavelength, smoothing=3)

    kwargs = {
        "expt_spectrum": expt_spec,
        "wavelength": {"XFEL": [_angstrom(keVToAngstrom(10.2505)), 1.0]},
        "bkgmethod": {"chebyshev": 1},
        "peakshape": "pvtch",
        "phases": [m],
    }
    R = Rietveld(**kwargs)

    R.params["scale"].value = 1e-5
    R.params["bkg_0"].value = 0
    R.params["bkg_1"].value = 0
    R.params["U"].value = 0
    R.params["V"].value = 0
    R.params["W"].value = 4000
    R.params["Ti_beta_Ti1_dw"].value = 0.113
    R.params["Ti_beta_X"].value = 0
    R.params["Ti_beta_Y"].value = 10

    kwargs = {
        "model_type": "warren",
        "phases": R.phases,
        "tth": R.tth_list,
        "model_data": None,
        "scale": None,
        "shift": None,
        # The example dataset was simulated without compton, so disable it here
        # to recover the true temperature. See the compton-on guard test for
        # coverage of the include_compton path.
        "include_compton": False,
    }

    tds_model = TDS(**kwargs)

    R.tds_model = tds_model

    R.params["scale"].vary = True
    R.Refine()

    assert R.Rwp < 0.6

    R.params["V"].vary = True
    R.params["W"].vary = True
    R.params["Ti_beta_Y"].vary = True
    R.Refine()

    assert R.Rwp < 0.5

    R.params["bkg_0"].vary = True
    R.params["bkg_1"].vary = True

    R.Refine()

    assert R.Rwp < 0.2

    R.params["Ti_beta_Ti1_dw"].vary = True
    R.Refine()

    assert R.Rwp < 0.01

    # Test calculating the equivalent temperatures
    equiv_temp_dict = m_r.calc_temperature({'Ti': 380})
    # Was 3581 before the dispersion fix
    assert np.isclose(equiv_temp_dict['Ti'], 3601, atol=10)

    # Now try the experimental model, using the refined Warren signal as
    # the "measured" TDS. The fit quality should be about the same.
    measured_tds = R.calculate_scaled_tds_signal("Ti_beta", "XFEL")
    kwargs = {
        "model_type": "experimental",
        "phases": R.phases,
        "tth": R.tth_list,
        "model_data": np.column_stack((R.tth_list, measured_tds)),
        "scale": 1,
        "shift": 0,
        "include_compton": False,
    }
    tds_model = TDS(**kwargs)
    R.tds_model = tds_model

    R.Refine()

    assert R.Rwp < 0.05


def test_tds_aggregate_lineout_no_double_scaling(
    tds_material_file: Path, tds_expt_spectrum: np.ndarray
):
    # The vol/lambda^3 normalization is applied per-material in
    # TDS_material.calcTDS, so the aggregate TDS.tds_lineout must only sum the
    # weighted per-material lineouts (no extra factor). WPPF/hexrdgui don't call
    # this aggregate, so this guards it for any external caller that does.
    m = Material(
        name="Ti_beta",
        material_file=tds_material_file,
        kev=_kev(10.2505),
        dmin=_nm(0.05),
    )
    m.planeData.exclusions = np.zeros_like(m.planeData.exclusions).astype(bool)

    kwargs = {
        "expt_spectrum": tds_expt_spectrum,
        "wavelength": {"XFEL": [_angstrom(keVToAngstrom(10.2505)), 1.0]},
        "bkgmethod": {"chebyshev": 1},
        "peakshape": "pvtch",
        "phases": [m],
    }
    R = Rietveld(**kwargs)

    tds_model = TDS(
        model_type="warren",
        phases=R.phases,
        tth=R.tth_list,
        model_data=None,
        scale=None,
        shift=None,
    )

    expected = np.zeros_like(tds_model.tth)
    for p in tds_model.phases:
        for wlen in tds_model.phases.wavelength:
            mat = tds_model.TDSmodels.get(p, {}).get(wlen)
            if mat is None:
                continue
            weight = tds_model.phases.wavelength[wlen][1]
            expected += weight * mat.tds_lineout

    np.testing.assert_allclose(tds_model.tds_lineout, expected)


def test_tds_material_include_compton(tds_material_file: Path):
    # include_compton adds a positive incoherent-scattering baseline on top of
    # the Warren TDS lineout, and toggling it off removes exactly that baseline.
    tth = np.linspace(15, 60, 4500)
    m = Material(
        name="Ti_beta",
        material_file=tds_material_file,
        kev=_kev(10.2505),
        dmin=_nm(0.05),
    )
    m.planeData.exclusions = np.zeros_like(m.planeData.exclusions).astype(bool)
    m_r = Material_Rietveld(material_obj=m)
    wavelength = m_r.wavelength * 10  # convert to A

    common = dict(material=m_r, tth=tth, wavelength=wavelength, smoothing=None)
    with_compton = TDS_material(**common, include_compton=True)
    without_compton = TDS_material(**common, include_compton=False)

    assert np.all(with_compton.compton_scattering_intensity > 0)
    np.testing.assert_allclose(
        with_compton.tds_lineout,
        without_compton.tds_lineout + with_compton.compton_scattering_intensity,
    )

    with pytest.raises(RuntimeError):
        TDS_material(**common, include_compton="yes")


def test_tds_experimental_model(tds_material_file: Path) -> None:
    # The experimental model should be the measured data, scaled and
    # shifted, rather than the Warren model
    m = Material(
        name="Ti_beta",
        material_file=tds_material_file,
        kev=_kev(10.2505),
        dmin=_nm(0.05),
    )
    m_r = Material_Rietveld(material_obj=m)
    data_tth = np.linspace(10, 65, 1101)
    tds = TDS_material(
        model_type="experimental",
        material=m_r,
        wavelength=m_r.wavelength * 10,
        tth=np.linspace(15, 60, 451),
        model_data=np.column_stack((data_tth, 1 + np.sin(np.radians(data_tth)))),
        scale=2.0,
        shift=0.5,
    )
    expected = 2 * (1 + np.sin(np.radians(tds.tth - 0.5)))
    np.testing.assert_allclose(tds.tds_lineout, expected, rtol=1e-4)


def test_cagliotti_smoothing_is_sigma() -> None:
    # W is the squared FWHM in centidegrees. This one is a sigma of 0.1 deg,
    # or 10 steps.
    tth = np.arange(15, 60, 0.01)
    w = (10 * sigma_to_fwhm) ** 2
    assert cagliotti_uvw_to_smoothing([0, 0, w], tth) == 10


def test_doc_excludes_tds(
    tds_material_file: Path, tds_expt_spectrum: np.ndarray
) -> None:
    # The degree of crystallinity is Bragg / (Bragg + amorphous), so the
    # thermal diffuse scattering must count in neither
    m = Material(
        name="Ti_beta",
        material_file=tds_material_file,
        kev=_kev(10.2505),
        dmin=_nm(0.05),
    )
    amorphous = Amorphous(
        tds_expt_spectrum[:, 0],
        model_type="split_gaussian",
        center={"c1": 35.0},
        fwhm={"c1": np.array([6.0, 6.0])},
        scale={"c1": 1.0},
    )
    R = Rietveld(
        expt_spectrum=tds_expt_spectrum,
        wavelength={"XFEL": [_angstrom(keVToAngstrom(10.2505)), 1.0]},
        bkgmethod={"chebyshev": 1},
        peakshape="pvtch",
        phases=[m],
        amorphous_model=amorphous,
    )
    R.tds_model = TDS(model_type="warren", phases=R.phases, tth=R.tth_list)
    R.computespectrum()

    x = R.tth_list
    bragg = np.trapezoid(R.phase_spectrum["Ti_beta"]["XFEL"].y, x)
    tds = np.trapezoid(R.calculate_scaled_tds_signal("Ti_beta", "XFEL"), x)
    assert tds > 0.1 * bragg

    # Equal Bragg and amorphous areas
    amorphous.scale = {"c1": bragg / amorphous.integrated_area}
    R.computespectrum()
    assert R.DOC == pytest.approx(0.5, rel=1e-6)
