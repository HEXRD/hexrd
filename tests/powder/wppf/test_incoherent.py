"""
Tests for the incoherent (Compton) scattering module.

The incoherent scattering per unit cell is sum_j n_j S_j(Q). In WPPF units
(same footing as the TDS lineout) it is multiplied by V/lambda^3 * 16pi^2/180.
"""

import numpy as np
import pytest

from hexrd.constants import keVToAngstrom
from hexrd.core.material.utils import calculate_incoherent_scattering_factor
from hexrd.material import Material
from hexrd.powder.wppf.phase import Material_LeBail, Material_Rietveld
from hexrd.valunits import _angstrom, _kev
from hexrd.wppf import LeBail, Rietveld
from hexrd.wppf.incoherent import (
    Q_MAX_COMPTON_TABLE,
    Incoherent,
    Incoherent_material,
    get_composition,
)

KEV = 60.0
LAM = keVToAngstrom(KEV)
TTH = np.linspace(2.0, 60.0, 581)
SUM_RULE = 16 * np.pi**2 / 180


def make_lif(occ_f=1.0):
    # LiF, rock salt (Fm-3m), Li at 4a and F at 4b
    m = Material(name='LiF', kev=_kev(KEV), dmin=_angstrom(0.5))
    # Material resets the name to the default when there is no file
    m.name = 'LiF'
    m._atomtype = np.array([3, 9], dtype=np.int32)
    m._atominfo = np.array([[0, 0, 0, 1], [0.5, 0.5, 0.5, occ_f]], dtype=float)
    m._U = np.array([0.01, 0.01])
    m._charge = ['0', '0']
    m._atom_ntype = 2
    m.sgnum = 225
    m.latticeParameters = [4.0263]
    return m


def expected_lineout(composition, vol_A3, lam, tth):
    q = 4 * np.pi * np.sin(np.radians(tth / 2)) / lam
    s = sum(
        n * calculate_incoherent_scattering_factor(e, q) for e, n in composition.items()
    )
    return vol_A3 / lam**3 * SUM_RULE * s


def wppf_kwargs(m):
    return {
        'expt_spectrum': np.column_stack((TTH, np.ones_like(TTH))),
        'wavelength': {'k': [_angstrom(LAM), 1.0]},
        'bkgmethod': {'chebyshev': 1},
        'peakshape': 'pvtch',
        'phases': [m],
    }


def test_composition_all_material_types():
    m = make_lif()
    expected = {'Li': 4.0, 'F': 4.0}
    assert get_composition(m) == expected
    assert get_composition(Material_Rietveld(material_obj=m)) == expected
    assert get_composition(Material_LeBail(material_obj=m)) == expected

    # Le Bail made from a Rietveld material also keeps the composition
    m_r = Material_Rietveld(material_obj=m)
    assert get_composition(Material_LeBail(material_obj=m_r)) == expected


def test_occupancy_weighting():
    m = make_lif(occ_f=0.5)
    assert get_composition(m) == {'Li': 4.0, 'F': 2.0}


def test_lineout_matches_formula():
    m = make_lif()
    vol = m.unitcell.vol * 1e3  # A^3
    expected = expected_lineout({'Li': 4, 'F': 4}, vol, LAM, TTH)

    for mat in (
        m,
        Material_LeBail(material_obj=m),
        Material_Rietveld(material_obj=m),
    ):
        inc = Incoherent_material(material=mat, wavelength=LAM, tth=TTH)
        np.testing.assert_allclose(inc.incoherent_lineout, expected, rtol=1e-12)

    inc = Incoherent_material(material=m, wavelength=LAM, tth=TTH)
    np.testing.assert_allclose(
        inc.intensity_per_atom * 8, inc.intensity_per_cell, rtol=1e-12
    )
    # S(0) = 0 and the lineout increases monotonically over this range
    inc0 = Incoherent_material(material=m, wavelength=LAM, tth=np.array([0.0]))
    assert inc0.intensity_per_cell[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(inc.intensity_per_cell) > 0)


def test_same_as_old_tds_compton():
    # The old TDS include_compton path computed
    # vol/lam^3 * 16pi^2/180 * sum(numat * S) with the Rietveld material's
    # own vol and wavelength (both nm). The new module must give the same.
    m = make_lif()
    m_r = Material_Rietveld(material_obj=m)
    lam_A = m_r.wavelength * 10
    inc = Incoherent_material(material=m_r, wavelength=lam_A, tth=TTH)

    q = 4 * np.pi * np.sin(np.radians(TTH / 2)) / lam_A
    old = np.zeros_like(TTH)
    pre = m_r.vol / m_r.wavelength**3 * SUM_RULE
    for elem, nat in (('Li', 4), ('F', 4)):
        old += pre * nat * calculate_incoherent_scattering_factor(elem, q)

    np.testing.assert_allclose(inc.incoherent_lineout, old, rtol=1e-10)


def test_volume_is_read_live():
    m = make_lif()
    m_l = Material_LeBail(material_obj=m)
    inc = Incoherent_material(material=m_l, wavelength=LAM, tth=TTH)
    before = inc.incoherent_lineout.copy()

    lp = np.array(m_l.lparms, dtype=float)
    lp[:3] *= 1.01
    # same update WPPF does when lattice parameters are refined
    m_l.lparms = lp
    m_l._calcrmt()
    np.testing.assert_allclose(inc.incoherent_lineout, before * 1.01**3, rtol=1e-10)


def test_tth_change_resets_cache():
    m = make_lif()
    inc = Incoherent_material(material=m, wavelength=LAM, tth=TTH)
    _ = inc.incoherent_lineout
    new_tth = np.linspace(5, 40, 101)
    inc.tth = new_tth
    vol = m.unitcell.vol * 1e3
    np.testing.assert_allclose(
        inc.incoherent_lineout,
        expected_lineout({'Li': 4, 'F': 4}, vol, LAM, new_tth),
        rtol=1e-12,
    )


def test_q_beyond_table_is_clipped():
    # 200 keV, 2theta up to 170 deg gives Q above the table limit
    m = make_lif()
    lam = keVToAngstrom(200.0)
    tth = np.linspace(1, 170, 200)
    inc = Incoherent_material(material=m, wavelength=lam, tth=tth)
    assert inc.q.max() > Q_MAX_COMPTON_TABLE
    s = inc.intensity_per_cell
    # S -> Z at high Q: 4 Li (Z=3) + 4 F (Z=9) = 48 electrons
    assert s[-1] == pytest.approx(48.0, rel=1e-6)


def test_lebail_from_file_needs_composition(tmp_path):
    m = make_lif()
    fname = tmp_path / 'lif.h5'
    m.dump_material(str(fname))
    m_l = Material_LeBail(fhdf=str(fname), xtal='LiF', dmin=_angstrom(0.5))
    assert m_l.composition is None

    with pytest.raises(ValueError):
        Incoherent_material(material=m_l, wavelength=LAM, tth=TTH)

    inc = Incoherent_material(
        material=m_l,
        wavelength=LAM,
        tth=TTH,
        composition={'Li': 4, 'F': 4},
    )
    vol = m_l.vol * 1e3
    np.testing.assert_allclose(
        inc.incoherent_lineout,
        expected_lineout({'Li': 4, 'F': 4}, vol, LAM, TTH),
        rtol=1e-12,
    )


@pytest.mark.parametrize('method', [Rietveld, LeBail])
def test_wrapper_over_phases(method):
    m = make_lif()
    fit = method(**wppf_kwargs(m))
    inc = Incoherent(phases=fit.phases, tth=TTH)

    assert list(inc.incoherent_models) == ['LiF']
    assert list(inc.incoherent_models['LiF']) == ['k']
    model = inc.incoherent_models['LiF']['k']
    assert model.wavelength == pytest.approx(LAM)

    vol = m.unitcell.vol * 1e3
    np.testing.assert_allclose(
        model.incoherent_lineout,
        expected_lineout({'Li': 4, 'F': 4}, vol, LAM, TTH),
        rtol=1e-10,
    )


def test_wrapper_composition_override():
    m = make_lif()
    fit = LeBail(**wppf_kwargs(m))
    inc = Incoherent(phases=fit.phases, tth=TTH, composition={'LiF': {'Li': 4}})
    assert inc.incoherent_models['LiF']['k'].composition == {'Li': 4}


def test_wrapper_rejects_bad_phases():
    with pytest.raises(ValueError):
        Incoherent(phases=None, tth=TTH)


def test_lebail_experimental_scale_and_weights():
    m = make_lif()
    kwargs = wppf_kwargs(m)
    # weights that do not sum to one
    kwargs['wavelength'] = {
        'k1': [_angstrom(LAM), 1.0],
        'k2': [_angstrom(LAM * 1.001), 0.5],
    }
    fit = LeBail(**kwargs)
    data = np.column_stack((TTH, np.linspace(1.0, 2.0, TTH.size)))
    inc = Incoherent(
        phases=fit.phases,
        tth=fit.tth_list,
        model_type={'LiF': 'experimental'},
        model_data={'LiF': data},
        scale={'LiF': 3.0},
    )
    fit.incoherent_model = inc

    # summed over wavelengths it is the measured intensity times the scale
    total = sum(fit.calculate_scaled_incoherent_signal('LiF', k) for k in ('k1', 'k2'))
    expected = 3.0 * np.interp(fit.tth_list, data[:, 0], data[:, 1])
    np.testing.assert_allclose(total, expected, rtol=1e-12)


def test_lebail_computed_not_implemented():
    m = make_lif()
    fit = LeBail(**wppf_kwargs(m))
    inc = Incoherent(phases=fit.phases, tth=fit.tth_list)
    with pytest.raises(NotImplementedError):
        fit.incoherent_model = inc


@pytest.mark.parametrize('method', [Rietveld, LeBail])
def test_experimental_scale_is_refined(method):
    m = make_lif()
    fit = method(**wppf_kwargs(m))
    data = np.column_stack((TTH, np.linspace(1.0, 2.0, TTH.size)))
    fit.incoherent_model = Incoherent(
        phases=fit.phases,
        tth=fit.tth_list,
        model_type={'LiF': 'experimental'},
        model_data={'LiF': data},
    )

    # the scale factor is a parameter like the amorphous scale
    params = fit.generate_default_parameters()
    assert params['LiF_incoherent_scale'].value == 1.0
    assert not params['LiF_incoherent_scale'].vary

    params['LiF_incoherent_scale'].value = 2.0
    fit._set_params_vals_to_class(params)
    expected = 2.0 * np.interp(fit.tth_list, data[:, 0], data[:, 1])
    np.testing.assert_allclose(
        fit.calculate_scaled_incoherent_signal('LiF', 'k'), expected
    )
