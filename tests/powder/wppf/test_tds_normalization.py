"""
Intensity conservation between Bragg scattering and TDS.

Debye-Waller removes a fraction (1 - exp(-2M)) of the Bragg intensity and
puts it into thermal diffuse scattering. In Warren's model this is the first
term of the TDS, nat * f^2 * (1 - exp(-2M)) per atom type; the second term,
proportional to (C - 1), redistributes intensity and integrates to ~zero.
Integrated over a wide angular range, the Bragg intensity lost when U goes
from 0 to U must therefore equal the integrated TDS, both in the same
(Rietveld) units.

The Bragg reflections are summed as integrated areas, because the hexrd
profiles have unit area in degrees of 2theta. The TDS is integrated over the
same 2theta range in degrees. The sum rule only holds on average, so a wide
range at short wavelength is used (many reflections per shell).

Scale for diffuse scattering in hexrd units, from the reciprocal space sum
rule  sum_shell m|F|^2 = V/(2 pi^2) int Q^2 sum f^2 dQ :

    y = scale * pf/V^2 * (1 + Ph cos^2 2th) * (V/lam^3) * (16 pi^2/180) * X

where X is the diffuse intensity per unit cell in electron units.
"""

import numpy as np
import pytest

from hexrd.constants import keVToAngstrom
from hexrd.material import Material
from hexrd.valunits import _angstrom, _kev
from hexrd.wppf import Rietveld
from hexrd.wppf.tds import TDS

KEV = 60.0
# start at 10 deg (Q > 5 1/A): below the first few reflections the shell
# average is not reached and the sum rule is off by a few percent
TTH = np.linspace(10.0, 60.0, 50001)
U_HOT = 0.02  # A^2


def make_rietveld(U):
    # default hexrd material is FCC Ni
    m = Material(name='Ni', kev=_kev(KEV), dmin=_angstrom(0.2))
    m.U = np.array([U])
    m._newUnitcell()
    m.planeData.exclusions = np.zeros_like(m.planeData.exclusions).astype(bool)
    return rietveld_from_material(m)


def make_lif_rietveld(U_li, U_f):
    # LiF, rock salt (Fm-3m), Li at 4a and F at 4b
    m = Material(name='LiF', kev=_kev(KEV), dmin=_angstrom(0.1))
    m._atomtype = np.array([3, 9], dtype=np.int32)
    m._atominfo = np.array([[0, 0, 0, 1], [0.5, 0.5, 0.5, 1]], dtype=float)
    m._U = np.array([U_li, U_f])
    m._charge = ['0', '0']
    m._atom_ntype = 2
    m.sgnum = 225
    m.latticeParameters = [4.0263]
    m.planeData.exclusions = np.zeros_like(m.planeData.exclusions).astype(bool)
    return rietveld_from_material(m)


def rietveld_from_material(m):
    lam = keVToAngstrom(KEV)
    kwargs = {
        'expt_spectrum': np.vstack([TTH, np.ones_like(TTH)]).T,
        'wavelength': {'k': [_angstrom(lam), 1.0]},
        'bkgmethod': {'chebyshev': 1},
        'peakshape': 'pvtch',
        'phases': [m],
    }
    return Rietveld(**kwargs)


def bragg_area(R):
    # integrated area of every reflection (unit-area profiles in degrees)
    Ic = R.compute_intensities()
    p = list(R.phases)[0]
    tth = R.tth[p]['k']
    mask = (tth >= TTH[0]) & (tth <= TTH[-1])
    return np.sum(Ic[p]['k'][mask])


def scaled_tds(R):
    # Warren TDS (no Compton) in Rietveld units, as used in the fit
    p = list(R.phases)[0]
    R.tds_model = TDS(
        model_type='warren', phases=R.phases, tth=TTH, include_compton=False
    )
    return R.calculate_scaled_tds_signal(p, 'k')


def test_bragg_loss_equals_tds():
    R0 = make_rietveld(0.0)
    R1 = make_rietveld(U_HOT)

    lost = bragg_area(R0) - bragg_area(R1)
    tds = np.trapezoid(scaled_tds(R1), x=TTH)

    ratio = tds / lost
    print(f'Bragg intensity lost = {lost:.6g}')
    print(f'integrated TDS = {tds:.6g}')
    print(f'ratio TDS / lost = {ratio:.4f}')

    assert ratio == pytest.approx(1.0, rel=0.03)


@pytest.mark.parametrize('U_li, U_f', [(0.02, 0.02), (0.03, 0.01)])
def test_bragg_loss_equals_tds_lif(U_li, U_f):
    # two elements: cross terms f_Li f_F in |F|^2 average out over a shell,
    # so the lost Bragg intensity is sum_j nat_j f_j^2 (1 - exp(-2M_j)).
    # different U per element also tests the per-element Debye-Waller
    R0 = make_lif_rietveld(0.0, 0.0)
    R1 = make_lif_rietveld(U_li, U_f)

    lost = bragg_area(R0) - bragg_area(R1)
    tds = np.trapezoid(scaled_tds(R1), x=TTH)

    ratio = tds / lost
    print(f'LiF U_Li = {U_li}, U_F = {U_f}')
    print(f'Bragg intensity lost = {lost:.6g}')
    print(f'integrated TDS = {tds:.6g}')
    print(f'ratio TDS / lost = {ratio:.4f}')

    assert ratio == pytest.approx(1.0, rel=0.03)
