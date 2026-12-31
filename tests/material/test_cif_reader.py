from pathlib import Path

import numpy as np

from hexrd.material.material import Material

CELL = """data_test
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {c}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma {gamma}
{space_group}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
{sites}
"""
ANISO = """loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_12
_atom_site_aniso_U_13
_atom_site_aniso_U_23
"""


def _powder_intensity(path: Path, text: str) -> np.ndarray:
    path.write_text(text)
    material = Material(material_file=str(path))
    pd = material.planeData
    pd.exclusions = np.zeros_like(pd.exclusions, dtype=bool)
    return pd.powder_intensity


def test_cif_displacements_and_hall_symbol(tmp_path: Path) -> None:
    # The same CeO2 structure, with its displacements (U = 0.02 and 0.03)
    # and space group given in different ways
    b_ce, b_o = 8 * np.pi**2 * 0.02, 8 * np.pi**2 * 0.03
    cell = {'a': 5.411, 'c': 5.411, 'gamma': 90}
    number = '_space_group_IT_number 225'
    u_iso = '_atom_site_U_iso_or_equiv\nCe1 Ce 0 0 0 0.02\nO1 O 0.25 0.25 0.25 0.03'
    b_iso = f'_atom_site_B_iso_or_equiv\nCe1 Ce 0 0 0 {b_ce}\nO1 O 0.25 0.25 0.25 {b_o}'
    no_u = 'Ce1 Ce 0 0 0\nO1 O 0.25 0.25 0.25'
    u_ij = ANISO + 'Ce1 0.02 0.02 0.02 0 0 0\nO1 0.03 0.03 0.03 0 0 0\n'
    variants = {
        'b_iso': CELL.format(**cell, space_group=number, sites=b_iso),
        'u_ij': CELL.format(**cell, space_group=number, sites=no_u) + u_ij,
        'hall': CELL.format(
            **cell, space_group="_space_group_name_Hall '-F 4 2 3'", sites=u_iso
        ),
    }

    reference = _powder_intensity(
        tmp_path / 'u_iso.cif', CELL.format(**cell, space_group=number, sites=u_iso)
    )
    default = _powder_intensity(
        tmp_path / 'no_u.cif', CELL.format(**cell, space_group=number, sites=no_u)
    )
    assert not np.allclose(reference, default)
    for name, text in variants.items():
        intensity = _powder_intensity(tmp_path / f'{name}.cif', text)
        np.testing.assert_allclose(intensity, reference, rtol=1e-6, err_msg=name)


def test_cif_mixed_isotropic_and_anisotropic(tmp_path: Path) -> None:
    # In a hexagonal cell an isotropic U has U_12 = U / 2. Giving Zn as a
    # tensor and O as U_iso must match giving both as U_iso.
    cell = {'a': 3.2498, 'c': 5.2066, 'gamma': 120}
    number = '_space_group_IT_number 186'
    u_iso = (
        '_atom_site_U_iso_or_equiv\n'
        'Zn1 Zn 0.333333 0.666667 0 {u_zn}\n'
        'O1 O 0.333333 0.666667 0.3817 0.008'
    )
    sites = u_iso.format(u_zn='?')
    mixed = CELL.format(**cell, space_group=number, sites=sites) + ANISO
    mixed += 'Zn1 0.007 0.007 0.007 0.0035 0 0\n'

    reference = _powder_intensity(
        tmp_path / 'iso.cif',
        CELL.format(**cell, space_group=number, sites=u_iso.format(u_zn=0.007)),
    )
    intensity = _powder_intensity(tmp_path / 'mixed.cif', mixed)
    np.testing.assert_allclose(intensity, reference, rtol=1e-6)

    # An unknown tensor falls back to U_iso
    unknown = CELL.format(**cell, space_group=number, sites=u_iso.format(u_zn=0.007))
    unknown += ANISO + 'Zn1 ? ? ? ? ? ?\n'
    intensity = _powder_intensity(tmp_path / 'unknown.cif', unknown)
    np.testing.assert_allclose(intensity, reference, rtol=1e-6)


def test_cif_hall_symbols_that_differ_by_spaces(tmp_path: Path) -> None:
    cell = {'a': 5.0, 'c': 6.0, 'gamma': 120}
    sites = '_atom_site_U_iso_or_equiv\nSi1 Si 0.1 0.2 0.3 0.01'
    path = tmp_path / 'test.cif'
    for hall, sgnum in [('P 32', 145), ('P 3 2', 149), ('P 62', 171), ('P 6 2', 177)]:
        space_group = f"_space_group_name_Hall '{hall}'"
        path.write_text(CELL.format(**cell, space_group=space_group, sites=sites))
        assert Material(material_file=str(path)).sgnum == sgnum
