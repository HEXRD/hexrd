import numpy as np
from numba import njit, prange

from hexrd.core import constants
from hexrd.core.material.unitcell import _calcstar


@njit(cache=True, nogil=True)
def _calc_dspacing(rmt, hkls):
    nhkls = hkls.shape[0]
    dsp = np.zeros(hkls.shape[0])

    for ii in np.arange(nhkls):
        g = hkls[ii, :]
        dsp[ii] = 1.0 / np.sqrt(np.dot(g, np.dot(rmt, g)))
    return dsp


@njit(cache=True, nogil=True)
def _get_tth(dsp, wavelength):
    nn = dsp.shape[0]
    tth = np.zeros(dsp.shape[0])
    wavelength_allowed_hkls = np.zeros(dsp.shape[0])
    for ii in np.arange(nn):
        d = dsp[ii]
        glen = 1.0 / d
        sth = glen * wavelength / 2.0
        if np.abs(sth) <= 1.0:
            t = 2.0 * np.degrees(np.arcsin(sth))
            tth[ii] = t
            wavelength_allowed_hkls[ii] = 1
        else:
            tth[ii] = np.nan
            wavelength_allowed_hkls[ii] = 0

    return tth, wavelength_allowed_hkls


@njit(cache=True, nogil=True)
def _calcanomalousformfactor(
    atom_type, wavelength, frel, f_anomalous_data, f_anomalous_data_sizes
):
    f_anam = np.empty(atom_type.shape, dtype=np.complex64)
    for i in range(atom_type.shape[0]):
        nd = f_anomalous_data_sizes[i]
        Z = atom_type[i]
        fr = frel[i]
        f_data = f_anomalous_data[i, :, :]
        xp = f_data[:nd, 0]
        yp = f_data[:nd, 1]
        ypp = f_data[:nd, 2]

        f1 = np.interp(wavelength, xp, yp)
        f2 = np.interp(wavelength, xp, ypp)
        f_anam[i] = complex(f1 + fr - Z, f2)

    return f_anam


@njit(cache=True, nogil=True)
def _calcxrayformfactor(
    wavelength,
    s,
    atom_type,
    scatfac,
    fNT,
    frel,
    f_anomalous_data,
    f_anomalous_data_sizes,
):
    """we are using the following form factors for
      x-aray scattering:
       1. coherent x-ray scattering, f0 tabulated in
          Acta Cryst. (1995). A51,416-431
       2. Anomalous x-ray scattering (complex (f'+if"))
          tabulated in J. Phys. Chem. Ref. Data, 24, 71 (1995)
          and J. Phys. Chem. Ref. Data, 29, 597 (2000).
       3. Thompson nuclear scattering, fNT tabulated in
          Phys. Lett. B, 69, 281 (1977).

       the anomalous scattering is a complex number (f' + if"),
       where the two terms are given by:
       f' = f1 + frel - Z
       f" = f2

       f1 and f2 have been tabulated as a function of energy in
       Anomalous.h5 in hexrd folder

    overall f = (f0 + f' + if" +fNT)
    """

    f_anomalous = _calcanomalousformfactor(
        atom_type, wavelength, frel, f_anomalous_data, f_anomalous_data_sizes
    )
    ff = np.empty(atom_type.shape, dtype=np.complex64)
    for ii in range(atom_type.shape[0]):
        sfact = scatfac[ii, :]
        fe = sfact[5]
        for jj in range(5):
            fe += sfact[jj] * np.exp(-sfact[jj + 6] * s)

        ff[ii] = fe + fNT[ii] + f_anomalous[ii]

    return ff


@njit(cache=True, nogil=True, parallel=True)
def _calcxrsf(
    hkls: np.ndarray,
    nref: int,
    multiplicity: np.ndarray,
    w_int: float,
    wavelength: float,
    rmt: np.ndarray,
    atom_type: np.ndarray,
    atom_ntype: int,
    betaij: np.ndarray,
    occ: np.ndarray,
    asym_pos_arr: np.ndarray,
    numat: np.ndarray,
    scatfac: np.ndarray,
    fNT: np.ndarray,
    frel: np.ndarray,
    f_anomalous_data: np.ndarray,
    f_anomalous_data_sizes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return weighted and raw squared structure-factor magnitudes.

    The raw value is the mean of |F(hkl)|^2 and |F(-h-k-l)|^2. Both
    members of a Friedel pair are in the Laue multiplicity, and their
    intensities differ in non-centrosymmetric crystals when anomalous
    scattering is appreciable.

    betaij is either a 1-D array of isotropic U values in angstrom squared,
    or per-atom coefficients with shape (atom_ntype, max(numat), 6), ordered
    as beta_xx, beta_yy, beta_zz, 2*beta_xy, 2*beta_xz, 2*beta_yz.
    """
    struct_factors = np.empty(multiplicity.shape, dtype=np.float64)
    struct_factors_raw = np.empty(multiplicity.shape, dtype=np.float64)

    for ii in prange(nref):
        g = hkls[ii, :]
        mm = multiplicity[ii]
        glen = np.dot(g, np.dot(rmt, g))
        s = 0.25 * glen * 1e-2
        sf = complex(0.0, 0.0)
        sf_friedel = complex(0.0, 0.0)
        formfact = _calcxrayformfactor(
            wavelength,
            s,
            atom_type,
            scatfac,
            fNT,
            frel,
            f_anomalous_data,
            f_anomalous_data_sizes,
        )

        h, k, ell = g[0], g[1], g[2]
        h2, k2, l2 = h * h, k * k, ell * ell
        hk, hl, kl = h * k, h * ell, k * ell

        for jj in range(atom_ntype):
            natom = numat[jj]
            ff = formfact[jj] * occ[jj]

            T_iso = 1.0
            if betaij.ndim == 1:
                T_iso = np.exp(-8.0 * np.pi**2 * betaij[jj] * s)

            for kk in range(natom):
                T = T_iso
                if betaij.ndim > 1:
                    b = betaij[jj, kk]
                    T = np.exp(
                        -(
                            b[0] * h2
                            + b[1] * k2
                            + b[2] * l2
                            + b[3] * hk
                            + b[4] * hl
                            + b[5] * kl
                        )
                    )

                r = asym_pos_arr[kk, jj]
                phase = 2.0 * np.pi * (h * r[0] + k * r[1] + ell * r[2])
                sf += ff * T * complex(np.cos(phase), -np.sin(phase))
                sf_friedel += ff * T * complex(np.cos(phase), np.sin(phase))

        struct_factors_raw[ii] = 0.5 * (np.abs(sf) ** 2 + np.abs(sf_friedel) ** 2)
        struct_factors[ii] = w_int * mm * struct_factors_raw[ii]

    # ma = struct_factors.max()
    # struct_factors = 100.0*struct_factors/ma
    # ma = struct_factors_raw.max()
    # struct_factors_raw = 100.0*struct_factors_raw/ma
    return struct_factors, struct_factors_raw


@njit(cache=True, nogil=True)
def _calc_x_factor(K, v_unitcell, wavelength, f_sqr, D):
    return f_sqr * (K * wavelength * D / v_unitcell) ** 2


@njit(cache=True, nogil=True)
def _calc_bragg_factor(x, tth):
    stth = np.sin(np.radians(tth * 0.5)) ** 2
    return stth / np.sqrt(1.0 + x)


@njit(cache=True, nogil=True)
def _calc_laue_factor(x, tth):
    ctth = np.cos(np.radians(tth * 0.5)) ** 2
    if x <= 1.0:
        El = 1.0 - 0.5 * x + 0.25 * x**2 - (5.0 / 48.0) * x**3 + (7.0 / 192.0) * x**4
    else:
        El = (2.0 / np.pi / x) ** 2 * (
            1.0
            - (1 / 8.0 / x)
            - (3.0 / 128.0) * (1.0 / x) ** 2
            - (15.0 / 1024.0) * (1 / x) ** 3
        )
    return El * ctth


@njit(cache=True, nogil=True, parallel=True)
def _calc_extinction_factor(hkls, tth, v_unitcell, wavelength, f_sqr, K, D):
    nref = np.min(np.array([hkls.shape[0], tth.shape[0]]))

    extinction = np.empty(nref)
    for ii in prange(nref):
        fs = f_sqr[ii]
        t = tth[ii]
        x = _calc_x_factor(K, v_unitcell, wavelength, fs, D)
        extinction[ii] = _calc_bragg_factor(x, t) + _calc_laue_factor(x, t)

    return extinction


@njit(cache=True, nogil=True, parallel=True)
def _calc_absorption_factor(abs_fact, tth, phi, wavelength):
    nref = tth.shape[0]
    absorption = np.empty(nref)
    phir = np.radians(phi)
    zero_phi = np.abs(phir) <= 1e-3

    abl = -abs_fact * wavelength
    for ii in prange(nref):
        t = np.radians(tth[ii]) * 0.5

        if zero_phi:
            c = np.cos(t)
            absorption[ii] = np.exp(abl / c)
        else:
            c1 = np.cos(t + phir)
            c2 = np.cos(t - phir)

            f1 = np.exp(abl / c1)
            f2 = np.exp(abl / c2)
            if np.abs(c2) > 1e-3:
                f3 = abl * (1.0 - c1 / c2)
            else:
                f3 = np.inf

            absorption[ii] = (f1 - f2) / f3
    return absorption


@njit(cache=True, nogil=True, parallel=True)
def _get_sf_hkl_factors(hkls, sym, mat):
    multiplicity = np.empty(len(hkls), dtype=np.int64)
    Lfact = np.empty(len(hkls), dtype=np.float64)
    Lfact_broadening = np.empty(len(hkls), dtype=np.float64)

    for i in prange(len(hkls)):
        gsym = _calcstar(hkls[i].astype(np.float64), sym, mat)
        L0 = np.sum(gsym, axis=1)
        sign = np.mod(L0, 3)
        sign[sign == 2] = -1

        multiplicity[i] = gsym.shape[0]
        Lfact[i] = np.sum(L0 * sign)
        Lfact_broadening[i] = np.sum(np.abs(L0))

    H2 = np.sum(hkls**2, axis=1)
    Lfact_broadening = H2 * multiplicity / Lfact_broadening
    sf_f = (90.0 * np.sqrt(3) / np.pi**2) * Lfact / (H2 * multiplicity)
    return sf_f, Lfact_broadening
