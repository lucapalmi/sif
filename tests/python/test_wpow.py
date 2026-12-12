# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.wpow: the spectra against CAMB's own, the normalisations, the units
the density names choose, the cache, and every refusal."""

import logging
import os
import time

import numpy as np
import pytest

import pysif
from pysif import wpow

camb = pytest.importorskip("camb")

K = np.logspace(-3, 1, 200)
H = 0.6736
LCDM = dict(h=H, Omega_b=0.0493, Omega_cdm=0.2645, n_s=0.9649)
PHYS = dict(h=H, omega_b=0.0493 * H**2, omega_cdm=0.2645 * H**2, n_s=0.9649)
RAW = dict(Omega_k=0.0, alpha_s=0.0, k_pivot=0.05, w0=-1.0, wa=0.0,
           de_model="fluid", T_cmb=2.7255, N_eff=3.044, Y_He="bbn", m_nu=0.0)


@pytest.fixture(autouse=True)
def no_cache():
    """Off unless a test turns it on: the others must compute."""
    pysif.set_setting("pk_cache_enabled", False, persist=False)
    yield
    pysif.set_setting("pk_cache_enabled", None, persist=False)


def camb_reference(z):
    p = camb.CAMBparams()
    p.set_cosmology(H0=100 * H, ombh2=0.0493 * H**2, omch2=0.2645 * H**2,
                    mnu=0, num_massive_neutrinos=0, nnu=3.044, TCMB=2.7255)
    p.InitPower.set_params(As=2.1e-9, ns=0.9649)
    interp = camb.get_matter_power_interpolator(
        p, nonlinear=False, hubble_units=True, k_hunit=True, kmax=20,
        zmax=max(z) + 0.1, var1="delta_tot", var2="delta_tot")
    return np.array([interp.P(zi, K) for zi in z])


def test_matches_camb():
    ps = wpow.matter_linear(K, [0.0, 1.0], A_s=2.1e-9, **LCDM)
    assert ps.units == "h" and ps.kind == "matter_linear" and ps.species == "m"
    assert ps.backend == "camb" and ps.backend_version == camb.__version__
    assert np.allclose(ps.pk, camb_reference([0.0, 1.0]), rtol=2e-3)


def test_metadata():
    ps = wpow.matter_linear(K, 0.0, sigma8=0.81, **LCDM)
    assert list(ps.params) == [
        "h", "frac_omega_b", "frac_omega_cdm", "frac_omega_k", "n_s",
        "alpha_s", "k_pivot", "sigma8", "w0", "wa", "de_model", "t_cmb",
        "n_eff", "y_he", "m_nu"]
    assert ps.params["y_he"] == "bbn" and ps.params["n_eff"] == 3.044


@pytest.mark.parametrize("units, kw, R, sigma", [
    ("h", LCDM, 8.0, "sigma8"), ("physical", PHYS, 12.0, "sigma12")])
def test_sigma_normalisation(units, kw, R, sigma):
    k = np.logspace(-4, 2, 2000)
    ps = wpow.matter_linear(k, [2.0, 0.0], **{sigma: 0.8}, **kw)
    assert ps.units == units
    assert pysif.model.sigma(ps.k, ps.pk[1], R) == pytest.approx(0.8, rel=1e-3)


def test_redshifts_in_the_callers_order():
    ps = wpow.matter_linear(K, [1.0, 0.0, 1.0], A_s=2.1e-9, **LCDM)
    assert ps.z.tolist() == [1.0, 0.0, 1.0]
    assert np.array_equal(ps.pk[0], ps.pk[2]) and np.all(ps.pk[0] < ps.pk[1])


def test_units_follow_the_densities():
    h_units = wpow.matter_linear(K, 0.5, A_s=2.1e-9, **LCDM)
    phys = wpow.matter_linear(K * H, 0.5, A_s=2.1e-9, **PHYS)
    assert phys.units == "physical" and "phys_omega_b" in phys.params
    back = wpow.to_h_units(phys)
    assert np.allclose(back.k, h_units.k, rtol=1e-6)
    assert np.allclose(back.pk, h_units.pk, rtol=1e-5)
    assert wpow.to_physical(phys) is phys


def test_raw_is_lcdm_with_the_same_numbers():
    a = wpow.matter_linear(K, 0.0, A_s=2.1e-9, **LCDM)
    b = wpow.matter_linear_raw(K, 0.0, A_s=2.1e-9, **LCDM, **RAW)
    assert np.array_equal(a.pk, b.pk) and a.params == b.params


def test_massive_neutrinos():
    nu = dict(m_nu=0.1, nu_hierarchy="degenerate")
    cb = wpow.matter_linear(K, 0.0, A_s=2.1e-9, species="cb", **nu, **LCDM)
    m = wpow.matter_linear(K, 0.0, A_s=2.1e-9, species="m", **nu, **LCDM)
    assert cb.species == "cb" and cb.params["nu_hierarchy"] == "degenerate"
    assert cb.pk[-1] / m.pk[-1] > 1.005  # neutrinos do not cluster there


def test_w0wa():
    ps = wpow.matter_linear(K, 0.0, model="w0wacdm", w0=-0.9, wa=-0.3,
                            A_s=2.1e-9, **LCDM)
    assert ps.params["de_model"] == "ppf" and ps.params["wa"] == -0.3


def test_a_s_over_sigma8(caplog):
    with caplog.at_level(logging.WARNING, logger="pysif.wpow"):
        ps = wpow.matter_linear(K, 0.0, A_s=2.1e-9, sigma8=0.5, **LCDM)
    assert "sigma8 ignored" in caplog.text
    assert "a_s" in ps.params and "sigma8" not in ps.params


def test_cache(tmp_path):
    pysif.set_setting("pk_cache_enabled", True, persist=False)
    pysif.set_setting("pk_cache_directory", str(tmp_path), persist=False)
    try:
        a = wpow.matter_linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        (entry,) = tmp_path.glob("*.npy")
        b = wpow.matter_linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert np.array_equal(a.pk, b.pk) and a.params == b.params

        # The same numbers through _raw are the same entry.
        wpow.matter_linear_raw(K, [0.0, 1.0], sigma8=0.8, **LCDM, **RAW)
        assert len(list(tmp_path.glob("*.npy"))) == 1

        # Half a file is a miss, and is rewritten.
        entry.write_bytes(b"junk")
        c = wpow.matter_linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert np.array_equal(a.pk, c.pk) and entry.stat().st_size > 100

        # A hit touches; an entry unused past the age is cleaned.
        old = time.time() - 40 * 86400
        os.utime(entry, (old, old))
        wpow.matter_linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert entry.stat().st_mtime > old + 86400
        os.utime(entry, (old, old))
        size = entry.stat().st_size
        assert pysif.clean("pk_cache") == {"files": 1, "bytes": size}
        assert not entry.exists()

        wpow.matter_linear(K, 0.3, sigma8=0.8, cache=False, **LCDM)
        assert not list(tmp_path.glob("*.npy"))
    finally:
        pysif.set_setting("pk_cache_directory", None, persist=False)


@pytest.mark.parametrize("kw, error, match", [
    (dict(omega_cdm=0.12), ValueError, "mixes the two systems"),
    (dict(Omega_cdm=None), TypeError, "missing Omega_cdm"),
    (dict(A_s=None), TypeError, "missing A_s or sigma8"),
    (dict(sigma12=0.8), ValueError, "Give sigma8 or A_s"),
    (dict(w0=-0.9), ValueError, "fixed by model='lcdm'"),
    (dict(model="w0wacdm", w0=-1.0), TypeError, "missing wa"),
    (dict(model="wcdm"), ValueError, "'lcdm' or 'w0wacdm'"),
    (dict(m_nu=0.1), TypeError, "missing nu_hierarchy and species"),
    (dict(m_nu=0.05, nu_hierarchy="inverted", species="cb"), ValueError,
     "below the inverted hierarchy's minimum"),
    (dict(species="x"), ValueError, "'cb' or 'm'"),
    (dict(h=-1), ValueError, r"h: -1 \(expected > 0\)"),
    (dict(n_s=float("nan")), ValueError, "finite"),
    (dict(h="0.7"), TypeError, "expected a number"),
    (dict(backend="class"), ValueError, "'camb'"),
    (dict(cache=1), TypeError, "True or False"),
])
def test_refusals(kw, error, match):
    args = {**LCDM, "A_s": 2.1e-9, **kw}
    args = {n: v for n, v in args.items() if v is not None}
    with pytest.raises(error, match=match):
        wpow.matter_linear(K, 0.0, **args)


@pytest.mark.parametrize("k, z, match", [
    (np.logspace(-6, 0, 50), 0.0, "below CAMB's smallest k"),
    (K[::-1], 0.0, "expected ascending"),
    (K, -1.0, r"z: -1 \(expected finite > -1\)"),
    (K, [0.0, np.inf], r"z\[1\]"),
])
def test_refused_k_and_z(k, z, match):
    with pytest.raises(ValueError, match=match):
        wpow.matter_linear(k, z, A_s=2.1e-9, **LCDM)


def test_negative_redshifts_grow_z0():
    ps = wpow.matter_linear(K, [-0.5, 0.0, -0.5], sigma8=0.8, **LCDM)
    ratio = ps.pk[0] / ps.pk[1]
    assert np.allclose(ratio, ratio[0], rtol=1e-6) and ratio[0] > 1.5
    assert np.array_equal(ps.pk[0], ps.pk[2])


@pytest.mark.parametrize("w0, wa, de, omk", [
    (-1.0, 0.0, "fluid", 0.0), (-0.9, -0.3, "ppf", 0.0), (-1.0, 0.0, "fluid", 0.05)])
def test_growth_against_camb(w0, wa, de, omk):
    """The growth equation run backwards from z = 0 against CAMB's z > 0."""
    p = camb.CAMBparams()
    p.set_cosmology(H0=100 * H, ombh2=0.02237, omch2=0.12, omk=omk, mnu=0,
                    num_massive_neutrinos=0, nnu=3.044)
    p.set_dark_energy(w=w0, wa=wa, dark_energy_model=de)
    p.InitPower.set_params(As=2.1e-9, ns=0.965)
    p.set_matter_power(redshifts=[2.0, 1.0, 0.0], kmax=2)
    r = camb.get_results(p)
    tr = r.Params.Transfer
    tz = np.asarray(tr.PK_redshifts[:tr.PK_num_redshifts])
    i0 = int(np.argmin(np.abs(tz)))
    f0 = r.get_fsigma8()[i0] / r.get_sigma8()[i0]
    omega = {"m": r.get_Omega("cdm") + r.get_Omega("baryon"),
             "r": r.get_Omega("photon") + r.get_Omega("neutrino"),
             "k": r.get_Omega("K"), "de": r.get_Omega("de")}
    kh, zc, pk = r.get_linear_matter_power_spectrum()
    ik = np.searchsorted(kh, 0.1)
    d = wpow._growth(1 / (1 + np.array([1.0, 2.0])), f0, omega, w0, wa)
    for zi, di in zip([1.0, 2.0], d):
        camb_ratio = pk[list(zc).index(zi), ik] / pk[list(zc).index(0.0), ik]
        assert di**2 == pytest.approx(camb_ratio, rel=2e-4)


def test_negative_redshift_with_massive_neutrinos():
    with pytest.raises(ValueError, match="growth scale-dependent"):
        wpow.matter_linear(K, -0.2, A_s=2.1e-9, m_nu=0.1, nu_hierarchy="degenerate",
                           species="m", **LCDM)


def test_missing_backend(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "camb", None)
    with pytest.raises(ImportError, match="pip install camb"):
        wpow.matter_linear(K, 0.0, A_s=2.1e-9, **LCDM)
    monkeypatch.setitem(sys.modules, "CosmoBolognaLib", None)
    with pytest.raises(ImportError, match="CosmoBolognaLib not installed"):
        wpow.matter_linear(K, 0.0, A_s=2.1e-9, backend="cbl_emulator", **LCDM)


def test_clean_targets():
    with pytest.raises(ValueError, match="'pk_cache' or 'scratch'"):
        pysif.clean(("pk",))
    with pytest.raises(ValueError, match="expected >= 0"):
        pysif.clean(max_age_days=-1)
