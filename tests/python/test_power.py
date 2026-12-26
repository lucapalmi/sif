# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.power: the spectra against CAMB's own, the normalisations, the units,
the forms of the densities, the cache, and every refusal."""

import logging
import os
import time

import numpy as np
import pytest

import pysif
from pysif import power

camb = pytest.importorskip("camb")

K = np.logspace(-3, 1, 200)
H = 0.6736
LCDM = dict(h=H, Omega_b=0.0493, Omega_cdm=0.2645, n_s=0.9649, model="lcdm",
            units="h", backend="camb")
PHYS = dict(h=H, omega_b=0.0493 * H**2, omega_cdm=0.2645 * H**2, n_s=0.9649,
            model="lcdm", units="physical", backend="camb")


def linear(k, z, **kw):
    """matter_linear(), with the cosmology's parameters among the arguments."""
    args = {n: kw.pop(n) for n in ("model", "units", "backend", "species", "cache")
            if n in kw}
    return power.matter_linear(k, z, kw, **args)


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
    ps = linear(K, [0.0, 1.0], A_s=2.1e-9, **LCDM)
    assert ps.units == "h" and ps.kind == "matter_linear" and ps.species == "m"
    assert ps.backend == "camb" and ps.backend_version == camb.__version__
    assert np.allclose(ps.pk, camb_reference([0.0, 1.0]), rtol=2e-3)


def test_metadata():
    ps = linear(K, 0.0, sigma8=0.81, **LCDM)
    assert list(ps.params) == [
        "h", "Omega_b", "Omega_cdm", "Omega_k", "n_s", "alpha_s", "k_pivot",
        "sigma8", "w0", "wa", "de_model", "T_cmb", "N_eff", "Y_He", "m_nu"]
    assert ps.params["Y_He"] == "bbn" and ps.params["N_eff"] == 3.044


@pytest.mark.parametrize("extra", [
    {}, dict(model="kw0wacdm", Omega_k=0.02, w0=-0.9, wa=0.1),
    dict(m_nu=0.1, nu_hierarchy="normal", species="cb")])
def test_params_compute_it_again(extra):
    kw = {**PHYS, **extra}
    ps = linear(K, 0.5, A_s=2.1e-9, **kw)
    again = power.matter_linear(K, 0.5, ps.params, model=kw["model"], units="physical",
                               backend="camb", species=ps.species)
    assert np.array_equal(again.pk, ps.pk) and again.params == ps.params
    omega_m = pysif._pysif._cosmology_resolve(ps.params)["Omega_m"]
    assert omega_m == pytest.approx(
        0.0493 + 0.2645 + extra.get("m_nu", 0) / 93.04 / H**2)
    vsf = pysif.model.size_function_evm(
        *linear(K, 0.5, A_s=2.1e-9, **{**kw, "units": "h"}), [20.0, 30.0], -0.7,
        ps.params, linearisation="exact", z=0.5)
    assert np.all(vsf.values > 0)


@pytest.mark.parametrize("units, kw, R, sigma", [
    ("h", LCDM, 8.0, "sigma8"), ("physical", PHYS, 12.0, "sigma12")])
def test_sigma_normalisation(units, kw, R, sigma):
    k = np.logspace(-4, 2, 2000)
    ps = linear(k, [2.0, 0.0], **{sigma: 0.8}, **kw)
    assert ps.units == units
    assert pysif.model.sigma(ps.k, ps.pk[1], R) == pytest.approx(0.8, rel=1e-3)


def test_redshifts_in_the_callers_order():
    ps = linear(K, [1.0, 0.0, 1.0], A_s=2.1e-9, **LCDM)
    assert ps.z.tolist() == [1.0, 0.0, 1.0]
    assert np.array_equal(ps.pk[0], ps.pk[2]) and np.all(ps.pk[0] < ps.pk[1])


def test_units():
    h_units = linear(K, 0.5, A_s=2.1e-9, **LCDM)
    phys = linear(K * H, 0.5, A_s=2.1e-9, **PHYS)
    assert phys.units == "physical" and "omega_b" in phys.params
    back = power.to_h_units(phys)
    assert np.allclose(back.k, h_units.k, rtol=1e-6)
    assert np.allclose(back.pk, h_units.pk, rtol=1e-5)
    assert power.to_physical(phys) is phys


def test_units_whatever_the_densities():
    """Either form of the densities, or some of each, in either units."""
    mixed = dict(LCDM, A_s=2.1e-9, omega_cdm=PHYS["omega_cdm"])
    del mixed["Omega_cdm"]
    from_total = dict(LCDM, A_s=2.1e-9, Omega_m=0.0493 + 0.2645)
    del from_total["Omega_cdm"]
    for units, k in (("h", K), ("physical", K * H)):
        a, b, c, d = (linear(k, 0.5, **{**kw, "units": units}) for kw in (
            dict(LCDM, A_s=2.1e-9), dict(PHYS, A_s=2.1e-9), mixed, from_total))
        assert a.units == units and list(a.params) == list(b.params)
        for other in (b, c, d):
            assert np.allclose(other.pk, a.pk, rtol=1e-6)


@pytest.mark.parametrize("sigma, R", [("sigma8", 8.0), ("sigma12", 12.0 * H)])
def test_sigma_in_the_other_units(sigma, R):
    k = np.logspace(-4, 2, 2000)
    h = linear(k, 0.0, **{sigma: 0.8}, **LCDM)
    phys = linear(k * H, 0.0, **{sigma: 0.8}, **{**LCDM, "units": "physical"})
    assert pysif.model.sigma(h.k, h.pk, R) == pytest.approx(0.8, rel=1e-3)
    assert np.allclose(power.to_h_units(phys).pk, h.pk, rtol=1e-5)


def test_the_models_values_can_be_given():
    a = linear(K, 0.0, A_s=2.1e-9, **LCDM)
    b = linear(K, 0.0, A_s=2.1e-9, w0=-1, wa=0, Omega_k=0.0, omega_k=0.0, T_cmb=2.7255,
               N_eff=np.float64(3.044), Y_He="bbn", Omega_r=9e-5, **LCDM)
    assert np.array_equal(a.pk, b.pk) and a.params == b.params


def test_the_cosmology_is_left_alone():
    cosmology = dict(h=H, Omega_b=0.0493, Omega_cdm=0.2645, n_s=0.9649, A_s=2.1e-9)
    before = dict(cosmology)
    power.matter_linear(K, 0.0, cosmology, model="lcdm", units="h", backend="camb")
    assert cosmology == before


def test_flat_klcdm_is_lcdm():
    a = linear(K, 0.0, A_s=2.1e-9, **LCDM)
    b = linear(K, 0.0, A_s=2.1e-9, **{**LCDM, "model": "klcdm"}, Omega_k=0.0)
    assert np.array_equal(a.pk, b.pk)


def test_flat_kw0wacdm_is_w0wacdm():
    kw = dict(LCDM, w0=-0.9, wa=-0.3, A_s=2.1e-9)
    a = linear(K, 0.0, **{**kw, "model": "w0wacdm"})
    b = linear(K, 0.0, **{**kw, "model": "kw0wacdm"}, Omega_k=0.0)
    assert np.array_equal(a.pk, b.pk)


@pytest.mark.parametrize("kw, name, value", [
    (LCDM, "Omega_k", 0.05), (PHYS, "omega_k", 0.05 * H**2)])
def test_curvature(kw, name, value):
    k = K if name == "Omega_k" else K * H
    flat = linear(k, 0.0, A_s=2.1e-9, **kw)
    curved = linear(k, 0.0, A_s=2.1e-9, **{**kw, "model": "klcdm", name: value})
    assert curved.params[name] == value
    assert not np.allclose(curved.pk, flat.pk, rtol=1e-2)


def test_massive_neutrinos():
    nu = dict(m_nu=0.1, nu_hierarchy="degenerate")
    cb = linear(K, 0.0, A_s=2.1e-9, species="cb", **nu, **LCDM)
    m = linear(K, 0.0, A_s=2.1e-9, species="m", **nu, **LCDM)
    assert cb.species == "cb" and cb.params["nu_hierarchy"] == "degenerate"
    assert cb.pk[-1] / m.pk[-1] > 1.005  # neutrinos do not cluster there


def test_w0wa():
    ps = linear(K, 0.0, w0=-0.9, wa=-0.3, A_s=2.1e-9,
                            **{**LCDM, "model": "w0wacdm"})
    assert ps.params["de_model"] == "ppf" and ps.params["wa"] == -0.3


def test_a_s_over_sigma8(caplog):
    with caplog.at_level(logging.INFO, logger="pysif.power"):
        ps = linear(K, 0.0, A_s=2.1e-9, sigma8=0.5, **LCDM)
    assert "using A_s" in caplog.text
    assert all(rec.levelno == logging.INFO for rec in caplog.records)
    assert "A_s" in ps.params and "sigma8" not in ps.params


def test_cache(tmp_path):
    pysif.set_setting("pk_cache_enabled", True, persist=False)
    pysif.set_setting("pk_cache_directory", str(tmp_path), persist=False)
    try:
        a = linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        (entry,) = tmp_path.glob("*.npy")
        b = linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert np.array_equal(a.pk, b.pk) and a.params == b.params

        # The same numbers through _raw are the same entry.
        linear(K, [0.0, 1.0], sigma8=0.8, Omega_k=0.0,
                           **{**LCDM, "model": "klcdm"})
        assert len(list(tmp_path.glob("*.npy"))) == 1

        # Half a file is a miss, and is rewritten.
        entry.write_bytes(b"junk")
        c = linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert np.array_equal(a.pk, c.pk) and entry.stat().st_size > 100

        # A hit touches; an entry unused past the age is cleaned.
        old = time.time() - 40 * 86400
        os.utime(entry, (old, old))
        linear(K, [0.0, 1.0], sigma8=0.8, **LCDM)
        assert entry.stat().st_mtime > old + 86400
        os.utime(entry, (old, old))
        size = entry.stat().st_size
        assert pysif.clean("pk_cache") == {"files": 1, "bytes": size}
        assert not entry.exists()

        linear(K, 0.3, sigma8=0.8, cache=False, **LCDM)
        assert not list(tmp_path.glob("*.npy"))
    finally:
        pysif.set_setting("pk_cache_directory", None, persist=False)


@pytest.mark.parametrize("kw, error, match", [
    (dict(omega_cdm=0.2), ValueError, "expected the same"),
    (dict(Omega_cdm=None), ValueError, "missing the matter density"),
    (dict(Omega_b=None, Omega_cdm=None, Omega_m=0.3), ValueError,
     "missing Omega_b or omega_b, Omega_cdm or omega_cdm"),
    (dict(A_s=None), ValueError, "missing A_s, sigma8 or sigma12"),
    (dict(A_s=None, sigma8=0.8, sigma12=0.8), ValueError, "expected one, or A_s"),
    (dict(h=None), ValueError, "missing h"),
    (dict(n_s=None), ValueError, "missing n_s"),
    (dict(w0=-0.9), ValueError, "fixed by model='lcdm', -1.*Use model='w0wacdm'"),
    (dict(N_eff=3.046), ValueError, "N_eff: 3.046 .fixed by model='lcdm', 3.044"),
    (dict(model="w0wacdm", w0=-1.0), ValueError, "missing wa"),
    (dict(model="wcdm"), ValueError, "'w0wacdm' or 'kw0wacdm'"),
    (dict(Omega_k=0.01), ValueError, "Use model='klcdm'"),
    (dict(omega_k=0.01), ValueError, "Use model='klcdm'"),
    (dict(model="klcdm"), ValueError, "missing Omega_k or omega_k"),
    (dict(model="klcdm", Omega_k=0.0, w0=-0.9), ValueError, "Use model='kw0wacdm'"),
    (dict(model="w0wacdm", w0=-1.0, wa=0.0, Omega_k=0.01), ValueError,
     "Use model='kw0wacdm'"),
    (dict(model="kw0wacdm", Omega_k=0.0), ValueError, "missing w0, wa"),
    (dict(model="kw0wacdm", w0=-1.0, wa=0.0), ValueError, "missing Omega_k"),
    (dict(m_nu=0.1, species="m"), ValueError, "missing nu_hierarchy"),
    (dict(m_nu=0.1, nu_hierarchy="normal"), TypeError, "missing species"),
    (dict(m_nu=0.05, nu_hierarchy="inverted", species="cb"), ValueError,
     "below the inverted hierarchy's minimum"),
    (dict(units="hubble"), ValueError, "'h' or 'physical'"),
    (dict(sigma_8=0.8), ValueError, "did you mean sigma8"),
    (dict(species="x"), ValueError, "'cb' or 'm'"),
    (dict(h=-1), ValueError, r"h: -1 \(expected > 0\)"),
    (dict(n_s=float("nan")), ValueError, "finite"),
    (dict(h="0.7"), ValueError, "expected a number"),
    (dict(backend="class"), ValueError, "'camb'"),
    (dict(cache=1), TypeError, "True or False"),
])
def test_refusals(kw, error, match):
    args = {**LCDM, "A_s": 2.1e-9, **kw}
    args = {n: v for n, v in args.items() if v is not None}
    with pytest.raises(error, match=match):
        linear(K, 0.0, **args)


def test_cosmology_must_be_a_dict():
    with pytest.raises(TypeError, match="expected a dict"):
        power.matter_linear(K, 0.0, [0.3], model="lcdm", units="h", backend="camb")


@pytest.mark.parametrize("name", ["z", "cosmology", "model", "units", "backend"])
def test_required_arguments(name):
    args = dict(z=0.0, cosmology=dict(h=H, Omega_b=0.05, Omega_cdm=0.25, n_s=1, A_s=2e-9),
                model="lcdm", units="h", backend="camb")
    del args[name]
    with pytest.raises(TypeError, match=name):
        power.matter_linear(K, **args)


@pytest.mark.parametrize("k, z, match", [
    (np.logspace(-6, 0, 50), 0.0, "below CAMB's smallest k"),
    (K[::-1], 0.0, "expected ascending"),
    (K, -1.0, r"z: -1 \(expected finite > -1\)"),
    (K, [0.0, np.inf], r"z\[1\]"),
])
def test_refused_k_and_z(k, z, match):
    with pytest.raises(ValueError, match=match):
        linear(k, z, A_s=2.1e-9, **LCDM)


def test_negative_redshifts_grow_z0():
    ps = linear(K, [-0.5, 0.0, -0.5], sigma8=0.8, **LCDM)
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
    d = power._growth(1 / (1 + np.array([1.0, 2.0])), f0, omega, w0, wa)
    for zi, di in zip([1.0, 2.0], d):
        camb_ratio = pk[list(zc).index(zi), ik] / pk[list(zc).index(0.0), ik]
        assert di**2 == pytest.approx(camb_ratio, rel=2e-4)


def test_negative_redshift_with_massive_neutrinos():
    with pytest.raises(ValueError, match="growth scale-dependent"):
        linear(K, -0.2, A_s=2.1e-9, m_nu=0.1, nu_hierarchy="degenerate",
                           species="m", **LCDM)


def lcdm_growth(z, omega_m):
    """The matter + Lambda growing mode, as its closed integral."""
    from scipy.integrate import quad
    a, omega_l = 1 / (1 + z), 1 - omega_m
    integral, _ = quad(lambda x: (x / (omega_m + omega_l * x**3))**1.5, 0, a,
                       epsabs=0, epsrel=1e-11)
    return np.sqrt(omega_m / a**3 + omega_l) * integral


def test_rescale_without_radiation():
    ps = linear(K, 0.0, sigma8=0.8, **LCDM)
    z = [99.0, 0.0, 9.0, -0.5]
    out = power.rescale(ps, z, method="no-radiation")
    for zi, row in zip(z, out.pk):
        want = (lcdm_growth(zi, 0.3138) / lcdm_growth(0.0, 0.3138))**2
        assert np.allclose(row / ps.pk, want, rtol=1e-6)
    assert out.z.tolist() == z and np.array_equal(out.pk[1], ps.pk)
    one = power.rescale(ps, 99.0, method="no-radiation")
    assert one.z == 99.0 and np.allclose(one.pk, out.pk[0], rtol=1e-6)


@pytest.mark.parametrize("extra", [
    {}, dict(model="klcdm", Omega_k=0.05), dict(model="w0wacdm", w0=-0.9, wa=-0.3)])
def test_rescale_with_radiation_against_camb(extra):
    k = np.logspace(-1, 1, 50)  # well inside the horizon
    ps = linear(k, [0.0, 9.0, 99.0], A_s=2.1e-9, **{**LCDM, **extra})
    today = linear(k, 0.0, A_s=2.1e-9, **{**LCDM, **extra})
    out = power.rescale(today, [9.0, 99.0], method="radiation")
    assert np.allclose(out.pk[0], ps.pk[1], rtol=5e-4)
    assert np.allclose(out.pk[1], ps.pk[2], rtol=1e-3)
    none = power.rescale(today, 99.0, method="no-radiation")
    assert np.allclose(none.pk / ps.pk[2], 0.962, atol=2e-3)


def test_rescale_metadata_and_chain():
    ps = linear(K, 0.0, A_s=2.1e-9, **LCDM)
    mid = power.rescale(ps, 9.0, method="no-radiation")
    assert mid.params == {**ps.params, "rescaled_from_z": 0.0,
                          "rescaled_method": "no-radiation"}
    assert (mid.units, mid.kind, mid.species, mid.backend, mid.backend_version) == (
        ps.units, ps.kind, ps.species, ps.backend, ps.backend_version)
    end = power.rescale(mid, 99.0, method="no-radiation")
    assert end.params["rescaled_from_z"] == 0.0
    assert np.allclose(end.pk, power.rescale(ps, 99.0, method="no-radiation").pk, rtol=1e-6)
    with pytest.raises(ValueError, match="after a rescaling with 'no-radiation'"):
        power.rescale(mid, 99.0, method="radiation")


@pytest.mark.parametrize("method", ["no-radiation", "radiation"])
def test_rescale_units(method):
    h = power.rescale(linear(K, 0.0, A_s=2.1e-9, **LCDM), 49.0, method=method)
    phys = power.rescale(linear(K * H, 0.0, A_s=2.1e-9, **PHYS), 49.0,
                        method=method)
    assert phys.units == "physical"
    assert np.allclose(power.to_h_units(phys).pk, h.pk, rtol=1e-5)


RESCALE = {"Omega_b": 0.05, "Omega_cdm": 0.25}


def from_arrays(z=0.0, kind=None, **params):
    pk = np.ones(K.size) if np.ndim(z) == 0 else np.ones((len(z), K.size))
    return pysif.power_spectrum_from_numpy(K, pk, z=z, units="h", kind=kind,
                                           cosmology={**RESCALE, **params})


def test_rescale_spectrum_from_arrays():
    want = (lcdm_growth(50.0, 0.3) / lcdm_growth(2.0, 0.3))**2
    for z in (2.0, [2.0]):
        out = power.rescale(from_arrays(z=z), 50.0, method="no-radiation")
        assert np.allclose(out.pk, want, rtol=1e-6)


@pytest.mark.parametrize("ps, kw, error, match", [
    (dict(m_nu=0.1, h=0.7), {}, ValueError, "growth scale-dependent"),
    (dict(kind="matter_nonlinear"), {}, ValueError, "expected 'matter_linear'"),
    (dict(z=[0.0, 1.0]), {}, ValueError, r"2 redshifts \(expected 1\)"),
    (dict(w0=-0.5, wa=0.6), {}, ValueError, r"w0 \+ wa: 0.1 \(expected < 0\)"),
    (dict(Omega_k=-2.0), {}, ValueError, r"E\(z\)\^2"),
    ({}, dict(method="radiation"), ValueError, "missing h, T_cmb, N_eff"),
    ({}, dict(method="none"), ValueError, "'no-radiation' or 'radiation'"),
    ({}, dict(z=-1.0), ValueError, "expected finite > -1"),
])
def test_rescale_refusals(ps, kw, error, match):
    with pytest.raises(error, match=match):
        power.rescale(from_arrays(**ps), **{"z": 9.0, "method": "no-radiation", **kw})


def test_rescale_method_is_required():
    with pytest.raises(TypeError, match="method"):
        power.rescale(from_arrays(), 9.0)


def test_rescale_needs_the_cosmology():
    bare = pysif.power_spectrum_from_numpy(K, np.ones(K.size), z=0.0, units="h")
    with pytest.raises(ValueError, match="no cosmology. Give it as cosmology="):
        power.rescale(bare, 9.0, method="no-radiation")
    with pytest.raises(TypeError, match="expected PowerSpectrum"):
        power.rescale((K, K), 9.0, method="no-radiation")


def test_rescale_is_the_growth_factor():
    ps = linear(K, 1.0, A_s=2.1e-9, model="kw0wacdm", Omega_k=0.02, w0=-0.9, wa=0.1,
                **{n: v for n, v in LCDM.items() if n != "model"})
    out = power.rescale(ps, [0.0, 9.0], method="no-radiation")
    d = pysif.model.growth_factor([1.0, 0.0, 9.0], ps.params, normalised=True)
    np.testing.assert_allclose(out.pk, np.outer((d[1:] / d[0])**2, ps.pk), rtol=1e-6)


def test_rescale_and_convert_with_a_cosmology(caplog):
    bare = pysif.power_spectrum_from_numpy(K, np.ones(K.size), z=0.0, units="h")
    given = dict(h=0.7, omega_m=0.3 * 0.49)
    out = power.rescale(bare, 50.0, method="no-radiation", cosmology=given)
    want = (lcdm_growth(50.0, 0.3) / lcdm_growth(0.0, 0.3))**2
    assert np.allclose(out.pk, want, rtol=1e-6)
    # carried along, so asked for once
    assert out.params == {**given, "rescaled_from_z": 0.0,
                          "rescaled_method": "no-radiation"}
    assert np.allclose(power.to_physical(out).k, K * 0.7)
    phys = power.to_physical(bare, given)
    assert phys.params == given and np.allclose(power.to_h_units(phys).pk, bare.pk)
    assert bare.params == {} and not caplog.records

    # A spectrum's own cosmology is used whatever is given.
    own = from_arrays()
    a = power.rescale(own, 9.0, method="no-radiation")
    b = power.rescale(own, 9.0, method="no-radiation", cosmology=dict(Omega_m=0.3))
    assert not caplog.records
    c = power.rescale(own, 9.0, method="no-radiation", cosmology=dict(Omega_m=0.4))
    assert "Omega_m: 0.4, but the power spectrum has 0.3" in caplog.text
    assert np.array_equal(a.pk, b.pk) and np.array_equal(a.pk, c.pk)
    with pytest.raises(ValueError, match="h"):
        power.to_physical(own, dict(h=0.7))
    with pytest.raises(ValueError, match="did you mean"):
        power.rescale(own, 9.0, method="no-radiation", cosmology=dict(Omega_M=0.4))


def test_missing_backend(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "camb", None)
    with pytest.raises(ImportError, match="pip install camb"):
        linear(K, 0.0, A_s=2.1e-9, **LCDM)
    monkeypatch.setitem(sys.modules, "CosmoBolognaLib", None)
    with pytest.raises(ImportError, match="CosmoBolognaLib not installed"):
        linear(K, 0.0, A_s=2.1e-9, **{**LCDM, "backend": "cbl_emulator"})


def test_clean_targets():
    with pytest.raises(ValueError, match="'pk_cache' or 'scratch'"):
        pysif.clean(("pk",))
    with pytest.raises(ValueError, match="expected >= 0"):
        pysif.clean(max_age_days=-1)
