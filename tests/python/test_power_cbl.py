# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.power with backend='cbl_emulator': the spectra against a direct
CosmoBolognaLib call and CAMB, the normalisations, and every refusal (a
CosmoBolognaLib error aborts the process, so each one must be caught first)."""

import numpy as np
import pytest

import pysif
from pysif import power

cbl = pytest.importorskip("CosmoBolognaLib")

H = 0.6736
OB, OC = 0.02237, 0.12
K = np.geomspace(3e-4, 10.0, 300)  # 1/Mpc
PHYS = dict(h=H, omega_b=OB, omega_cdm=OC, n_s=0.9649, model="lcdm", units="physical",
            backend="cbl_emulator")
LCDM = dict(h=H, Omega_b=OB / H**2, Omega_cdm=OC / H**2, n_s=0.9649, model="lcdm",
            units="h", backend="cbl_emulator")


def linear(k, z, **kw):
    """matter_linear(), with the cosmology's parameters among the arguments."""
    args = {n: kw.pop(n) for n in ("model", "units", "backend", "species", "cache")
            if n in kw}
    return power.matter_linear(k, z, kw, **args)


@pytest.fixture(autouse=True)
def no_cache():
    pysif.set_setting("pk_cache_enabled", False, persist=False)
    yield
    pysif.set_setting("pk_cache_enabled", None, persist=False)


def direct(z, ok=0.0, w0=-1.0, wa=0.0):
    """The same spectrum from CosmoBolognaLib itself, in Mpc^3."""
    c = cbl.cosmology.kw0waCDM("Planck18")
    for name, v in (("Omega_baryon", OB / H**2), ("Omega_CDM", OC / H**2), ("h", H),
                    ("Omega_radiation", power._omega_r(2.7255, 3.044) / H**2),
                    ("Omega_k", ok), ("n_spec", 0.9649), ("scalar_amp", 2.1e-9),
                    ("w0", w0), ("wa", wa)):
        c.set_parameter(name, v)
    pk = cbl.cosmology.PkXi(c).Pk_matter((K / H).tolist(), "CAMB_emulated", False,
                                         z, False, "test", 0)
    return np.asarray(pk) / H**3


@pytest.mark.parametrize("z", [0.0, 1.5])
def test_matches_cbl(z):
    ps = linear(K, z, A_s=2.1e-9, **PHYS)
    assert ps.backend == "cbl_emulator" and ps.units == "physical"
    assert np.allclose(ps.pk, direct(z), rtol=1e-6)


def test_curved_matches_cbl():
    ps = linear(K, 0.7, A_s=2.1e-9, omega_k=0.02 * H**2,
                            **{**PHYS, "model": "klcdm"})
    assert np.allclose(ps.pk, direct(0.7, ok=0.02), rtol=1e-6)


def test_w0wa_matches_cbl():
    ps = linear(K, 0.7, A_s=2.1e-9, w0=-0.9, wa=-0.3,
                            **{**PHYS, "model": "w0wacdm"})
    assert np.allclose(ps.pk, direct(0.7, w0=-0.9, wa=-0.3), rtol=1e-6)


def test_curved_w0wa_matches_cbl():
    ps = linear(K, 0.7, A_s=2.1e-9, omega_k=0.02 * H**2, w0=-0.9, wa=-0.3,
                            **{**PHYS, "model": "kw0wacdm"})
    assert np.allclose(ps.pk, direct(0.7, ok=0.02, w0=-0.9, wa=-0.3), rtol=1e-6)


def test_close_to_camb():
    """Within 1%: the emulator follows CosmoBolognaLib's own CAMB, 0.8% below
    pycamb at the first BAO trough."""
    pytest.importorskip("camb")
    kw = dict(PHYS, A_s=2.1e-9)
    emu = linear(K, [0.0, 1.0], **kw)
    ref = linear(K, [0.0, 1.0], **{**kw, "backend": "camb"})
    assert np.allclose(emu.pk, ref.pk, rtol=1e-2)


def test_units_agree():
    a = linear(K / H, 0.5, A_s=2.1e-9, **LCDM)
    b = linear(K, 0.5, A_s=2.1e-9, **PHYS)
    assert a.units == "h"
    assert np.allclose(a.pk, b.pk * H**3, rtol=1e-6)


@pytest.mark.parametrize("kw, R, sigma", [(LCDM, 8.0, "sigma8"), (PHYS, 12.0, "sigma12")])
def test_sigma_normalisation(kw, R, sigma):
    k = np.geomspace(2e-4, 70.0, 3000) / (1.0 if sigma == "sigma12" else H)
    ps = linear(k, [2.0, 0.0], **{sigma: 0.8}, **kw)
    assert pysif.model.sigma(ps.k, ps.pk[1], R) == pytest.approx(0.8, rel=2e-3)


def test_redshifts_and_negative_z():
    ps = linear(K, [1.0, -0.5, 0.0, 1.0], A_s=2.1e-9, **PHYS)
    assert np.array_equal(ps.pk[0], ps.pk[3])
    ratio = ps.pk[1] / ps.pk[2]
    assert np.allclose(ratio, ratio[0], rtol=1e-6) and ratio[0] > 1.5


def test_not_cached(tmp_path):
    pysif.set_setting("pk_cache_directory", str(tmp_path), persist=False)
    pysif.set_setting("pk_cache_enabled", True, persist=False)
    try:
        linear(K, 0.0, A_s=2.1e-9, **PHYS)
    finally:
        pysif.set_setting("pk_cache_directory", None, persist=False)
    assert not list(tmp_path.glob("*.npy"))


@pytest.mark.parametrize("kw, match", [
    (dict(m_nu=0.06), "m_nu: 0.06 \\(expected 0 with backend='cbl_emulator'\\)"),
    (dict(omega_b=0.04), "omega_b: 0.04 \\(expected 0.01361 to 0.03176, the emulator's"),
    (dict(omega_cdm=0.01), "omega_cdm: 0.01"),
    (dict(omega_k=-0.2 * H**2), "omega_k: .* \\(expected > "),
])
def test_refusals(kw, match):
    if "m_nu" in kw:
        kw = dict(kw, nu_hierarchy="degenerate", species="m")
    with pytest.raises(ValueError, match=match):
        linear(K, 0.0, A_s=2.1e-9,
                           **{**PHYS, "model": "klcdm", "omega_k": 0.0, **kw})


def test_training_range_in_h_units():
    with pytest.raises(ValueError, match="Omega_b: 0.1 .* at h = 0.6736"):
        linear(K, 0.0, A_s=2.1e-9, **{**LCDM, "Omega_b": 0.1})


@pytest.mark.parametrize("k, z, match", [
    (np.geomspace(1e-4, 1, 10), 0.0, "k\\[0\\]: 0.0001 1/Mpc \\(expected >= 0.00015"),
    (np.geomspace(1e-2, 100, 10), 0.0, "k\\[-1\\]: 100 1/Mpc \\(expected <= 75"),
    (K, 1e4, "z: 10000 \\(expected <= 9999"),
])
def test_refused_k_and_z(k, z, match):
    with pytest.raises(ValueError, match=match):
        linear(k, z, A_s=2.1e-9, **PHYS)


def test_expansion_must_stay_positive():
    with pytest.raises(ValueError, match="E\\(z\\)\\^2: .* \\(expected > 0\\)"):
        # closed, and its dark energy decays in the future
        linear(K, -0.9, A_s=2.1e-9, omega_k=-0.1 * H**2, w0=-0.5, wa=-1.0,
               **{**PHYS, "model": "kw0wacdm"})


@pytest.mark.parametrize("sigma", ["sigma8", "sigma12"])
def test_sigma_in_either_units(sigma):
    h = linear(K, 0.0, **{sigma: 0.8}, **LCDM)
    phys = linear(K * H, 0.0, **{sigma: 0.8}, **{**LCDM, "units": "physical"})
    assert np.allclose(power.to_h_units(phys).pk, h.pk, rtol=1e-6)
