# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.model.comoving_distance, Field.units and
Field.convert_sky_coordinates: that the arguments reach the C side as meant,
and that a field still holding sky coordinates is refused, with a message
that says so, by everything that reads positions as lengths. The distances
themselves are tested in C (tests/test_cosmology.c)."""

import numpy as np
import pysif
import pytest

DH = 2997.92458  # Mpc/h


def eds(z):
    return 2 * DH * (1 - 1 / np.sqrt(1 + z))


# --- distances ---

def test_closed_form():
    z = np.array([0.0, 0.5, 1.0, 3.0])
    d = pysif.model.comoving_distance(z, dict(Omega_m=1.0))
    np.testing.assert_allclose(d, eds(z), rtol=1e-12)


def test_scalar_in_scalar_out_and_shape_kept():
    assert isinstance(pysif.model.comoving_distance(1.0, dict(Omega_m=0.3)), float)
    assert pysif.model.comoving_distance(np.ones((2, 3)), dict(Omega_m=0.3)).shape == (2, 3)


def test_flat_by_default():
    def d(**cosmology):
        return pysif.model.comoving_distance(1.0, cosmology)
    assert d(Omega_m=0.31) == d(Omega_m=0.31, Omega_k=0.0) == d(Omega_m=0.31, Omega_k=None)
    assert d(Omega_m=0.31, Omega_k=0.1) != d(Omega_m=0.31)


def test_one_dict_for_everything():
    """The forms of a density, and what a distance has no use for."""
    want = pysif.model.comoving_distance(1.0, dict(Omega_m=0.31))
    for cosmology in (
            dict(Omega_b=0.05, Omega_cdm=0.26),
            dict(h=0.7, omega_b=0.05 * 0.49, Omega_cdm=0.26),
            dict(h=0.7, omega_m=0.31 * 0.49),
            dict(Omega_m=np.float32(0.31).astype(float).round(6), n_s=0.96, A_s=2e-9,
                 sigma8=np.array(0.8), nu_hierarchy="normal", Y_He="bbn")):
        assert pysif.model.comoving_distance(1.0, cosmology) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("z, cosmology, error, message", [
    (-0.5, dict(Omega_m=0.3), ValueError, "redshift"),
    (float("nan"), dict(Omega_m=0.3), ValueError, "redshift"),
    (1.0, dict(Omega_m=-0.3), ValueError, r"cosmology: Omega_m: -0.3 \(expected >= 0"),
    (1.0, dict(Omega_m=0.3, w0=float("inf")), ValueError, "finite"),
    (3.0, dict(Omega_m=0.0, Omega_k=-2.0), ValueError, "expansion history"),
    (1.0, dict(omega_m=0.3), ValueError, "Give h, or the fraction as Omega_m"),
    (1.0, dict(Omega_m=0.3, Omega_de=0.7), ValueError, "Give Omega_k"),
    (1.0, dict(Omega_M=0.3), ValueError, r"did you mean Omega_m\?"),
    (1.0, dict(h=0.7, omega_b=0.02, Omega_b=0.05, Omega_m=0.3), ValueError,
     "expected the same"),
    (1.0, {}, ValueError, "missing the matter density"),
    (1.0, dict(Omega_m="0.3"), ValueError, "expected a number"),
    (1.0, dict(Omega_m=True), TypeError, "expected a number"),
    (1.0, {1: 0.3}, TypeError, "expected a parameter name"),
    (1.0, 0.3, TypeError, "expected a dict"),
])
def test_distance_refusals(z, cosmology, error, message):
    with pytest.raises(error, match=message):
        pysif.model.comoving_distance(z, cosmology)


# --- functions of redshift ---

M = pysif.model
FUNCTIONS = {
    "expansion_rate": M.expansion_rate, "hubble_rate": M.hubble_rate,
    "Omega_m": M.Omega_m, "growth_rate": M.growth_rate,
    "growth_factor": lambda z, c: M.growth_factor(z, c, normalised=False)}
Z = np.array([1100.0, 99.0, 9.0, 1.0, 0.5, 0.0, -0.5, -0.9])


@pytest.mark.parametrize("name", FUNCTIONS)
def test_number_or_array(name):
    f, c = FUNCTIONS[name], dict(Omega_m=0.3, h=0.7)
    one = f(1, c)
    assert isinstance(one, float)
    assert f([0.5, 1.0], c)[1] == f((9, 1), c)[1] == one
    assert f(np.full((2, 3), 1, np.float32), c).shape == (2, 3)
    assert f([], c).shape == (0,)
    for z in (-1.0, [0.0, float("nan")]):
        with pytest.raises(ValueError, match=r"z: .* \(expected finite > -1\)"):
            f(z, c)
    with pytest.raises(ValueError, match="missing the matter density"):
        f(1.0, dict(h=0.7))
    with pytest.raises(TypeError, match="expected a dict"):
        f(1.0, 0.3)


def test_rates():
    c = dict(Omega_m=0.3, Omega_k=0.1, Omega_r=1e-4, w0=-0.9, wa=0.2, h=0.7)
    a = 1 / (1 + Z[:-1])
    e2 = (0.3 * a**-3 + 0.1 * a**-2 + 1e-4 * a**-4 +
          0.5999 * a**(-3 * 0.3) * np.exp(-0.6 * (1 - a)))
    np.testing.assert_allclose(M.expansion_rate(Z[:-1], c), np.sqrt(e2), rtol=1e-13)
    np.testing.assert_allclose(M.hubble_rate(Z[:-1], c), 70 * np.sqrt(e2), rtol=1e-13)
    np.testing.assert_allclose(M.Omega_m(Z[:-1], c), 0.3 * a**-3 / e2, rtol=1e-13)
    with pytest.raises(ValueError, match="missing h"):
        M.hubble_rate(0.0, dict(Omega_m=0.3))


def test_growth_closed_forms():
    quad = pytest.importorskip("scipy.integrate").quad
    hyp2f1 = pytest.importorskip("scipy.special").hyp2f1
    a = 1 / (1 + Z)
    # flat LambdaCDM
    def flat(a):
        return a * hyp2f1(1 / 3, 1, 11 / 6, -0.7 / 0.3 * a**3)
    c = dict(Omega_m=0.3)
    np.testing.assert_allclose(M.growth_factor(Z, c, False), flat(a), rtol=1e-9)
    np.testing.assert_allclose(M.growth_factor(Z, c, True), flat(a) / flat(1.0), rtol=1e-9)
    # curved LambdaCDM (Heath 1977)
    def e(a):
        return np.sqrt(0.3 * a**-3 + 0.1 * a**-2 + 0.6)
    want = [0.75 * e(x) * quad(lambda t: (t * e(t))**-3, 0, x, epsabs=0, epsrel=1e-11)[0]
            for x in a]
    c = dict(Omega_m=0.3, Omega_k=0.1)
    np.testing.assert_allclose(M.growth_factor(Z, c, False), want, rtol=1e-9)
    # f is the slope of D
    x, h = 0.7, 1e-4
    lo, hi = M.growth_factor([(1 + x) * np.exp(h) - 1, (1 + x) * np.exp(-h) - 1], c, True)
    assert M.growth_rate(x, c) == pytest.approx(np.log(hi / lo) / (2 * h), rel=1e-7)


def test_growth_w0wa_and_radiation():
    solve_ivp = pytest.importorskip("scipy.integrate").solve_ivp
    m, k, r, w0, wa = 0.3, -0.05, 9e-5, -0.8, 0.2

    def rhs(x, y):
        a = np.exp(x)
        w = w0 + wa * (1 - a)
        de = (1 - m - k - r) * a**(-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
        e2 = m * a**-3 + k * a**-2 + r * a**-4 + de
        de2 = -3 * m * a**-3 - 2 * k * a**-2 - 4 * r * a**-4 - 3 * (1 + w) * de
        return [y[1], -(2 + de2 / (2 * e2)) * y[1] + 1.5 * m * a**-3 / e2 * y[0]]
    x = -np.log1p(Z)
    y = solve_ivp(rhs, (np.log(1e-9), x[-1]), [1e-9 + 2 / 3 * r / m, 1e-9], t_eval=x,
                  method="DOP853", rtol=1e-12, atol=1e-20).y
    c = dict(Omega_m=m, Omega_k=k, Omega_r=r, w0=w0, wa=wa)
    np.testing.assert_allclose(M.growth_factor(Z, c, False), y[0], rtol=1e-8)
    np.testing.assert_allclose(M.growth_rate(Z, c), y[1] / y[0], rtol=1e-6)


def test_growth_refusals():
    c = dict(Omega_m=0.3, h=0.7)
    with pytest.raises(TypeError, match="normalised"):
        M.growth_factor(0.0, c)
    with pytest.raises(TypeError, match="expected True or False"):
        M.growth_factor(0.0, c, 1)
    assert M.growth_factor(0.0, c, np.bool_(True)) == 1.0
    for f in (M.growth_rate, FUNCTIONS["growth_factor"]):
        with pytest.raises(ValueError, match="m_nu: 0.1 .*growth scale-dependent"):
            f(0.0, dict(c, m_nu=0.1))
        with pytest.raises(ValueError, match=r"w0 \+ wa: 0.1"):
            f(0.0, dict(c, w0=-0.5, wa=0.6))
        with pytest.raises(ValueError, match=r"E\(z\)\^2"):
            f(3.0, dict(Omega_m=0.01, Omega_k=-2.0))
    # The others count the neutrinos as matter.
    nu = dict(h=0.7, Omega_b=0.05, Omega_cdm=0.25, m_nu=0.1)
    assert M.Omega_m(0.0, nu) == pytest.approx(0.3 + 0.1 / 93.04 / 0.49)


# --- units and conversion ---

def sky(ra, dec, z, **kwargs):
    return pysif.field_from_numpy(
        ra=np.asarray(ra, dtype=pysif.real), dec=np.asarray(dec, dtype=pysif.real),
        z=np.asarray(z, dtype=pysif.real), **kwargs)


def test_units_default_and_relabel():
    f = pysif.field_from_numpy(*np.ones((3, 4), dtype=pysif.real))
    assert f.units == "cartesian"
    f.units = "sky"
    assert f.units == "sky"
    with pytest.raises(ValueError):
        f.units = "galactic"


def test_names_say_what_the_positions_are():
    ones = np.ones(4, dtype=pysif.real)
    assert pysif.field_from_numpy(ra=ones, dec=ones, z=ones).units == "sky"
    with pytest.raises(ValueError, match="not some of each"):
        pysif.field_from_numpy(x=ones, dec=ones, z=ones)
    with pytest.raises(ValueError, match="ra, dec and z"):
        pysif.field_from_numpy(ra=ones, dec=ones)
    with pytest.raises(ValueError, match="x, y and z"):
        pysif.field_from_numpy(ones, ones)


def test_conversion_follows_pyrecon():
    rng = np.random.default_rng(3)
    ra, dec = rng.uniform(0, 360, 500), rng.uniform(-90, 90, 500)
    z = rng.uniform(0, 2, 500)
    w = rng.uniform(0.5, 1.5, 500)
    f = sky(ra, dec, z, weights=w)
    f.convert_sky_coordinates(dict(Omega_m=0.31))

    # pyrecon.utils.sky_to_cartesian, written out
    d = pysif.model.comoving_distance(z.astype(pysif.real), dict(Omega_m=0.31))
    r, t = np.radians(ra.astype(pysif.real)), np.radians(dec.astype(pysif.real))
    want = d * np.array([np.cos(t) * np.cos(r), np.cos(t) * np.sin(r), np.sin(t)])

    assert f.units == "cartesian"
    np.testing.assert_allclose(np.array([f.x, f.y, f.z]), want, atol=1e-3)
    np.testing.assert_array_equal(f.weights, w.astype(pysif.real))


def test_conversion_refusals_leave_the_field():
    f = sky([10.0, 20.0], [0.0, 95.0], [0.5, 0.6])
    with pytest.raises(ValueError,
                       match=r"1 dec outside \[-90, 90\].*first: particle 1"):
        f.convert_sky_coordinates(dict(Omega_m=0.3))
    assert f.units == "sky" and f.y[1] == np.float32(95.0)

    g = pysif.field_from_numpy(*np.ones((3, 2), dtype=pysif.real))
    with pytest.raises(ValueError, match="already holds Cartesian"):
        g.convert_sky_coordinates(dict(Omega_m=0.3))


# --- refusals of a sky field ---

@pytest.fixture
def sky_field():
    return sky([10.0, 20.0, 30.0], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3])


@pytest.mark.parametrize("action", [
    lambda f: f.translate((1.0, 1.0, 1.0)),
    lambda f: f.sort_morton(),
    lambda f: f.refresh_bounds(),
    lambda f: pysif.Grid(16, 100.0).assign_cic(f),
    lambda f: pysif.ChainMesh(4, 100.0, f),
    lambda f: pysif.finders.survey_box(f, f, np.array([5.0], pysif.real)),
], ids=["translate", "sort_morton", "refresh_bounds", "assign_cic",
        "ChainMesh", "survey_box"])
def test_sky_field_refused(sky_field, action):
    with pytest.raises(ValueError, match="sky coordinates"):
        action(sky_field)
