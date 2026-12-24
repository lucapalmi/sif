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
