# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.model.sigma and radius_from_peak_height: shapes, signs and refusals.
The values themselves are tested in C (tests/test_vsf_models.c)."""

import numpy as np
import pysif
import pytest

K = np.logspace(-5, 2, 2000)
PK = 20.0 * K ** -2.0


def radius(nu, delta=-2.7, **kwargs):
    return pysif.model.radius_from_peak_height(K, PK, delta, nu, **kwargs)


def test_scalar_in_scalar_out_and_shape_kept():
    assert np.ndim(radius(1.5)) == 0
    assert radius(np.full((2, 3), 1.5)).shape == (2, 3)


def test_inverts_sigma():
    nu = np.array([1.0, 2.0, 4.0])
    r = radius(nu)
    sigma = pysif.model.sigma(K, PK, r)
    np.testing.assert_allclose(2.7 / sigma, nu, rtol=1e-5)


def test_sign_of_delta_ignored():
    assert radius(2.0, delta=2.7) == radius(2.0)


def test_own_grid():
    grid = np.logspace(-0.5, 2, 20)
    np.testing.assert_allclose(radius(2.0, radii=grid), radius(2.0), rtol=1e-5)


def test_sigma():
    r = np.array([[2.0, 8.0]])
    got = pysif.model.sigma(K, PK, r)
    assert got.shape == r.shape and np.ndim(pysif.model.sigma(K, PK, 8.0)) == 0
    # P = A / k^2 under a top-hat: sigma^2 = (3 / 5) A / (2 pi R).
    np.testing.assert_allclose(got[0], np.sqrt(0.6 * 20.0 / (2 * np.pi * r[0])),
                               rtol=2e-3)
    with pytest.raises(ValueError, match="positive"):
        pysif.model.sigma(K, PK, -1.0)


@pytest.mark.parametrize("kwargs, message", [
    (dict(nu=0.0), "positive"),
    (dict(nu=1.0, delta=0.0), "non-zero"),
    (dict(nu=1e6), "no radius"),
    (dict(nu=1.0, radii=[5.0]), "at least two"),
    (dict(nu=1.0, radii=[5.0, 1.0]), "strictly increasing"),
    (dict(nu=1.0, window="sharp"), "window"),
])
def test_refusals(kwargs, message):
    with pytest.raises(ValueError, match=message):
        radius(**kwargs)
