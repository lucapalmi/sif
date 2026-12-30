# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Model functions of a number take arrays too: a number in, a float out; an
array in, an array of the same shape out, element by element."""

import numpy as np
import pytest

import pysif.model as M


@pytest.mark.parametrize("fn, values, kw", [
    (M.spherical_map_linear, [-0.9, -0.5, -0.1], {}),
    (M.spherical_map_linear, [-0.9, -0.5, -0.1],
     {"linearisation": "exact", "cosmology": {"Omega_m": 0.3}, "z": 0.5}),
    (M.spherical_map_nonlinear, [-3.0, -1.0, -0.2], {"linearisation": "eds"}),
])
def test_spherical_map_arrays(fn, values, kw):
    assert isinstance(fn(values[0], **kw), float)
    expected = [fn(v, **kw) for v in values]
    assert fn(values, **kw).tolist() == expected
    grid = np.array([values, values[::-1]])
    out = fn(grid, **kw)
    assert out.shape == (2, 3)
    assert out[1].tolist() == expected[::-1]
    assert fn(np.array([]), **kw).shape == (0,)


def test_spherical_map_round_trip():
    delta_nl = np.linspace(-0.95, -0.05, 19)
    delta_l = M.spherical_map_linear(delta_nl, linearisation="exact",
                                      cosmology={"Omega_m": 0.3}, z=0.0)
    assert M.spherical_map_nonlinear(delta_l, linearisation="exact",
                                      cosmology={"Omega_m": 0.3}, z=0.0) == \
        pytest.approx(delta_nl, rel=1e-6)


def test_spherical_map_array_errors():
    with pytest.raises(ValueError,
                       match=r"delta_nonlinear\[1, 1\]: 0.1 \(expected -1 <"):
        M.spherical_map_linear([[-0.5, -0.2], [-0.3, 0.1]])
    with pytest.raises(ValueError, match=r"delta_linear: 0.2 \(expected < 0\)"):
        M.spherical_map_nonlinear(0.2)


BBKS_K = np.logspace(-4, 1, 500)
BBKS_PK = 200.0 * BBKS_K ** -2.0


def test_bbks_shapes():
    radii = [5.0, 10.0, 20.0]
    n = M.bbks_number_density_cumulative(BBKS_K, BBKS_PK, radii, -1.0)
    assert n.shape == (3,) and np.all(n > 0)
    d = M.bbks_number_density_differential(BBKS_K, BBKS_PK, 5.0, [1.0, 2.0],
                                           g="exact")
    assert d.shape == (2,) and np.all(d > 0)
    vsf = M.size_function_bbks(BBKS_K, BBKS_PK, radii, -1.0)
    per_r = M.size_function_bbks(BBKS_K, BBKS_PK, radii, -1.0, units="r")
    np.testing.assert_allclose(per_r.values * radii, vsf.values, rtol=1e-5)


@pytest.mark.parametrize("args, message", [
    ((BBKS_K, BBKS_PK[:-1], [5.0, 10.0], -1.0), "same length"),
    ((BBKS_K, BBKS_PK, [10.0, 5.0], -1.0), "strictly increasing"),
    ((BBKS_K, BBKS_PK, [5.0], -1.0), "at least two radii"),
    ((BBKS_K, BBKS_PK, [-5.0, 5.0], -1.0), "positive"),
    ((BBKS_K[::-1], BBKS_PK, [5.0, 10.0], -1.0), "strictly increasing"),
])
def test_bbks_refusals(args, message):
    with pytest.raises(ValueError, match=message):
        M.size_function_bbks(*args)


def test_bbks_short_table_warning(caplog):
    short = BBKS_K < 0.2
    M.bbks_number_density_cumulative(BBKS_K[short], BBKS_PK[short],
                                     [5.0, 100.0], -1.0)
    assert caplog.text.count("P(k) table too short") == 1
    assert "1 of 2 radii" in caplog.text and "k = 2 (10/R)" in caplog.text
    caplog.clear()
    enough = BBKS_K < 2.05
    M.bbks_number_density_cumulative(BBKS_K[enough], BBKS_PK[enough],
                                     [5.0, 100.0], -1.0)
    assert not caplog.records
