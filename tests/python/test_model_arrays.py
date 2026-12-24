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


def test_bbks_g_broadcasts():
    assert isinstance(M.bbks_g(0.5, 1.0), float)
    gamma, w = [[0.4], [0.6]], [1.0, 2.0, 3.0]
    out = M.bbks_g(gamma, w, g="exact")
    assert out.shape == (2, 3)
    assert out.tolist() == [[M.bbks_g(g, x, g="exact") for x in w]
                            for g in (0.4, 0.6)]
    with pytest.raises(ValueError, match=r"gamma\[1\]: 1.2 \(expected 0 <"):
        M.bbks_g([0.5, 1.2], 2.0)
    with pytest.raises(ValueError, match="broadcast"):
        M.bbks_g([0.4, 0.5], [1.0, 2.0, 3.0])
