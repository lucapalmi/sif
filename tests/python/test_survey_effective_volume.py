# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.measure.survey_effective_volume() and size_function_survey(): the
effective volume of footprints whose answer is known, and a size function
that recovers the density of voids cut by the footprint."""

import numpy as np
import pysif
import pytest

BOX, N_GRID = 200.0, 64
CELL = BOX / N_GRID
# A cube of exactly 32 grid nodes, 100 across: its randoms reach nodes 16-47.
LO, SIDE = 16 * CELL - CELL / 2, 32 * CELL


def reach(r):
    """How far along an axis the finder's footprint lattice reaches for a void
    of radius r (survey_void_footprint): its outermost point inside the
    sphere, h/2 off the other two axes."""
    h = max(r / 8, CELL / 2)
    a = (np.arange(int(2 * r / h) + 1) + 0.5) * h
    return a[a**2 + h**2 / 2 <= r**2].max()


def node(x):
    return np.floor(x / CELL + 0.5)


def whole_in_cube(c, r):
    """Footprint 1 in the cube, as the finder reads it: every lattice point
    on one of the cube's nodes, 16-47."""
    m = np.asarray([reach(x) for x in np.atleast_1d(r)])[:, None]
    return np.all((node(c - m) >= 16) & (node(c + m) <= 47), axis=1)


def mesh_of(points):
    field = pysif.field_from_numpy(*points.astype(pysif.real).T)
    return pysif.ChainMesh(16, BOX, field)


@pytest.fixture(scope="module")
def cube():
    rng = np.random.default_rng(7)
    return mesh_of(LO + SIDE * rng.random((1_000_000, 3)))


@pytest.fixture(scope="module")
def grid():
    return pysif.Grid(n_cells=N_GRID, box_length=BOX)


def test_cube_any_footprint_is_the_cube(cube, grid):
    v = pysif.measure.survey_effective_volume(cube, grid, [5.0, 20.0], 0.0)
    np.testing.assert_allclose(v, SIDE**3, rtol=1e-6)


@pytest.mark.parametrize("subcell", [1, 2, 3])
def test_cube_whole_spheres(cube, grid, subcell):
    radii = np.array([2.0, 5.0, 10.0, 20.0, 30.0])
    v = pysif.measure.survey_effective_volume(cube, grid, radii, 1.0,
                                              subcell=subcell)
    # the centres V_eff tries, subcell per cell along each axis, that the
    # finder would read as whole inside
    o = (np.arange(subcell) + 0.5) / subcell - 0.5
    x = ((np.arange(N_GRID)[:, None] + o) * CELL).ravel()
    # (a lattice point can land exactly on a node boundary: either way is right)
    for vi, r in zip(v, radii):
        k = [np.count_nonzero((node(x - reach(r) - e) >= 16) &
                              (node(x + reach(r) + e) <= 47))
             for e in (1e-6, -1e-6)]
        assert (k[0] * CELL / subcell) ** 3 * (1 - 1e-6) <= vi
        assert vi <= (k[1] * CELL / subcell) ** 3 * (1 + 1e-6)
    # and, to the lattice, a sphere clear of every face
    np.testing.assert_allclose(v, (SIDE - 2 * radii) ** 3, rtol=0.35)


def test_falls_with_radius_and_footprint(cube, grid):
    radii = np.geomspace(4.0, 40.0, 8)
    half = pysif.measure.survey_effective_volume(cube, grid, radii, 0.5)
    whole = pysif.measure.survey_effective_volume(cube, grid, radii, 1.0)
    assert np.all(np.diff(half) < 0) and np.all(np.diff(whole) < 0)
    assert np.all(whole < half)


def test_shell_matches_survey_volume():
    # a spherical shell about the centre: separable, so survey_volume is exact
    rng = np.random.default_rng(3)
    n = 2_000_000
    u = rng.normal(size=(n, 3))
    r = (30.0**3 + (90.0**3 - 30.0**3) * rng.random(n)) ** (1 / 3)
    points = BOX / 2 + u * (r / np.linalg.norm(u, axis=1))[:, None]
    field = pysif.field_from_numpy(*points.astype(pysif.real).T)
    expected = pysif.measure.survey_volume(field, observer=(BOX / 2,) * 3)
    grid = pysif.Grid(n_cells=128, box_length=BOX)
    v = pysif.measure.survey_effective_volume(
        pysif.ChainMesh(16, BOX, field), grid, [2.0], 0.0)
    assert v[0] == pytest.approx(expected, rel=0.03)


def test_size_function_recovers_the_density(cube, grid):
    # voids uniform in the cube and in ln R; those whole inside are kept
    rng = np.random.default_rng(11)
    n = 40_000
    r = np.exp(rng.uniform(np.log(5.0), np.log(20.0), n))
    c = LO + SIDE * rng.random((n, 3))
    inside = whole_in_cube(c, r)
    fp = np.where(inside, 1.0, 0.5)
    cat = pysif.catalogue_from_numpy(*c.T, r, footprint=fp, footprint_shell=fp)

    vsf = pysif.measure.size_function_survey(cat, cube, grid, 5, 1.0,
                                             r_min=5.0, r_max=20.0)
    truth = n / SIDE**3 / np.log(4.0)
    assert vsf.counts.sum() == inside.sum()
    np.testing.assert_allclose(vsf.values, truth, rtol=0.08)
    assert np.all(vsf.poisson_error > 0)

    # the same weights by hand: V_eff on 4 steps a bin, log-log in between
    ladder = np.geomspace(5.0, 20.0, 21)
    lv = pysif.measure.survey_effective_volume(cube, grid, ladder, 1.0)
    v = np.exp(np.interp(np.log(r[inside]), np.log(ladder), np.log(lv)))
    edges = np.geomspace(5.0, 20.0, 6)
    by_hand = np.histogram(r[inside], edges, weights=1 / v)[0] / np.log(4.0 ** 0.2)
    np.testing.assert_allclose(vsf.values, by_hand, rtol=5e-3)


def test_refusals(cube, grid):
    with pytest.raises(ValueError, match="min_footprint"):
        pysif.measure.survey_effective_volume(cube, grid, [5.0], 1.5)
    with pytest.raises(ValueError, match="periodic image"):
        pysif.measure.survey_effective_volume(cube, grid, [150.0], 0.5)
    with pytest.raises(ValueError, match="box"):
        pysif.measure.survey_effective_volume(
            cube, pysif.Grid(n_cells=N_GRID, box_length=300.0), [5.0], 0.5)
    for subcell in (0, 9):
        with pytest.raises(ValueError, match="subcell"):
            pysif.measure.survey_effective_volume(cube, grid, [5.0], 0.5,
                                                  subcell=subcell)
    with pytest.raises(TypeError):
        pysif.measure.survey_effective_volume(cube, grid, [5.0])

    plain = pysif.catalogue_from_numpy([100.0], [100.0], [100.0], [10.0])
    with pytest.raises(ValueError, match="no footprints"):
        pysif.measure.size_function_survey(plain, cube, grid, 4, 0.5)
    fp = pysif.catalogue_from_numpy([100.0], [100.0], [100.0], [10.0],
                                    footprint=[0.3], footprint_shell=[0.3])
    with pytest.raises(ValueError, match="no void with footprint"):
        pysif.measure.size_function_survey(fp, cube, grid, 4, 0.5)
