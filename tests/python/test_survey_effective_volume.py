# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.measure.survey_effective_volume(), on footprints whose answer is
known."""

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


def test_cube_whole_spheres(cube, grid):
    """The centres whose lattice stays on the cube's nodes fill a smaller cube,
    whose volume the centres tried find to their binomial error."""
    radii = np.array([2.0, 5.0, 10.0, 20.0, 30.0])
    n = 400_000
    v = pysif.measure.survey_effective_volume(cube, grid, radii, 1.0,
                                              n_centres=n)
    expected = np.array([(SIDE - 2 * reach(r)) ** 3 for r in radii])
    share = expected / SIDE**3
    error = np.sqrt((1 - share) / (share * n))
    assert np.all(np.abs(v / expected - 1) < 4 * error)


def test_on_nodes(cube, grid):
    """Every node once, so the volume is exact: the nodes a whole number of
    cells inside each face."""
    r = 5.0
    # half a cell to the edge of the node, and the lattice reaches past it
    lost = np.ceil(reach(r) / CELL - 0.5)
    v = pysif.measure.survey_effective_volume(cube, grid, [r], 1.0,
                                              on_nodes=True)
    assert v[0] == pytest.approx(((32 - 2 * lost) * CELL) ** 3, rel=1e-6)


def test_cut_is_the_finders(cube, grid):
    """A sphere just below min_footprint is out, however few points it has: at
    1.28 cells it is 56 of them, and past a face of the cube 44 are left."""
    v = [pysif.measure.survey_effective_volume(cube, grid, [1.28 * CELL],
                                               points / 56)[0]
         for points in (43.5, 44.4, 45)]
    assert v[0] > v[1] == v[2]


def test_larger_than_the_survey(cube, grid):
    # what a sphere holds past the box is not observed
    v = pysif.measure.survey_effective_volume(cube, grid, [150.0], 0.5)
    assert v[0] == 0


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


def test_refusals(cube, grid):
    with pytest.raises(ValueError, match="min_footprint"):
        pysif.measure.survey_effective_volume(cube, grid, [5.0], 1.5)
    with pytest.raises(ValueError, match="box"):
        pysif.measure.survey_effective_volume(
            cube, pysif.Grid(n_cells=N_GRID, box_length=300.0), [5.0], 0.5)
    with pytest.raises(ValueError, match="n_centres"):
        pysif.measure.survey_effective_volume(cube, grid, [5.0], 0.5,
                                              n_centres=0)
    with pytest.raises(TypeError):
        pysif.measure.survey_effective_volume(cube, grid, [5.0])
