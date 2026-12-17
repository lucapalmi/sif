# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.grid_from_numpy(), Grid.values and Grid.to_numpy().

Grid.values points into the grid's own cells, which the finders and an
interlaced assignment free: those have to refuse while a view is alive.
"""

import gc

import numpy as np
import pysif
import pytest

BOX, N_GRID, N = 200.0, 32, 40_000
RADII = np.array([30, 25, 20, 16], dtype=pysif.real)


@pytest.fixture(scope="module")
def points():
    pts = np.random.default_rng(5).random((3, 2 * N)) * BOX
    keep = ((pts - 100)**2).sum(axis=0) >= 35**2
    return pts[:, keep][:, :N]


@pytest.fixture(scope="module")
def field(points):
    return pysif.field_from_numpy(*points)


@pytest.fixture(scope="module")
def mesh(field):
    cells = pysif.finders.suggest_mesh_cells(N, BOX, max_radius=float(RADII[0]))
    return pysif.ChainMesh(cells, BOX, field)


def contrast(field):
    g = pysif.Grid(N_GRID, BOX)
    g.assign(field)
    g.to_density_contrast()
    return g


def test_geometry_and_content(field):
    g = pysif.Grid(N_GRID, BOX)
    assert (g.n_cells, g.total_cells) == (N_GRID, N_GRID**3)
    assert (g.box_length, g.cell_length) == (BOX, BOX / N_GRID)
    assert g.content is None and not g.values.any()
    g.assign(field)
    assert g.content == "density"
    g.to_density_contrast()
    assert g.content == "density-contrast"


def test_values_are_indexed_x_y_z():
    g = pysif.Grid(8, 16.0)
    g.assign(pysif.field_from_numpy([2.2], [6.2], [12.2]), "ngp")
    assert np.argwhere(g.values).tolist() == [[1, 3, 6]]
    assert g.values[1, 3, 6] == pytest.approx(1 / g.cell_length**3)


def test_round_trip():
    a = np.random.default_rng(1).random((6, 6, 6)).astype(pysif.real)
    g = pysif.grid_from_numpy(a, 50.0, content="density", assignment="tsc",
                              interlaced=True)
    assert (g.content, g.assignment, g.interlaced) == ("density", "tsc", True)
    assert (g.n_cells, g.box_length) == (6, 50.0)
    np.testing.assert_array_equal(g.values, a)

    copy = g.to_numpy()
    copy[:] = 0
    np.testing.assert_array_equal(g.values, a)
    a[:] = 0  # the grid holds its own cells
    assert g.values.any()

    plain = pysif.grid_from_numpy(a, 50.0, content="density-contrast")
    assert plain.assignment is None and plain.interlaced is False


def test_array_layouts():
    a = np.random.default_rng(2).random((5, 5, 5))
    for given in (np.asfortranarray(a), a[::-1][::-1], a.tolist()):
        g = pysif.grid_from_numpy(given, 1.0, content="density")
        np.testing.assert_allclose(g.values, a, rtol=1e-6)


@pytest.mark.parametrize("shape", [(4, 4), (4, 4, 5), (64,), (0, 0, 0)])
def test_shape_refused(shape):
    with pytest.raises(ValueError):
        pysif.grid_from_numpy(np.ones(shape), 1.0, content="density")


def test_arguments_refused():
    a = np.ones((4, 4, 4))
    with pytest.raises(TypeError, match="content is required"):
        pysif.grid_from_numpy(a, 1.0)
    with pytest.raises(ValueError, match="content must be"):
        pysif.grid_from_numpy(a, 1.0, content="delta")
    with pytest.raises(ValueError, match="assignment must be"):
        pysif.grid_from_numpy(a, 1.0, content="density", assignment="abc")
    with pytest.raises(ValueError, match="box_length"):
        pysif.grid_from_numpy(a, 0.0, content="density")


def test_finder_reads_an_array_grid_alike(field, mesh):
    g = contrast(field)
    copy = pysif.grid_from_numpy(g.values, BOX, content=g.content,
                                 assignment=g.assignment)
    a = pysif.finders.exodus(g, mesh, RADII, -0.7)
    b = pysif.finders.exodus(copy, mesh, RADII, -0.7)
    assert a.n_voids > 0
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_view_is_read_only_and_outlives_the_grid(field):
    g = contrast(field)
    want, view = g.to_numpy(), g.values
    with pytest.raises(ValueError):
        view[0, 0, 0] = 1.0
    del g
    gc.collect()
    np.testing.assert_array_equal(view, want)


@pytest.mark.parametrize("action", [
    lambda g, f, m: pysif.finders.exodus(g, m, RADII, -0.7),
    lambda g, f, m: pysif.finders.exodus_raw(g, m, RADII, -0.7),
    lambda g, f, m: pysif.finders.spherical(g, RADII, -0.7),
    lambda g, f, m: g.assign(f, interlace=True),
], ids=["exodus", "exodus_raw", "spherical", "interlaced"])
def test_replacing_the_cells_refused_while_viewed(field, mesh, action):
    g = contrast(field)
    view = g.values
    want = view.copy()
    with pytest.raises(BufferError, match="1 live array view"):
        action(g, field, mesh)
    np.testing.assert_array_equal(view, want)

    del view
    gc.collect()
    g.values.max()  # released at once
    action(g, field, mesh)


@pytest.mark.parametrize("viewed", [0, 1])
def test_survey_refused_while_viewed(field, mesh, viewed):
    grids = []
    for _ in range(2):
        g = pysif.Grid(N_GRID, BOX)
        g.assign(field)
        grids.append(g)
    other = pysif.ChainMesh(mesh.n_cells, BOX, field)
    view = grids[viewed].values
    for find in (pysif.finders.exodus_survey, pysif.finders.exodus_survey_raw):
        with pytest.raises(BufferError, match="live array view"):
            find(*grids, mesh, other, [0, 0, 0], RADII, -0.7)
    assert view.any()


def test_plain_assign_allowed_while_viewed(field):
    g = pysif.Grid(N_GRID, BOX)
    view = g.values
    g.assign(field)
    assert view.any()
